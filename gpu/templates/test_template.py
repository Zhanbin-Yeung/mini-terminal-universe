"""Check that the MTU chat template keeps training and inference contexts identical.

Usage:
    uv run --with transformers --with jinja2 --with pyarrow --with huggingface_hub \
        python -I gpu/templates/test_template.py <corpus.parquet> [n_rows]

The checks run on real S trajectories, using both the official and the MTU template.

1. Prefix property, text level. At assistant turn k, the inference prompt is
   render(messages[:k], add_generation_prompt=True). It must be an exact prefix of
   render(all messages). If it holds for every k, one multi-turn training sequence
   equals the context the model sees at every step of inference.
2. Prefix property, token level, with the same condition: no BPE merge across the boundary.
3. Simulated generation. prompt + "R\n</think>\n\nC<|im_end|>" must reproduce the next
   segment of the full render.
4. reasoning_content field vs inline <think>: both message forms must render identically.
5. Assistant mask: the masked tokens are exactly the assistant bodies.
"""
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
TPL = {
    "official": (HERE / "qwen3.5-4b.orig.jinja").read_text(),
    "mtu": (HERE / "mtu_qwen3.5.jinja").read_text(),
}


def split_think(content: str):
    """Split an S-style '<think>R</think>C' message into (R, C) the same way the template does."""
    if "</think>" in content:
        r = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        c = content.split("</think>")[-1].lstrip("\n")
        return r.strip(), c.strip()
    return "", content.strip()


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    tok_dir = snapshot_download(
        "Qwen/Qwen3.5-4B",
        allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json"],
    )
    tok = AutoTokenizer.from_pretrained(tok_dir)
    rows = pq.read_table(path, columns=["conversations"]).to_pylist()[:n]

    def render(msgs, tpl, gen=False):
        return tok.apply_chat_template(msgs, chat_template=TPL[tpl], tokenize=False, add_generation_prompt=gen)

    stats = {t: {"turns": 0, "text_prefix_ok": 0, "tok_prefix_ok": 0, "gen_sim_ok": 0} for t in TPL}
    field_vs_inline_ok = 0
    mask_ok = 0
    first_fail = {}
    for row in rows:
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"]]
        for tpl in TPL:
            full = render(msgs, tpl)
            full_ids = tok(full, add_special_tokens=False)["input_ids"]
            for k, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                stats[tpl]["turns"] += 1
                prompt = render(msgs[:k], tpl, gen=True)
                ok_text = full.startswith(prompt)
                stats[tpl]["text_prefix_ok"] += ok_text
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                stats[tpl]["tok_prefix_ok"] += full_ids[: len(p_ids)] == p_ids
                r, c = split_think(m["content"])
                sim = prompt + r + "\n</think>\n\n" + c + "<|im_end|>"
                stats[tpl]["gen_sim_ok"] += full.startswith(sim)
                if not ok_text and tpl not in first_fail:
                    i = next(j for j in range(min(len(prompt), len(full))) if prompt[j] != full[j])
                    first_fail[tpl] = (repr(prompt[max(0, i - 80): i + 80]), repr(full[max(0, i - 80): i + 80]))
        # reasoning_content field vs inline <think>
        split_msgs = []
        for m in msgs:
            if m["role"] == "assistant":
                r, c = split_think(m["content"])
                split_msgs.append({"role": "assistant", "content": c, "reasoning_content": r})
            else:
                split_msgs.append(m)
        field_vs_inline_ok += render(msgs, "mtu") == render(split_msgs, "mtu")
        # assistant mask
        enc = tok.apply_chat_template(msgs, chat_template=TPL["mtu"], tokenize=True, return_dict=True,
                                      return_assistant_tokens_mask=True)
        ids, mask = enc["input_ids"], enc["assistant_masks"]
        masked = tok.decode([t for t, mm in zip(ids, mask) if mm])
        expected = "".join(
            "<think>\n" + split_think(m["content"])[0] + "\n</think>\n\n" + split_think(m["content"])[1] + "<|im_end|>"
            for m in msgs if m["role"] == "assistant"
        )
        mask_ok += masked == expected

    print(f"rows={len(rows)}")
    for tpl, s in stats.items():
        t = s["turns"]
        print(f"[{tpl:8s}] assistant turns={t}  text-prefix ok={s['text_prefix_ok']}/{t}  "
              f"token-prefix ok={s['tok_prefix_ok']}/{t}  simulated-generation ok={s['gen_sim_ok']}/{t}")
    print(f"[mtu     ] reasoning_content field == inline <think>: {field_vs_inline_ok}/{len(rows)}")
    print(f"[mtu     ] assistant mask == assistant bodies:      {mask_ok}/{len(rows)}")
    for tpl, (a, b) in first_fail.items():
        print(f"\nfirst text-prefix failure ({tpl}):\n  prompt: {a}\n  full  : {b}")


if __name__ == "__main__":
    main()
