"""Format checks for the exported SFT rows (pipeline/sft_format.py and the exporters).

As pytest (skips when transformers, the cached tokenizer or the data files are missing; rows per file from
MTU_TEST_N, default 5):
    HF_HUB_OFFLINE=1 HF_HOME=$PWD/data/hf uv run --no-project --with pytest --with transformers==5.24.0 \
        --with tokenizers==0.23.3 --with jinja2 --with pyarrow --with huggingface_hub \
        python -m pytest pipeline/tests/test_export_sft.py
As a script (VM, CPU only):
    HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 \
        --with jinja2 --with pyarrow --with huggingface_hub python -I pipeline/tests/test_export_sft.py \
        [--files data/sft/o_v2.jsonl ...] [--n 50]

Checks, per sample:
  1. Source fidelity: messages are a prefix of the stored source (all_messages / the S parquet named in `source`;
     s_nothink = think removed), end with an assistant turn, n_tokens is right, fits MAX_TOKENS, and truncation is
     maximal. o_v2c rows rebuilt from a summary handoff (kind != "final", or a trial with recorded segments) have no
     single stored source and skip this check.
  2. Prefix property at every assistant turn, text and token level: the inference prompt (generation prompt with
     enable_thinking=False for no-think groups) is a prefix of the full render; prompt + body reproduces it.
  3. Assistant mask (return_assistant_tokens_mask, what TRL uses): masked tokens decode to the assistant bodies.
  4. No-think turns render as '<think>\\n\\n</think>\\n\\n{raw JSON}<|im_end|>'. Every group is no-think except s_think.
  5. Length cap: real messages padded to exactly MAX_TOKENS (40,959) are kept whole, MAX_TOKENS+1 (= train.py
     max_length) are cut at the previous assistant turn, and a first turn over the cap is excluded.
  6. Rejected turns: flagged exactly per the Terminus-2 reply strings, rendered text unchanged, mask skips them.
  7. R1+ rows: every r1_v2 row unchanged, and each new-task row an env verified in the run's final_results with
     u < 0.5, a passed re-solve (reward 1.0) and a source under resolve/r1plus.
The full TRL pipeline is checked on the GPU server with gpu/sft/mask_check.py.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import sft_format as E  # noqa: E402

ROOT = E.ROOT
SFT = ROOT / "data/sft"
FINAL_GROUPS = ("o_v2", "r1_v2", "r1v_v2", "r1plus_v2", "s_nothink_v2", "o_v2c")
FINAL_RESULTS = ROOT / "runs/pipeline/rerun_cc/final_results.jsonl"


def base_group(g: str) -> str:
    """o_v2 -> o, o_v2c -> o, s_nothink_v2 -> s_nothink."""
    return re.sub(r"_v2c?$", "", g)


def is_nothink(g: str) -> bool:
    return base_group(g) != "s_think"


def has_handoff(row) -> bool:
    return row.get("kind", "final") != "final" or any((ROOT / row["source"] / "agent").glob("mtu_segment-*.json"))


def source_messages(row):
    import pyarrow.parquet as pq
    src = row["source"]
    if src.startswith("data/seed_rows/"):
        path, key = src.split("#", 1)
        t = pq.read_table(ROOT / path, columns=["trial_name", "conversations"],
                          filters=[("trial_name", "=", key)]).to_pylist()
        conv = [{"role": m["role"], "content": m["content"]} for m in t[0]["conversations"]]
        if base_group(row["group"]) == "s_nothink":
            conv = [dict(m, content=E.strip_think(m["content"])) if m["role"] == "assistant" else m for m in conv]
        return conv
    r = json.loads((ROOT / src / "result.json").read_text())
    return [{"role": m["role"], "content": m["content"]} for m in r["agent_result"]["metadata"]["all_messages"]]


def plain(msgs):
    return [{"role": m["role"], "content": m["content"]} for m in msgs]


def check_source(row, fails, stats):
    tag = f"{row['group']}/{row['seed']}"
    if "kind" in row and has_handoff(row):
        stats["source_skipped"] += 1
        return
    msgs, src = row["messages"], source_messages(row)
    if src[: len(msgs)] != plain(msgs):
        fails.append(f"{tag}: messages are not a prefix of the source")
    if any(set(m) - {"role", "content", "train"} or m.get("train", False) is not False for m in msgs):
        fails.append(f"{tag}: unexpected message keys or train value")
    want = [m.get("train") for m in E.mark_rejected(src)[: len(msgs)]]
    if [m.get("train") for m in msgs] != want:
        fails.append(f"{tag}: train flags differ from the rejection rule")
    if msgs[-1]["role"] != "assistant":
        fails.append(f"{tag}: does not end with assistant")
    n = E.n_tokens(msgs)
    if n != row["n_tokens"] or n > E.MAX_TOKENS:
        fails.append(f"{tag}: n_tokens {row['n_tokens']} recomputed {n}")
    later = [i for i in range(len(msgs), len(src)) if src[i]["role"] == "assistant"]
    if row["truncated"]:
        if not later or E.n_tokens(src[: later[0] + 1]) <= E.MAX_TOKENS:
            fails.append(f"{tag}: truncation not maximal")
    elif later:
        fails.append(f"{tag}: not truncated but source has later assistant turns")


def check_render(row, fails, stats):
    tok, msgs, g = E.get_tok(), row["messages"], row["group"]
    tag = f"{g}/{row['seed']}"
    nothink = is_nothink(g)
    full = E.render(msgs)
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    if full != E.expected_render(msgs):
        fails.append(f"{tag}: render != expected format")
    if full_ids != tok.apply_chat_template(msgs, chat_template=E.TEMPLATE, tokenize=True, return_dict=True)["input_ids"]:
        fails.append(f"{tag}: tokenize(render) != apply_chat_template(tokenize=True)")
    bodies = []
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        stats["turns"] += 1
        r, c = E.split_think(m["content"])
        prompt = E.render(msgs[:k], gen=True, enable_thinking=False if nothink else None)
        body = ("" if nothink else r + "\n</think>\n\n") + c + "<|im_end|>"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ok, k_ok, g_ok = full.startswith(prompt), full_ids[: len(p_ids)] == p_ids, full.startswith(prompt + body)
        stats["text_prefix"] += t_ok
        stats["token_prefix"] += k_ok
        stats["gen_sim"] += g_ok
        if not (t_ok and g_ok):
            fails.append(f"{tag}: turn {k} text prefix/generation mismatch")
        if not k_ok:
            stats["token_prefix_fail"].append(f"{tag}:turn{k}:empty_reasoning={r == ''}")
        seg = "<think>\n" + r + "\n</think>\n\n" + c + "<|im_end|>"
        if nothink:
            if r != "" or seg != "<think>\n\n</think>\n\n" + m["content"].strip() + "<|im_end|>":
                fails.append(f"{tag}: turn {k} no-think body not in canonical form")
            stats["nothink_bodies"] += 1
        if m.get("train") is not False:
            bodies.append(seg)
        else:
            stats["rejected"] += 1
    enc = tok.apply_chat_template(msgs, chat_template=E.TEMPLATE, tokenize=True, return_dict=True,
                                  return_assistant_tokens_mask=True)
    masked = [t for t, mm in zip(enc["input_ids"], enc["assistant_masks"]) if mm]
    if tok.decode(masked) != "".join(bodies):
        fails.append(f"{tag}: assistant mask != assistant bodies")
    stats["mask_ok"] += tok.decode(masked) == "".join(bodies)


def padded_to(msgs, idx, target):
    """Copy of msgs with filler appended to user message `idx` so that the full render is exactly `target` tokens."""
    def build(k, extra):
        out = [dict(m) for m in msgs]
        out[idx]["content"] = msgs[idx]["content"] + "\n" + " ok" * k + extra
        return out
    base = E.n_tokens(build(0, ""))
    per = E.n_tokens(build(1000, "")) - base
    k = max(0, int((target - base) * 1000 / per) - 50)
    while E.n_tokens(build(k + 1, "")) <= target:
        k += 1
    for extra in ("", ".", "!", " x", " y z", "\n.", "\n\n."):
        m = build(k, extra)
        if E.n_tokens(m) == target:
            return m
    raise RuntimeError(f"could not hit exactly {target} tokens")


def rejection_tests(fails):
    """mark_rejected() flags exactly the turns Terminus-2 rejected; the flag changes the mask, never the text."""
    a = lambda c: {"role": "assistant", "content": c}
    u = lambda c: {"role": "user", "content": c}
    msgs = [u("task"), a('{"analysis": "cut'), u(E.OVERFLOW_PREFIX + " 393216 tokens. Your outputs must be less"),
            a("not json"), u("Previous response had parsing errors:\nERROR: No valid JSON found in response"),
            a('x {"analysis": "a"}'), u("Previous response had warnings:\nWARNINGS: - Extra text detected"),
            a('{"analysis": "ok"}'), u("New Terminal Output:\nERROR!! NONE of the actions (inside terminal output)"),
            a('{"analysis": "last"}')]
    flags = [m.get("train") for m in E.mark_rejected(msgs)]
    ok = flags == [None, False, None, False, None, None, None, None, None, None]
    tok = E.get_tok()
    text_same = E.render(E.mark_rejected(msgs)) == E.render(plain(msgs)) == E.expected_render(msgs)
    enc = tok.apply_chat_template(E.mark_rejected(msgs), chat_template=E.TEMPLATE, tokenize=True, return_dict=True,
                                  return_assistant_tokens_mask=True)
    masked = tok.decode([t for t, mm in zip(enc["input_ids"], enc["assistant_masks"]) if mm])
    want = "".join("<think>\n\n</think>\n\n" + c + "<|im_end|>" for c in ('x {"analysis": "a"}', '{"analysis": "ok"}', '{"analysis": "last"}'))
    # datasets/Arrow fills missing keys with None: train=None must still be trained
    none_msgs = [dict(m, train=m.get("train")) for m in E.mark_rejected(msgs)]
    none_same = E.supervised_tokens(none_msgs) == E.supervised_tokens(E.mark_rejected(msgs))
    print(f"[rejection] flags={'ok' if ok else flags} text_identical={text_same} mask==accepted_bodies={masked == want} "
          f"train=None_trained={none_same}")
    if not (ok and text_same and masked == want and none_same):
        fails.append("rejection: flagging/mask test failed")


def boundary_trial() -> Path:
    """A short real O trial for the length-cap tests: of the first 50 o_v2 rows, the shortest untruncated one with
    at least two assistant turns."""
    rows = [json.loads(l) for _, l in zip(range(50), open(SFT / "o_v2.jsonl"))]
    rows = [r for r in rows if not r["truncated"] and sum(m["role"] == "assistant" for m in r["messages"]) >= 2]
    return ROOT / min(rows, key=lambda r: r["n_tokens_full"])["source"] / "result.json"


def boundary_tests(fails):
    """fit() at the length cap, on real messages padded to exact token counts."""
    t = E.load_trial(boundary_trial(), {})
    msgs = t["messages"]
    ends = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    last_user = ends[-1] - 1
    cap = E.MAX_TOKENS
    assert cap == E.TRAIN_MAX_LENGTH - 1 == 40959, cap
    # exactly at the cap: kept whole
    m = padded_to(msgs, last_user, cap)
    out, n, full, trunc = E.fit(m)
    ok = out == m and n == cap and trunc is False
    print(f"[boundary] full={full}: kept whole n={n} truncated={trunc} -> {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("boundary: sample of exactly MAX_TOKENS was not kept whole")
    # one over the cap (== train.py max_length): cut after the previous assistant turn
    m = padded_to(msgs, last_user, cap + 1)
    out, n, full, trunc = E.fit(m)
    ok = (full == cap + 1 and trunc is True and out == m[: ends[-2] + 1] and n == E.n_tokens(m[: ends[-2] + 1])
          and n <= cap and out[-1]["role"] == "assistant")
    print(f"[boundary] full={full}: truncated to n={n} ({len(out)} msgs) -> {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("boundary: sample of MAX_TOKENS+1 was not truncated at the previous assistant turn")
    # first assistant turn alone over the cap: excluded (fit returns None)
    m = padded_to(msgs[: ends[0] + 1], 0, cap + 1) + msgs[ends[0] + 1:]
    out, n, full, trunc = E.fit(m)
    ok = out is None
    print(f"[boundary] first turn {E.n_tokens(m[: ends[0] + 1])} tokens: excluded={out is None} -> {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("boundary: first turn over the cap was not excluded")


def derived_tests(sft_dir: Path, fails):
    """r1plus_v2 = every r1_v2 row unchanged + verified, passed new-task rows (run when both files exist)."""
    from pipeline.m3_subset import u_of
    if not ((sft_dir / "r1_v2.jsonl").exists() and (sft_dir / "r1plus_v2.jsonl").exists() and FINAL_RESULTS.exists()):
        print("[derived] skipped: r1_v2 / r1plus_v2 / final_results.jsonl missing")
        return
    r1 = {r["seed"]: r["messages"] for r in map(json.loads, open(sft_dir / "r1_v2.jsonl"))}
    rows = [json.loads(l) for l in open(sft_dir / "r1plus_v2.jsonl")]
    fr = {r["key"]: r for r in map(json.loads, open(FINAL_RESULTS))}
    old = [r for r in rows if not r.get("r1plus_new_task")]
    new = [r for r in rows if r.get("r1plus_new_task")]
    ok_base = ({r["seed"] for r in old} == set(r1) and len(old) == len(r1)
               and all(r["messages"] == r1[r["seed"]] for r in old))
    bad_new = []
    for r in new:
        res = json.loads((ROOT / r["source"] / "result.json").read_text())
        reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if not (u_of(r["seed"]) < 0.5 and reward == 1.0 and (fr.get(r["seed"]) or {}).get("m3") == "verified"
                and "/resolve/r1plus/" in r["source"] and r["seed"] in r1):
            bad_new.append(r["seed"])
    print(f"[derived] r1plus_v2: base rows={len(old)} identical to r1_v2={ok_base}; new-task rows={len(new)} "
          f"(u<0.5, env verified, reward 1.0: {len(new) - len(bad_new)}/{len(new)})")
    if not ok_base or bad_new:
        fails.append(f"r1plus_v2: base rows differ from r1_v2 or bad new-task rows {bad_new[:3]}")


def new_stats() -> dict:
    return {"samples": 0, "truncated": 0, "source_skipped": 0, "turns": 0, "text_prefix": 0, "token_prefix": 0,
            "gen_sim": 0, "nothink_bodies": 0, "rejected": 0, "mask_ok": 0, "token_prefix_fail": []}


def check_rows(rows, fails) -> dict:
    per_group = {}
    for row in rows:
        s = per_group.setdefault(row["group"], new_stats())
        s["samples"] += 1
        s["truncated"] += bool(row["truncated"])
        check_source(row, fails, s)
        check_render(row, fails, s)
    for g, s in per_group.items():
        tf = s.pop("token_prefix_fail")
        print(f"[{g}] " + "  ".join(f"{k}={v}" for k, v in s.items()) + (f"  token_prefix_fail={tf[:5]}" if tf else ""))
        # the token-level prefix may fail only on think turns with empty reasoning (the template's '\n\n' merges)
        if any("empty_reasoning=False" in x for x in tf) or (is_nothink(g) and tf):
            fails.append(f"{g}: token-level prefix failures {tf[:5]}")
    return per_group


def read_rows(path: Path, n: int) -> list[dict]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if n and i >= n:
                break
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------------------------- pytest
def _need_tokenizer():
    import pytest
    pytest.importorskip("transformers")
    pytest.importorskip("pyarrow")
    try:
        E.get_tok()
    except Exception as e:  # noqa: BLE001 - no cached tokenizer and no network
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


def test_rejection():
    _need_tokenizer()
    fails = []
    rejection_tests(fails)
    assert not fails, fails


def test_boundary():
    import pytest
    _need_tokenizer()
    if not (SFT / "o_v2.jsonl").exists():
        pytest.skip("data/sft/o_v2.jsonl missing")
    fails = []
    boundary_tests(fails)
    assert not fails, fails


def test_r1plus_rows():
    import pytest
    pytest.importorskip("pyarrow")
    if not (SFT / "r1plus_v2.jsonl").exists():
        pytest.skip("data/sft/r1plus_v2.jsonl missing")
    fails = []
    derived_tests(SFT, fails)
    assert not fails, fails


def pytest_generate_tests(metafunc):
    if "group" in metafunc.fixturenames:
        metafunc.parametrize("group", FINAL_GROUPS)


def test_rows(group):
    import pytest
    _need_tokenizer()
    path = SFT / f"{group}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} missing")
    fails = []
    check_rows(read_rows(path, int(os.environ.get("MTU_TEST_N", "5"))), fails)
    assert not fails, fails[:10]


# ---------------------------------------------------------------------------------------------- script
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*",
                    default=[str(SFT / f"{g}.jsonl") for g in FINAL_GROUPS if (SFT / f"{g}.jsonl").exists()])
    ap.add_argument("--n", type=int, default=50, help="samples per file (0 = all)")
    a = ap.parse_args()
    rows = [r for f in a.files for r in read_rows(Path(f), a.n)]
    fails = []
    boundary_tests(fails)
    rejection_tests(fails)
    derived_tests(SFT, fails)
    check_rows(rows, fails)
    for f in fails[:30]:
        print("FAIL", f)
    print("RESULT", "OK" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
