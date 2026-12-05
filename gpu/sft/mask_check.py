"""CPU mask check: build the real TRL SFTTrainer data pipeline (tokenization + assistant mask) on a tiny random
model, then assert that the tokens with labels != -100 decode to exactly the concatenated assistant bodies.
Usage: mask_check.py <data.jsonl> [n_examples]   (no GPU needed)
"""
import os, sys, types
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from transformers import AutoConfig, AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train
from trl import SFTTrainer


def split_think(content):
    if "</think>" in content:
        r = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        return r.strip(), content.split("</think>")[-1].lstrip("\n").strip()
    return "", content.strip()


def main():
    path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tok = train.load_tokenizer()
    cfg = AutoConfig.from_pretrained(train.MODEL).text_config
    for k, v in dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=32, layer_types=cfg.layer_types[:4]).items():
        setattr(cfg, k, v)
    for k in ("linear_num_key_heads", "linear_num_value_heads"):
        setattr(cfg, k, 2)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    args = types.SimpleNamespace(out="/tmp/mtu_maskcheck", grad_accum=16, lr=1e-4, epochs=2, max_steps=-1,
                                 max_length=train.MAX_LENGTH, save_steps=0, seed=1)
    ds = train.load_dataset(path, n)
    trainer = SFTTrainer(model=model, args=train.make_config(args, bf16=False, use_cpu=True, gradient_checkpointing=False),
                         train_dataset=ds, processing_class=tok)
    td = trainer.train_dataset
    print("columns:", td.column_names)
    ok = 0
    for i in range(len(td)):
        ex = td[i]
        ids = ex["input_ids"]
        lab = ex["labels"]
        assert len(lab) == len(ids)
        assert len(ids) < train.MAX_LENGTH, f"example {i} has {len(ids)} tokens >= MAX_LENGTH={train.MAX_LENGTH}"
        masked = tok.decode([t for t, l in zip(ids, lab) if l != -100])
        assert all(l == -100 or l == t for t, l in zip(ids, lab)), "labels differ from input_ids where unmasked"
        msgs = ds[i]["messages"]
        expected = "".join("<think>\n%s\n</think>\n\n%s<|im_end|>" % split_think(x["content"])
                           for x in msgs if x["role"] == "assistant" and x.get("train") is not False)  # train=false: rejected turn, not in the loss
        batch = trainer.data_collator([{k: ex[k] for k in ("input_ids", "labels")}])
        bl = batch["labels"][0]
        lab_dec = tok.decode(bl[bl != -100])
        print(f"ex {i}: tokens={len(ids)} masked={sum(l != -100 for l in lab)} mask==expected: {masked == expected}  labels==expected: {lab_dec == expected}")
        if masked != expected:
            j = next((k for k in range(min(len(masked), len(expected))) if masked[k] != expected[k]), None)
            print("  first diff at", j, repr(masked[j-60:j+60]) if j is not None else (len(masked), len(expected)))
        ok += (masked == expected) and (lab_dec == expected)
    print(f"RESULT {ok}/{len(td)} ok")
    sys.exit(0 if ok == len(td) else 1)


main()
