"""Teacher-forced mean token loss over the supervised (assistant) tokens, rendered and masked exactly as in train.py.

  source gpu/env.sh
  CUDA_VISIBLE_DEVICES=1 .venv-train/bin/python -I gpu/sft/eval_loss.py --out runs/eval_loss_teacher_ref \
      --val data/val/teacher_ref.jsonl --val_only base runs/sft/o_v2_s1 runs/sft/r1_v2_s1
  (the val set is pipeline/export_teacher_ref.py's output; gpu/sft/val_paired.py then compares the models)

Each model is `base` (no adapter), a run dir (its adapter/, loaded with PEFT on the bf16 base, dropout off) or a
per-epoch <run>/checkpoint-<step> dir (val split only, named <run>__checkpoint-<step>).
Splits: `val` (--val, all rows) and, for a run dir, `train`: a fixed random sample (--sample rows, --sample_seed) of
the run's training file (path and sha256 from <run>/data.sha256; the file must be unchanged); `base` is evaluated on the train sample
of every run dir given with it (base.train-<group>), as the reference on the same rows. Tokenization and labels come from TRL's
SFTTrainer preprocessing and collator with train.py's config. Only the loss is computed here: cross entropy in fp32,
in chunks over the supervised positions (the full 40k x 248k logits would not fit).

--val_only skips the train split, so a run dir needs only adapter/ and adapter_check.json.
Existing result files are kept, so more models or the val split can be added in later calls.
Writes <out>/<model>.<split>.json with per-row loss sums and token counts. `loss` is token-weighted (sum / tokens);
`row_mean_loss` averages the per-row means.
"""
import argparse, hashlib, json, os, random, sys, types

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM
from trl import SFTTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import MAX_LENGTH, MODEL, load_dataset, load_tokenizer, make_config

CHUNK = 512


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def prepare(model, tok, path, out):
    """Return the trainer's tokenized dataset and its collator."""
    cfg = types.SimpleNamespace(out=os.path.join(out, "trainer_tmp"), grad_accum=16, lr=1e-4, epochs=2, max_steps=-1,
                                save_steps=0, seed=1)
    tr = SFTTrainer(model=model, args=make_config(cfg, use_liger_kernel=False), train_dataset=load_dataset(path),
                    processing_class=tok)
    n_cut = sum(len(x) >= MAX_LENGTH for x in tr.train_dataset["input_ids"])
    if n_cut:
        sys.exit(f"{path}: {n_cut} rows reach max_length={MAX_LENGTH}")
    return tr.train_dataset, tr.data_collator


@torch.no_grad()
def row_loss(model, batch):
    """(summed cross entropy, number of supervised tokens) for a one-row batch."""
    ids, labels = batch["input_ids"].cuda(), batch["labels"].cuda()
    assert ids.shape[0] == 1
    pos = (labels[0, 1:] != -100).nonzero(as_tuple=True)[0]  # position i predicts token i+1
    if not len(pos):
        return 0.0, 0
    lm = model.get_base_model() if isinstance(model, PeftModel) else model
    hidden = lm.model(input_ids=ids, attention_mask=batch["attention_mask"].cuda(), use_cache=False).last_hidden_state[0]
    total = 0.0
    for p in pos.split(CHUNK):
        total += F.cross_entropy(lm.lm_head(hidden[p]).float(), labels[0, p + 1], reduction="sum").item()
    return total, len(pos)


def evaluate(model, data, rows, meta, path):
    ds, collate = data
    per_row = []
    for i in rows:
        batch = collate([ds[i]])
        s, n = row_loss(model, batch)
        per_row.append({"row": i, "tokens": int(batch["input_ids"].shape[1]), "supervised": n, "loss_sum": s})
    used = [r for r in per_row if r["supervised"]]
    res = dict(meta, rows=len(per_row), rows_without_supervision=len(per_row) - len(used),
               supervised_tokens=sum(r["supervised"] for r in used),
               loss=sum(r["loss_sum"] for r in used) / sum(r["supervised"] for r in used),
               row_mean_loss=sum(r["loss_sum"] / r["supervised"] for r in used) / len(used), per_row=per_row)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "per_row"}), flush=True)


def self_check(model, data):
    """The chunked loss must equal the model's own labelled loss on the shortest supervised row."""
    ds, collate = data
    for i in sorted(range(len(ds)), key=lambda i: len(ds[i]["input_ids"])):
        batch = collate([ds[i]])
        s, n = row_loss(model, batch)
        if n:
            break
    with torch.no_grad():
        ref = model(**{k: v.cuda() for k, v in batch.items()}, use_cache=False).loss.item()
    print(f"SELFCHECK row {i}: tokens={batch['input_ids'].shape[1]} supervised={n} chunked={s / n:.6f} model={ref:.6f}")
    assert abs(s / n - ref) < 1e-3, "chunked loss differs from the model's loss"


def is_checkpoint(path):
    return os.path.basename(os.path.normpath(path)).startswith("checkpoint-")


def model_name(path):
    path = os.path.normpath(path)
    if path == "base":
        return path
    name = os.path.basename(path)
    return f"{os.path.basename(os.path.dirname(path))}__{name}" if is_checkpoint(path) else name  # no dots: PEFT key


def adapter_matches_check(model, run):
    """Mean prompt logprob on check_adapter.sh's sample must equal the run's recorded HF+PEFT value."""
    path = os.path.join(run, "adapter_check.json")
    ref = json.load(open(path))
    msgs = json.loads(open("data/s_train.jsonl").readline())["messages"][:6]
    ids = adapter_matches_check.tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True,
                                                        return_dict=True)["input_ids"]
    assert len(ids) == ref["tokens"], (len(ids), ref["tokens"])
    ids = torch.tensor(ids)[None]
    s, n = row_loss(model, {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)})
    print(f"ADAPTERCHECK {run}: mean_logprob={-s / n:.5f} recorded={ref['hf_adapter']:.5f}")
    assert abs(-s / n - ref["hf_adapter"]) < 1e-2, "loaded adapter does not reproduce adapter_check.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val")
    ap.add_argument("--val_only", action="store_true")
    ap.add_argument("--sample", type=int, default=116)
    ap.add_argument("--sample_seed", type=int, default=1)
    args = ap.parse_args()
    if args.val_only and not args.val:
        ap.error("--val_only needs --val")
    os.makedirs(args.out, exist_ok=True)

    tok = load_tokenizer()
    adapter_matches_check.tok = tok
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False

    # Tokenize everything before any adapter is attached.
    val = None
    if args.val:
        val = prepare(model, tok, args.val, args.out)
        val_meta = {"file": args.val, "sha256": sha256(args.val)}
    train = {}
    for m in args.models:
        if args.val_only or m == "base" or is_checkpoint(m):
            continue
        recorded, path = open(os.path.join(m, "data.sha256")).read().split()
        group = os.path.basename(path)[:-len(".jsonl")]
        digest = sha256(path)
        assert digest == recorded, f"{path} changed since {m} was trained"
        data = prepare(model, tok, path, args.out)
        # Same masking as in training: one epoch's supervised tokens must be 1/epochs of what the run logged.
        logged = sum(json.loads(l)["supervised_tokens"] for l in open(os.path.join(m, "throughput.jsonl")))
        ds, collate = data
        full = sum(int((collate([ds[i]])["labels"] != -100).sum()) for i in range(len(ds)))
        epochs = round(logged / full)
        print(f"MASKCHECK {group}: file supervised tokens={full} x {epochs} epochs={epochs * full} logged in training={logged}",
              flush=True)
        rows = sorted(random.Random(args.sample_seed).sample(range(len(ds)), args.sample))
        train[m] = (data, rows, {"file": path, "sha256": digest, "sample_seed": args.sample_seed,
                                 "mask_check": {"file_x_epochs": epochs * full, "logged": logged}})

    model.eval()
    checked = False
    peft = None
    # Base first: PEFT rewrites the base model's modules in place.
    for m in sorted(args.models, key=lambda m: m != "base"):
        name = model_name(m)
        if m != "base":
            adapter = m if is_checkpoint(m) else os.path.join(m, "adapter")
            if peft is None:
                peft = PeftModel.from_pretrained(model, adapter, adapter_name=name)
            else:
                peft.load_adapter(adapter, adapter_name=name)
            peft.set_adapter(name)
            peft.eval()
            if not is_checkpoint(m):
                adapter_matches_check(peft, m)
        current = model if m == "base" else peft
        if not checked:
            self_check(current, val or next(iter(train.values()))[0])
            checked = True
        if val and not os.path.exists(p := os.path.join(args.out, f"{name}.val.json")):
            evaluate(current, val, range(len(val[0])), dict(val_meta, model=name, split="val"), p)
        if m == "base":
            for run, (data, rows, meta) in train.items():
                split = "train-" + os.path.basename(meta["file"])[:-len(".jsonl")]
                if not os.path.exists(p := os.path.join(args.out, f"base.{split}.json")):
                    evaluate(current, data, rows, dict(meta, model="base", split=split), p)
        elif m in train and not os.path.exists(p := os.path.join(args.out, f"{name}.train.json")):
            data, rows, meta = train[m]
            evaluate(current, data, rows, dict(meta, model=name, split="train"), p)
    print("DONE")


if __name__ == "__main__":
    main()
