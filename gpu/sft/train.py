"""SFT with TRL + PEFT LoRA on Qwen3.5-4B (text model, bf16), assistant-only loss.

Example:
  source gpu/env.sh; .venv-train/bin/python -I gpu/sft/train.py --data data/s_train.jsonl --out runs/s_trial --max_steps 200
"""
import argparse, importlib.metadata, json, os, sys, time
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_adapter_vllm import convert

MODEL = os.environ.get("MTU_MODEL_DIR", "/root/autodl-tmp/models/Qwen3.5-4B")  # gpu/env.sh
# The single training length setting; equals the eval context (analysis plan amendment).
# Data prep must keep every example strictly below it: reaching it aborts the run.
MAX_LENGTH = 40960
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates", "mtu_qwen3.5.jinja")


def load_tokenizer(model=MODEL, template=TEMPLATE):
    tok = AutoTokenizer.from_pretrained(model)
    tok.chat_template = open(template).read()
    return tok


def load_dataset(path, limit=None):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    return Dataset.from_list([{"messages": r["messages"]} for r in rows])  # drop extra columns


def make_config(args, **over):
    kw = dict(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        max_length=MAX_LENGTH,
        packing=False,
        assistant_only_loss=True,
        logging_steps=1,
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        include_num_input_tokens_seen=True,
        use_liger_kernel=True,  # fused linear CE: never builds the seq x 248k-vocab fp32 logits (30 GiB at 32k)
    )
    kw.update(over)
    return SFTConfig(**kw)


def make_lora():
    return LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")


class Throughput(TrainerCallback):
    """Log tokens/s and peak memory at every optimizer step; also append to <out>/throughput.jsonl."""
    def __init__(self, path):
        self.path, self.t0, self.tok0 = path, None, 0
        self.sup = 0  # supervised (label != -100) tokens since last step, filled by the wrapped collator

    def on_step_begin(self, args, state, control, **kw):
        if self.t0 is None:
            self.t0, self.tok0 = time.time(), state.num_input_tokens_seen

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        dt = time.time() - self.t0
        toks = state.num_input_tokens_seen - self.tok0
        rec = {"step": state.global_step, "sec_step": round(dt, 2), "tokens": int(toks), "tok_s": round(toks / dt, 1), "supervised_tokens": self.sup,
               "lr": (kw.get("lr_scheduler").get_last_lr()[0] if kw.get("lr_scheduler") is not None else None),
               "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.t0 = time.time(); self.tok0 = state.num_input_tokens_seen; self.sup = 0


class TimeLimit(TrainerCallback):
    def __init__(self, minutes):
        self.deadline = time.time() + minutes * 60 if minutes else None

    def on_step_end(self, args, state, control, **kw):
        if self.deadline and time.time() > self.deadline:
            control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_steps", type=int, default=0)
    ap.add_argument("--save_epochs", action="store_true",
                    help="keep the adapter after every epoch in <out>/checkpoint-<step>/ (model only)")
    ap.add_argument("--time_limit_min", type=float, default=0, help="stop after this many minutes (0 = off)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N examples")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--template", default=TEMPLATE)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tok = load_tokenizer(args.model, args.template)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    tp = Throughput(os.path.join(args.out, "throughput.jsonl"))
    over = {"save_strategy": "epoch", "save_only_model": True} if args.save_epochs else {}
    trainer = SFTTrainer(model=model, args=make_config(args, **over), train_dataset=load_dataset(args.data, args.limit),
                         processing_class=tok, peft_config=make_lora(), callbacks=[tp, TimeLimit(args.time_limit_min)])
    # TRL would silently truncate over-long examples ("keep_start"); data prep must drop them instead.
    n_cut = sum(len(x) >= MAX_LENGTH for x in trainer.train_dataset["input_ids"])
    if n_cut:
        sys.exit(f"{n_cut} examples reach max_length={MAX_LENGTH} (TRL truncates there). Fix them in data prep.")
    inner = trainer.data_collator
    def counting_collator(feats):
        batch = inner(feats)
        tp.sup += int((batch["labels"] != -100).sum())
        return batch
    trainer.data_collator = counting_collator
    trainer.model.print_trainable_parameters()
    # Record the full effective config: library defaults (AdamW betas, weight decay, ...) are not in the logs otherwise.
    def version(pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None
    json.dump({"cli": vars(args), "training_args": trainer.args.to_dict(),
               "lora": trainer.model.peft_config["default"].to_dict(),
               "versions": {p: version(p) for p in ("torch", "transformers", "trl", "peft", "liger-kernel")}},
              open(os.path.join(args.out, "train_config.json"), "w"), indent=1, default=str)
    trainer.train()
    trainer.save_model(os.path.join(args.out, "adapter"))
    tok.save_pretrained(os.path.join(args.out, "adapter"))
    convert(os.path.join(args.out, "adapter"), os.path.join(args.out, "adapter_vllm"))  # the one vLLM can serve
    json.dump(trainer.state.log_history, open(os.path.join(args.out, "log_history.json"), "w"))
    print("peak_alloc_gib", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
