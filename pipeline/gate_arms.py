"""Filtered-data gate arms A / F (exploratory; the gate_a and gate_f rows of docs/final_report.md §6).

Every row is copied BYTE-IDENTICAL (the raw JSONL line) from an existing export; nothing is re-exported.
  A  gate_a_opass   data/sft/o.jsonl rows whose source O trial has official reward exactly 1.0
  F  gate_f_ofail   data/sft/o.jsonl rows whose source O trial has official reward exactly 0.0
  (O rows with no official reward are in no arm.)
Admission rubric, identical for every arm, applied in this order (counts reported per step):
  1. confirmed task_complete: the row ends with an assistant turn that sets "task_complete": true, right after
     Terminus-2's completion-confirmation prompt (the second task_complete, which ends the episode);
  2. not truncated;
  3. no harness-rejected turn of any kind (no "train": false turn: output-limit and parse-error rejections);
  4. no assistant turn over 16,000 characters;
  5. n_tokens <= 28,000.
Matching: every arm cut to n = the smallest arm's size after the rubric, by random.Random(20261127).sample over the
arm's admitted rows in file order (output keeps file order); the smallest arm is kept whole.
Outputs: data/sft/candidates/gate_{a_opass,f_ofail}.jsonl + .meta.json, and gate_summary.json.
The input o.jsonl is the O export of the first seed draw (984 rows); its exporter is not part of this tree.
A third arm (verified Single-WS rows behind a static check) was planned and never trained, and is not built here;
A was the smallest arm, so n is the same without it.

Usage (VM, CPU only; tokenizer as in pipeline/sft_format.py, for supervised-token counts):
    HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 \
        --with jinja2 --with pyarrow --with huggingface_hub python -I pipeline/gate_arms.py
"""
import collections
import csv
import glob
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pipeline.sft_format as E  # noqa: E402

SFT = ROOT / "data/sft"
OUT = SFT / "candidates"
SEED = 20261127
CONFIRM = "Are you sure you want to mark the task as complete?"
TC_RE = re.compile(r'"task_complete"\s*:\s*true')
MAX_TURN_CHARS = 16_000
MAX_TOKENS = 28_000


def lines(path):
    return [(l, json.loads(l)) for l in open(path, "rb").read().decode().splitlines(keepends=True)]


def reward(trial_dir: str):
    r = json.loads((ROOT / trial_dir / "result.json").read_text())
    return ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def confirmed_complete(msgs) -> bool:
    return (len(msgs) >= 3 and msgs[-1]["role"] == "assistant" and msgs[-2]["role"] == "user"
            and CONFIRM in msgs[-2]["content"] and bool(TC_RE.search(msgs[-1]["content"]))
            and msgs[-1].get("train") is not False)


RUBRIC = (
    ("confirmed_task_complete", lambda r: confirmed_complete(r["messages"])),
    ("not_truncated", lambda r: not r["truncated"]),
    ("no_rejected_turn", lambda r: all(m.get("train") is not False for m in r["messages"])),
    ("no_turn_over_16000_chars", lambda r: all(len(m["content"]) <= MAX_TURN_CHARS
                                               for m in r["messages"] if m["role"] == "assistant")),
    ("tokens_le_28000", lambda r: r["n_tokens"] <= MAX_TOKENS),
)


def rubric(rows):
    steps = []
    for name, ok in RUBRIC:
        rows = [(l, r) for l, r in rows if ok(r)]
        steps.append({"step": name, "rows": len(rows)})
    return rows, steps


def describe(rows, info):
    pc = lambda c: dict(sorted(c.items(), key=lambda x: -x[1]))
    turns = [sum(m["role"] == "assistant" for m in r["messages"]) for _, r in rows]
    return {"rows": len(rows), "tokens_total": sum(r["n_tokens"] for _, r in rows),
            "supervised_tokens_total": sum(E.supervised_tokens(r["messages"]) for _, r in rows),
            "tokens_median": statistics.median([r["n_tokens"] for _, r in rows]) if rows else None,
            "turns_median": statistics.median(turns) if turns else None,
            "tier": pc(collections.Counter(info[r["seed"]]["subset"] for _, r in rows)),
            "domain": pc(collections.Counter(info[r["seed"]]["domain"] for _, r in rows))}


def main():
    info = {}
    for f in glob.glob(str(ROOT / "data/sets/chunks/*.csv")):
        for row in csv.DictReader(open(f)):
            info[row["trial_name"]] = {"subset": row["subset"], "domain": row["domain"]}
    E.get_tok()

    o = lines(SFT / "o.jsonl")
    o_rw = {r["seed"]: reward(r["source"]) for _, r in o}
    arms = {
        "gate_a_opass": ("A", "o.jsonl rows with official reward == 1.0",
                         [("pool: o.jsonl", o), ("official reward == 1.0", [x for x in o if o_rw[x[1]["seed"]] == 1.0])]),
        "gate_f_ofail": ("F", "o.jsonl rows with official reward == 0.0",
                         [("pool: o.jsonl", o), ("official reward == 0.0", [x for x in o if o_rw[x[1]["seed"]] == 0.0])]),
    }
    admitted, steps = {}, {}
    for name, (_, _, pre) in arms.items():
        rows, rsteps = rubric(pre[-1][1])
        admitted[name] = rows
        steps[name] = [{"step": s, "rows": len(x)} for s, x in pre] + rsteps
    n = min(len(v) for v in admitted.values())
    summary = {"seed": SEED, "n_matched": n, "o_no_reward": sorted(k for k, v in o_rw.items() if v is None),
               "arms": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (arm, src_rule, _) in arms.items():
        rows = admitted[name]
        if len(rows) > n:
            keep = set(random.Random(SEED).sample(range(len(rows)), n))
            final, match_rule = [x for i, x in enumerate(rows) if i in keep], \
                f"random.Random({SEED}).sample of {n} of {len(rows)} admitted rows (file order kept)"
        else:
            final, match_rule = rows, f"all {len(rows)} admitted rows (smallest arm, n = min)"
        p = OUT / f"{name}.jsonl"
        p.write_bytes("".join(l for l, _ in final).encode())
        meta = {"arm": arm, "name": name, "design": "filtered-data gate (exploratory)",
                "rule": {"source": src_rule, "rubric": [s for s, _ in RUBRIC], "match": match_rule},
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "subsample_seed": SEED, "n_matched": n,
                "steps": steps[name] + [{"step": "matched", "rows": len(final)}],
                "admitted_before_match": describe(rows, info), **describe(final, info),
                "byte_identical_from": "data/sft/o.jsonl",
                "seeds": [r["seed"] for _, r in final]}
        (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        summary["arms"][name] = {k: v for k, v in meta.items() if k != "seeds"}
    (OUT / "gate_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for name, s in summary["arms"].items():
        print(name, s["sha256"], " -> ".join(f"{x['step']}:{x['rows']}" for x in s["steps"]))
        print("   ", {k: s[k] for k in ("supervised_tokens_total", "tokens_total", "turns_median", "tier")})


if __name__ == "__main__":
    main()
