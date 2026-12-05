"""Export the teacher-reference validation set (analysis plan, "Teacher reference (D4)").

The re-solve teacher's trajectories on the held-out tasks (runs/teacher_ref/<round>/cNNN/jobs/o, k=1, from
pipeline/teacher_ref.py), for the teacher-forced loss sanity check only (gpu/sft/eval_loss.py): never for training,
never to select anything.

Same code path as the O rows (pipeline/sft_format.py):
  load_trial -> counted trial (earliest finished, non-cancelled trial with an assistant turn, whatever its outcome or
  exception) -> mark_rejected -> fit (truncate at the last complete assistant turn <= MAX_TOKENS) -> render check.
  No reward filtering.
Tasks are keyed by clean_dir (two held-out tasks share a bare task name): the expected tasks are the
round's dataset entries (cNNN/datasets/o/<clean_dir>), and a trial's key is the basename of its task path. Rows carry
"seed" = clean_dir, plus "round" and "trial_name". Expected tasks with no counted trial are listed in the meta.

Usage (VM, CPU only):
    HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 \
        --with jinja2 --with pyarrow --with huggingface_hub python -I pipeline/export_teacher_ref.py \
        --rounds heldout_r1 heldout_r2 [--out data/val/teacher_ref.jsonl]
Outputs: the JSONL and <name>.meta.json next to it (outside data/sft/).
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pipeline.sft_format as E  # noqa: E402

REF = ROOT / "runs/teacher_ref"
NAME = "teacher_ref"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", nargs="+", required=True, help="dirs under runs/teacher_ref, e.g. heldout_r1 heldout_r2")
    ap.add_argument("--out", default=str(ROOT / "data/val/teacher_ref.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    if (ROOT / "data/sft").resolve() in out.resolve().parents:
        sys.exit("FATAL: the teacher reference stays outside data/sft/ (D4)")

    expected, trials = {}, collections.defaultdict(list)
    for rnd in a.rounds:
        for d in sorted((REF / rnd).glob("c[0-9][0-9][0-9]/datasets/o/*")):
            if d.name in expected:
                sys.exit(f"FATAL: {d.name} is in more than one round/chunk")
            expected[d.name] = rnd
        for p in sorted((REF / rnd).glob("c[0-9][0-9][0-9]/jobs/o/*/result.json")):
            t = E.load_trial(p, {})  # empty map: the key stays the clean_dir (basename of the task path)
            trials[t["key"]].append(t)
    stray = sorted(set(trials) - set(expected))
    if stray:
        sys.exit(f"FATAL: trials for tasks outside the rounds' datasets: {stray[:5]}")

    # held-out tasks must not be training seeds (by clean_dir)
    clean_of = {}
    for f in glob.glob(str(ROOT / "data/sets/*.csv")) + glob.glob(str(ROOT / "data/sets/chunks/*.csv")):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row.get("clean_dir") and row.get("trial_name"):
                    clean_of.setdefault(row["trial_name"], set()).add(row["clean_dir"])
    train = [l.strip() for l in open(ROOT / "data/sets/train_seeds_v2.txt") if l.strip()]
    train_clean = set().union(*(clean_of.get(k, set()) for k in train))
    overlap = sorted(set(expected) & train_clean)
    if overlap:
        sys.exit(f"FATAL: {len(overlap)} held-out tasks are training seeds: {overlap[:5]}")

    counted, missing = {}, {}
    for k in expected:
        ok = sorted((t for t in trials.get(k, []) if t["status"] == "ok"), key=lambda t: t["started_at"])
        if ok:
            counted[k] = ok[0]
        else:
            missing[k] = "+".join(sorted({t["status"] + (f"({t['exc']})" if t["exc"] else "")
                                          for t in trials.get(k, [])})) or "no_trial"

    E.get_tok()
    order = [k for k in expected if k in counted]  # round, then chunk, then name order
    with Pool(a.workers) as pool:
        res = pool.map(E.fit_job, [("o", k, E.mark_rejected(counted[k]["messages"])) for k in order], chunksize=2)
    rows, too_long = [], []
    for g, k, msgs, n, full, trunc, ok_render, sp in res:
        if not ok_render:
            sys.exit(f"FATAL: render mismatch {k}")
        if msgs is None:
            too_long.append(k)
            continue
        assert n <= E.MAX_TOKENS < E.TRAIN_MAX_LENGTH and msgs[-1]["role"] == "assistant", (k, n)
        rows.append({"seed": k, "group": NAME, "round": expected[k], "trial_name": Path(counted[k]["path"]).name,
                     "messages": msgs, "n_tokens": n, "truncated": trunc, "n_tokens_full": full,
                     "source": counted[k]["path"]})

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    tmp.replace(out)
    ns = [r["n_tokens"] for r in rows]
    used = [counted[r["seed"]] for r in rows]
    rw = [t["reward"] for t in used]
    meta = {"name": NAME, "use": "teacher-forced loss sanity check only (D4); never training, never selection",
            "rounds": a.rounds, "rows": len(rows), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "tasks_expected": len(expected), "tasks_by_round": dict(collections.Counter(expected.values())),
            "rows_by_round": dict(collections.Counter(r["round"] for r in rows)),
            "missing": missing, "first_turn_too_long": too_long, "key": "clean_dir",
            "overlap_with_train_seeds_v2": 0, "max_tokens": E.MAX_TOKENS,
            "template_sha256": hashlib.sha256(E.TEMPLATE_PATH.read_bytes()).hexdigest(),
            "truncated": sum(r["truncated"] for r in rows),
            "truncated_token_share": round(1 - sum(ns) / sum(r["n_tokens_full"] for r in rows), 4) if rows else None,
            "tokens_total": sum(ns), "tokens_median": E.pct(ns, .5), "tokens_p90": E.pct(ns, .9),
            "rejected_turns": sum(m.get("train") is False for r in rows for m in r["messages"]),
            "teacher_official_pass_rate": round(sum(x == 1.0 for x in rw) / len(rw), 4) if rw else None,
            "reward_counts": {str(k): v for k, v in collections.Counter(rw).items()},
            "exception_types": dict(collections.Counter(t["exc"] or "none" for t in used)),
            "seeds": [r["seed"] for r in rows]}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "seeds"}, indent=1))


if __name__ == "__main__":
    main()
