"""Write an interleaved eval schedule: every (row, task, run) item of one batch, in a random order fixed by a seed.

    python -I vm/eval/schedule.py --round e1                          # rows, tasks, seed from rows.json rounds
    python -I vm/eval/schedule.py --round e2 [--repeat-round e1]      # --repeat-round: the fallback (e2 repeats e1's tasks)
    python -I vm/eval/schedule.py --round p1h                         # post-hoc 4 h check (own seed, task roots per round)
    python -I vm/eval/schedule.py --suite heldout --batch dry --rows base_nothink --tasks 3   # ad hoc batch

--round takes the round's rows, task list (CSV with a clean_dir column, task dirs under task_root), order seed and
output dir (<trials_root>/schedules) from rows.json "rounds"; it prints the task-list sha256. A round may set its own
order_seed, a task_root_by_round map, and a sha256 the task list must match.

`row@k` overrides the row's k from rows.json. Item ids are <batch>.<row>.<task>.r<run>, so a re-run of a row in a later
batch is a separate item. Held-out items form one block. Writes <out>/<suite>_<batch>.csv (default out
runs/eval/v2/schedules) and refuses to overwrite an existing schedule (the driver resumes from it; a changed order
would break the interleave record).
"""
import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import ROOT, SCHEDULE_FIELDS, load_rows  # noqa: E402

SEED = 20261125


def tasks_from_list(csv_path: str, task_root: str | dict) -> list[tuple[str, str, str]]:
    """task_root: one dir, or {round: dir} keyed by the list's `round` column (tasks drawn from several rounds)."""
    with open(ROOT / csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    root = (lambda r: task_root[r["round"]]) if isinstance(task_root, dict) else (lambda r: task_root)
    out = [("0", r["clean_dir"], f"{root(r)}/{r['clean_dir']}") for r in rows]
    if len({t for _, t, _ in out}) != len(out):
        raise SystemExit(f"duplicate tasks in {csv_path}")
    for _, _, p in out:
        if not (ROOT / p / "task.toml").exists():
            raise SystemExit(f"missing task dir {p}")
    return out


def tasks_for(suite: str) -> list[tuple[str, str, str]]:
    """(block, task, task_path) per task."""
    if suite == "heldout":
        with open(ROOT / "data/sets/heldout.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 300, len(rows)
        out = [("0", r["clean_dir"], f"runs/eval/datasets/heldout/{r['clean_dir']}") for r in rows]
    else:
        raise SystemExit(f"unknown suite {suite}")
    for _, _, p in out:
        if not (ROOT / p / "task.toml").exists():
            raise SystemExit(f"missing task dir {p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="", help="stage-4 round from rows.json rounds (e1, e2); sets suite, batch, rows, seed, out")
    ap.add_argument("--repeat-round", default="", help="with --round: use this round's task list instead (fallback)")
    ap.add_argument("--suite", choices=["heldout"])
    ap.add_argument("--batch", help="batch label, e.g. dry")
    ap.add_argument("--rows", help="comma list of rows, optionally row@k")
    ap.add_argument("--tasks", type=int, default=0, help="first N tasks only (dry run)")
    ap.add_argument("--sample", type=int, default=0, help="N tasks drawn at random with --sample-seed (fixed subsets)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(ROOT / "runs/eval/v2/schedules"))
    a = ap.parse_args()
    rows = load_rows()
    task_list = None
    if a.round:
        R = rows["rounds"]
        rd = R[a.round]
        src = R[a.repeat_round] if a.repeat_round else rd
        if not src.get("tasks"):
            raise SystemExit(f"round {a.round} has no task list yet ({rd.get('status', '')})")
        a.suite, a.batch, a.rows, a.seed = "heldout", a.round, ",".join(rd["rows"]), rd.get("order_seed", R["order_seed"])
        a.out = str(ROOT / R["trials_root"] / "schedules")
        task_list = tasks_from_list(src["tasks"], src.get("task_root_by_round") or src["task_root"])
        if src.get("sha256") and hashlib.sha256((ROOT / src["tasks"]).read_bytes()).hexdigest() != src["sha256"]:
            raise SystemExit(f"{src['tasks']}: sha256 differs from rows.json")
        if len(task_list) != src["n_tasks"]:
            raise SystemExit(f"{src['tasks']}: {len(task_list)} tasks, rows.json says {src['n_tasks']}")
        print(f"task list {src['tasks']} sha256 {hashlib.sha256((ROOT / src['tasks']).read_bytes()).hexdigest()}"
              f"{' (fallback: repeats ' + a.repeat_round + ')' if a.repeat_round else ''}")
    elif not (a.suite and a.batch and a.rows):
        raise SystemExit("give --round, or --suite, --batch and --rows")
    sel = []
    for spec in a.rows.split(","):
        name, _, k = spec.partition("@")
        if name not in rows["rows"]:
            raise SystemExit(f"unknown row {name}")
        if rows["rows"][name].get("status"):
            raise SystemExit(f"row {name} is {rows['rows'][name]['status']}")
        k = int(k) if k else rows["rows"][name]["k"].get(a.suite)
        if not k:
            raise SystemExit(f"row {name} has no k for suite {a.suite}")
        sel.append((name, k))
    tasks = task_list if task_list is not None else tasks_for(a.suite)
    if a.tasks:
        tasks = tasks[:a.tasks]
    if a.sample:
        if not a.sample_seed:
            raise SystemExit("--sample needs an explicit --sample-seed")
        tasks = sorted(random.Random(a.sample_seed).sample(tasks, a.sample), key=lambda x: (int(x[0]), x[1]))
    items = [dict(item=f"{a.batch}.{row}.{task}.r{run}", suite=a.suite, batch=a.batch, block=blk, row=row,
                  model=rows["rows"][row]["model"], task=task, task_path=path, run=run)
             for blk, task, path in tasks for row, k in sel for run in range(k)]
    rng = random.Random(f"{a.seed}:{a.suite}:{a.batch}")
    for it in items:
        it["_key"] = rng.random()
    items.sort(key=lambda it: (int(it["block"]), it["_key"]))
    out = Path(a.out) / f"{a.suite}_{a.batch}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; schedules are immutable once written")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, SCHEDULE_FIELDS)
        w.writeheader()
        for i, it in enumerate(items):
            it.pop("_key")
            w.writerow(dict(order=i, **it))
    per = {r: k * len(tasks) for r, k in sel}
    print(f"{out}: {len(items)} items, {len(tasks)} tasks, per row {per}")


if __name__ == "__main__":
    main()
