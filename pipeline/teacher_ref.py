"""Teacher re-solves of ORIGINAL tasks outside the training set: the teacher reference on the held-out tasks, and the
teacher under the student eval's context settings (T1, T2).

Reference (analysis plan, "Teacher reference (D4)"): the teacher runs exactly as in the O re-solves, through
pipeline.harbor_jobs.ensure_job (vm/harbor_run.sh teacher-nothink, -n 4 -k 1, verification on, --artifact /app,
env-start retries, resume). Layout: runs/teacher_ref/<out>/cNNN/{datasets/o, jobs/o}, 24 tasks per chunk, entries named
by clean_dir, order shuffled with random.Random(20261127). Chunks run in parallel according to runs/teacher_ref/SHARDS
(re-read before each chunk; concurrency = 4 x SHARDS). No new chunk starts if runs/teacher_ref/STOP exists, after
--stop-after, below 30 GB free, when the projected cost of all 600 trials exceeds $8, or after a chunk was left
unfinished (exit 3).

    uv run --with pandas python -m pipeline.teacher_ref ref-prep --csv data/sets/heldout.csv --out heldout_r1
    python3 -m pipeline.teacher_ref ref-run --out heldout_r1 [--stop-after 2026-11-28T00:45Z]

Capped (analysis plan amendment 2026-11-30 ~19:30Z, T1 and T2):
  t1: the heldout_r1 dataset entries, same chunks -> runs/teacher_ref/heldout_r1c/ (report: vm/eval/t1_report.py).
  t2: the dataset entry of the counted o_v2 trial of every o_v2 row (original task, verbatim instruction)
      -> runs/pipeline/o_capped/ (exported as o_v2c by pipeline/export_o_capped.py). Layout as the reference.
The teacher is `vm/harbor_run.sh teacher-nothink` plus the student context settings of vm/eval/rows.json as agent
kwargs (capped_harbor). model_info carries only the context limits: the students' zero cost fields are left out so
that Harbor keeps the API prices. Only the first launch of a job adds the kwargs; a resume reads them from the job's
config.json. Two chunks at a time (-n 4 each) across the sets given; a second chunk starts only while the 5-min load is
<= 8. No new chunk if runs/teacher_ref/STOP exists, below 28 GiB free, when the projected cost of all T1+T2 trials
exceeds $20, or after a chunk was left unfinished (exit 3).

    python3 -m pipeline.teacher_ref capped-prep                     # no API calls
    python3 -m pipeline.teacher_ref capped-check --task <dir>       # one trial, outside both outputs
    python3 -m pipeline.teacher_ref capped-run --set t1 [t2]

Reads original task directories, so it is evaluation-side code (never imported by the sealed stages).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pipeline.harbor_jobs as hj

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "runs/teacher_ref"
SETS = {"t1": REF / "heldout_r1c", "t2": ROOT / "runs/pipeline/o_capped"}
CHUNK, HARBOR_N = 24, 4
REF_MIN_FREE_GB, REF_TOTAL_TRIALS, REF_CAP_USD = 30, 600, 8.0
SLOTS, CAPPED_MIN_FREE_GB, CAPPED_TOTAL_TRIALS, CAPPED_CAP_USD, MAX_LOAD = 2, 28, 1392, 20.0, 8.0


def remove_own_images(base: Path):
    """Only the images built by this chunk's trials: Harbor names them `<trial dir lowercased>__env-main` (exact
    names, label mtu=1). Never match by task name: other jobs build mtu=1 images too."""
    own = {t.name.lower() + "__env-main" for t in (base / "jobs").glob("*/*") if t.is_dir()}
    refs = subprocess.run(["docker", "images", "--filter", "label=mtu=1", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout.split()
    for ref in refs:
        if ref.split(":")[0] in own:
            subprocess.run(["docker", "rmi", "-f", ref], capture_output=True)


# ------------------------------------------------------------------------------------------------------ reference
def ref_prep(csv: str, out: Path):
    import pandas as pd
    df = pd.read_csv(ROOT / csv)
    assert df.clean_dir.is_unique, "duplicate tasks"
    names = sorted(df.clean_dir)
    random.Random(20261127).shuffle(names)
    for i, c in enumerate(names):
        src = (ROOT / "data/tasks/clean" / c).resolve()
        assert all((src / f).is_file() for f in ("task.toml", "instruction.md", "tests/test.sh")), f"bad task {c}"
        ds = out / f"c{i // CHUNK:03d}" / "datasets" / "o"
        ds.mkdir(parents=True, exist_ok=True)
        if not (ds / c).is_symlink():
            (ds / c).symlink_to(src)
    assert sorted(p.name for p in out.glob("c*/datasets/o/*")) == sorted(names), "dataset differs from the task list"
    print(f"[prep] {out.name}: {len(names)} tasks in {len(list(out.glob('c*')))} chunks")


def ref_spent() -> tuple[int, float]:
    n, usd = 0, 0.0
    for f in REF.glob("*/c*/jobs/o/*/result.json"):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("finished_at"):
            n += 1
            usd += (r.get("agent_result") or {}).get("cost_usd") or 0
    return n, usd


def ref_run(out: Path, stop_after: datetime | None):
    chunks = sorted(out.glob("c[0-9][0-9][0-9]"))
    assert chunks, "run ref-prep first"
    todo = [c for c in chunks if not (c / "jobs/o").exists() or hj.job_incomplete(c / "datasets/o", c / "jobs/o")]
    lock, halt = threading.Lock(), threading.Event()
    shards = lambda: int((REF / "SHARDS").read_text()) if (REF / "SHARDS").exists() else 2

    def why_stop() -> str | None:
        n, usd = ref_spent()
        if halt.is_set():
            return "a chunk was left unfinished"
        if (REF / "STOP").exists():
            return "STOP file"
        if stop_after and datetime.now(timezone.utc) >= stop_after:
            return "past --stop-after"
        if shutil.disk_usage("/").free / 1e9 < REF_MIN_FREE_GB:
            return "low disk"
        if n >= CHUNK and usd / n * REF_TOTAL_TRIALS > REF_CAP_USD:
            return f"projected cost ${usd / n * REF_TOTAL_TRIALS:.2f} over ${REF_CAP_USD}"
        return None

    def worker(idx: int):
        while idx < shards():
            with lock:
                if not todo or (reason := why_stop()):
                    if todo:
                        print(f"[teacher_ref] worker {idx} stops: {reason}", flush=True)
                    return
                base = todo.pop(0)
            ds, jd = base / "datasets/o", base / "jobs/o"
            print(f"[teacher_ref] {time.strftime('%H:%M:%SZ', time.gmtime())} chunk {base.name}", flush=True)
            hj.ensure_job("teacher-nothink", ds, "o", base / "jobs", HARBOR_N, verify=True)
            left = hj.job_incomplete(ds, jd) if jd.exists() else [p.name for p in ds.iterdir()]
            if left:
                halt.set()
                print(f"[teacher_ref] {base.name}: {len(left)} unfinished", flush=True)
            else:
                remove_own_images(base)

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(worker, range(2)))
    total = sum(1 for _ in out.glob("c*/datasets/o/*"))
    done = sum(len(list((c / "datasets/o").iterdir())) - len(hj.job_incomplete(c / "datasets/o", c / "jobs/o"))
               for c in chunks if (c / "jobs/o").exists())
    n, usd = ref_spent()
    print(f"[teacher_ref] {out.name} finished {done}/{total}; teacher spend so far ${usd:.2f} over {n} trials",
          flush=True)
    sys.exit(0 if done == total else 3)


# ------------------------------------------------------------------------------------------------------ capped (T1, T2)
def context_kwargs() -> list[str]:
    rows = json.loads((ROOT / "vm/eval/rows.json").read_text())
    ag, max_tokens = rows["agent_settings"], rows["sampling"]["nothink"]["max_tokens"]
    kw = {
        "enable_summarize": ag["enable_summarize"],
        "proactive_summarization_threshold": ag["proactive_summarization_threshold"],
        "qwen_token_count": ag["qwen_token_count"],
        "model_info": {"max_input_tokens": ag["max_input_tokens"], "max_output_tokens": ag["max_input_tokens"]},
        # replaces the wrapper's llm_call_kwargs: the same thinking switch plus the students' per-turn limit
        "llm_call_kwargs": {"extra_body": {"thinking": {"type": "disabled"}}, "max_tokens": max_tokens},
    }
    return [x for k, v in kw.items() for x in ("--ak", f"{k}={json.dumps(v)}")]


def capped_harbor(mode: str, dataset: Path, job: str, jobs_dir: Path, n: int, verify: bool) -> int:
    """harbor_jobs.harbor plus the student context kwargs."""
    args = [str(ROOT / "vm/harbor_run.sh"), mode, "-p", str(dataset), "-o", str(jobs_dir), "--job-name", job,
            "-n", str(n), "-k", "1", "-q", "-y", "--artifact", "/app", *context_kwargs()]
    assert verify
    print(f"[harbor] {job}: {len(list(dataset.iterdir()))} tasks", flush=True)
    return subprocess.run(args, cwd=ROOT).returncode


def use_capped_harbor():
    hj.harbor = capped_harbor  # ensure_job calls it for a job's first launch


def make_chunks(out: Path, chunks: list[list[tuple[str, Path]]]):
    for i, entries in enumerate(chunks):
        ds = out / f"c{i:03d}" / "datasets" / "o"
        ds.mkdir(parents=True, exist_ok=True)
        for name, src in entries:
            assert all((src / f).is_file() for f in ("task.toml", "instruction.md", "tests/test.sh")), f"bad {src}"
            if not (ds / name).is_symlink():
                (ds / name).symlink_to(src)
    want = sorted(n for c in chunks for n, _ in c)
    assert sorted(p.name for p in out.glob("c*/datasets/o/*")) == want, "dataset differs from the task list"
    print(f"[prep] {out.name}: {len(want)} tasks in {len(chunks)} chunks")


def capped_prep():
    r1 = sorted((REF / "heldout_r1").glob("c[0-9][0-9][0-9]"))
    t1 = [[(p.name, p.resolve()) for p in sorted((c / "datasets/o").iterdir())] for c in r1]
    assert sum(map(len, t1)) == 300
    make_chunks(SETS["t1"], t1)

    seeds = {l.strip() for l in (ROOT / "data/sets/train_seeds_v2.txt").read_text().split()}
    entries = {}
    with (ROOT / "data/sft/o_v2.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            trial = ROOT / row["source"]
            path = Path(json.loads((trial / "config.json").read_text())["task"]["path"])
            if not path.exists():  # post-run sweep seeds: dataset moved from <chunk>/sweep/ into the chunk
                path = Path(str(path).replace("/sweep/datasets/", "/datasets/"))
            assert path.name == row["seed"], (row["seed"], path)
            src = path.resolve()
            assert src.parent == ROOT / "data/tasks/clean", (row["seed"], src)
            entries[row["seed"]] = src
    assert set(entries) == seeds and len(seeds) == 1092 and len(set(entries.values())) == 1092
    names = sorted(entries)
    random.Random(20261130).shuffle(names)
    make_chunks(SETS["t2"], [[(n, entries[n]) for n in names[i:i + CHUNK]] for i in range(0, len(names), CHUNK)])


def capped_check(task: str):
    """One trial of one heldout_r1 task under the new settings, outside both outputs."""
    use_capped_harbor()
    src = next((REF / "heldout_r1").glob(f"c*/datasets/o/{task}")).resolve()
    base = REF / "check_r1c"
    make_chunks(base, [[(task, src)]])
    hj.ensure_job("teacher-nothink", base / "c000/datasets/o", "o", base / "c000/jobs", 1, verify=True)
    remove_own_images(base / "c000")


def capped_spent() -> tuple[int, float]:
    n, usd = 0, 0.0
    for out in SETS.values():
        for f in out.glob("c*/jobs/o/*/result.json"):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            if r.get("finished_at"):
                n += 1
                usd += (r.get("agent_result") or {}).get("cost_usd") or 0
    return n, usd


def live_chunks(chunks: list[Path]) -> set[Path]:
    """Chunks with a running Harbor job, e.g. left behind by a driver that was replaced."""
    args = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout.splitlines()
    jobs = [a for a in args if "bin/harbor " in a]
    return {c for c in chunks if any(f"{c / 'jobs'}" in a for a in jobs)}


def say(msg: str):
    print(f"[capped] {time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def capped_run(sets: list[str]):
    """Run the given sets together, SLOTS chunks (4 trials each) at a time; a freed slot goes to the set with fewer
    running chunks. A chunk whose Harbor job is already running counts as a slot; once that job exits it is
    finalized here (resumed if incomplete, images removed)."""
    use_capped_harbor()
    chunks = {s: sorted(SETS[s].glob("c[0-9][0-9][0-9]")) for s in sets}
    assert all(chunks.values()), "run capped-prep first"
    everything = [c for s in sets for c in chunks[s]]
    external = live_chunks(everything)
    todo = {s: [c for c in chunks[s] if c not in external
                and (not (c / "jobs/o").exists() or hj.job_incomplete(c / "datasets/o", c / "jobs/o"))]
            for s in sets}
    set_of = {c: s for s in sets for c in chunks[s]}
    halt = threading.Event()
    mine: dict[Path, threading.Thread] = {}
    for c in external:
        say(f"already running: {c.parent.name}/{c.name}")

    def work(base: Path):
        ds, jd = base / "datasets/o", base / "jobs/o"
        try:
            hj.ensure_job("teacher-nothink", ds, "o", base / "jobs", HARBOR_N, verify=True)
            left = hj.job_incomplete(ds, jd) if jd.exists() else [p.name for p in ds.iterdir()]
        except Exception as e:  # a failed chunk must stop the queue, not vanish with its thread
            left = [repr(e)]
        if left:
            halt.set()
            say(f"{base.parent.name}/{base.name}: {len(left)} unfinished {left[:3]}")
        else:
            remove_own_images(base)

    def start(base: Path):
        mine[base] = threading.Thread(target=work, args=(base,))
        mine[base].start()

    def why_stop() -> str | None:
        n, usd = capped_spent()
        if halt.is_set():
            return "a chunk was left unfinished"
        if (REF / "STOP").exists():
            return "STOP file"
        if shutil.disk_usage("/").free / 2**30 < CAPPED_MIN_FREE_GB:
            return "low disk"
        if n >= CHUNK and usd / n * CAPPED_TOTAL_TRIALS > CAPPED_CAP_USD:
            return f"projected cost ${usd / n * CAPPED_TOTAL_TRIALS:.2f} over ${CAPPED_CAP_USD}"
        return None

    announced = None
    while True:
        mine = {c: t for c, t in mine.items() if t.is_alive()}
        for c in external - live_chunks(list(external)):
            external.discard(c)
            say(f"finalizing {c.parent.name}/{c.name}")
            start(c)
        reason = why_stop()
        if reason and reason != announced:
            say(f"no new chunk: {reason}")
        announced = reason
        while not reason and any(todo.values()):
            active = list(mine) + list(external)
            if len(active) >= SLOTS or (active and os.getloadavg()[1] > MAX_LOAD):
                break
            s = min((s for s in sets if todo[s]), key=lambda s: sum(set_of[c] == s for c in active))
            base = todo[s].pop(0)
            say(f"chunk {base.parent.name}/{base.name} load {os.getloadavg()[1]:.1f}")
            start(base)
        if not mine and not external and (reason or not any(todo.values())):
            break
        time.sleep(20)
    complete = True
    for s in sets:
        total = sum(1 for _ in SETS[s].glob("c*/datasets/o/*"))
        done = sum(len(list((c / "datasets/o").iterdir())) - len(hj.job_incomplete(c / "datasets/o", c / "jobs/o"))
                   for c in chunks[s] if (c / "jobs/o").exists())
        complete &= done == total
        say(f"{SETS[s].name} finished {done}/{total}")
    n, usd = capped_spent()
    say(f"T1+T2 spend so far ${usd:.2f} over {n} trials")
    sys.exit(0 if complete else 3)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ref-prep")
    p.add_argument("--out", required=True, help="output dir under runs/teacher_ref/")
    p.add_argument("--csv", required=True, help="task list with a clean_dir column")
    r = sub.add_parser("ref-run")
    r.add_argument("--out", required=True)
    r.add_argument("--stop-after", help="UTC time, e.g. 2026-11-28T00:45Z: no new chunk after it")
    sub.add_parser("capped-prep")
    c = sub.add_parser("capped-check")
    c.add_argument("--task", required=True, help="a heldout_r1 dataset entry")
    cr = sub.add_parser("capped-run")
    cr.add_argument("--set", nargs="+", choices=list(SETS), required=True)
    a = ap.parse_args()
    if a.cmd == "ref-prep":
        ref_prep(a.csv, REF / a.out)
    elif a.cmd == "ref-run":
        ref_run(REF / a.out, datetime.fromisoformat(a.stop_after.replace("Z", "+00:00")) if a.stop_after else None)
    elif a.cmd == "capped-prep":
        capped_prep()
    elif a.cmd == "capped-check":
        capped_check(a.task)
    else:
        capped_run(a.set)


if __name__ == "__main__":
    main()
