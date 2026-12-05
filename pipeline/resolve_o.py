"""O re-solves: the teacher on the ORIGINAL NVIDIA task in its original environment, with the official tests.

Every O trial goes through pipeline.harbor_jobs.ensure_job (vm/harbor_run.sh teacher-nothink, -n 4 -k 1, verification
on, --artifact /app, env-start retries, resume) on a dataset of symlinks to data/tasks/clean/<clean_dir>, named by the
seed key. The first run's chunks (runs/pipeline/main_c*/jobs/o) used the same call; the two later sets are made here:

  topup     the top-up seeds (data/sets/seeds_topup.csv), as runs/pipeline/o_topup/cNNN/{datasets/o, jobs/o},
            24 seeds per chunk, two chunks at a time. `topup-prep` makes no API calls; it extracts and cleans
            missing task dirs (vm/taskprep/extract_tasks.py, make_clean.py) and checks every task dir. Existing O data
            is never written. Stop gracefully with `touch runs/pipeline/o_topup/STOP` (no new chunk starts).
            Exit code 3: unfinished trials (e.g. balance empty); fix the cause and re-run the same command.
  excluded  the first run's stage-A seeds without a row in data/sft/o.jsonl (its insufficient seeds), as
            runs/pipeline/val_o_excluded/{datasets/o, jobs/o} (one job, -n <n>).

    uv run --with pandas python -m pipeline.resolve_o topup-prep
    uv run --with pandas python -m pipeline.resolve_o topup-run [--shards 2]
    python3 -m pipeline.resolve_o excluded [--n 4]

Reads original task directories, so it is evaluation-side code (never imported by the sealed stages).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.harbor_jobs import ensure_job, job_incomplete

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/tasks/clean"
TOPUP = ROOT / "runs/pipeline/o_topup"
EXCLUDED = ROOT / "runs/pipeline/val_o_excluded"
CHUNK, HARBOR_N, SHARDS, MIN_FREE_GB = 24, 4, 2, 22


# ------------------------------------------------------------------------------------------------------ top-up seeds
def topup_seeds():
    import pandas as pd
    new = pd.read_csv(ROOT / "data/sets/seeds_topup.csv")
    old = pd.read_csv(ROOT / "data/sets/seeds.csv")
    assert new.trial_name.is_unique and new.clean_dir.is_unique, "duplicate seeds or tasks in the top-up list"
    assert not set(new.trial_name) & set(old.trial_name), "top-up list repeats original seeds"
    assert not set(new.clean_dir) & set(old.clean_dir), "top-up list repeats original tasks"
    held = pd.read_csv(ROOT / "data/sets/heldout.csv")
    assert not set(new.clean_dir) & set(held.clean_dir), "top-up list contains held-out tasks"
    return new.sort_values("trial_name").reset_index(drop=True)


def check_task(d: Path, images: set[str]) -> str | None:
    for f in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (d / f).is_file():
            return f"missing {f}"
    base = re.match(r"FROM (\S+)", (d / "environment/Dockerfile").read_text())
    if not base or base.group(1) not in images:
        return f"base image not available: {base and base.group(1)}"
    toml = tomllib.loads((d / "task.toml").read_text())
    t = (toml.get("agent", {}).get("timeout_sec"), toml.get("verifier", {}).get("timeout_sec"))
    if t != (900, 900):
        return f"timeouts {t}"
    return None


def topup_prep():
    df = topup_seeds()
    missing = [c for c in df.clean_dir if not (CLEAN / c).is_dir()]
    if missing:
        lst = TOPUP / "missing_clean_dirs.txt"
        lst.write_text("\n".join(missing) + "\n")
        print(f"[prep] extracting and cleaning {len(missing)} task dirs", flush=True)
        for script, args in (("vm/taskprep/extract_tasks.py", [str(lst)]),
                             ("vm/taskprep/make_clean.py", ["--only", str(lst)])):
            subprocess.run([sys.executable, "-I", str(ROOT / script), *args], cwd=ROOT, check=True)
    images = set(subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                                capture_output=True, text=True, check=True).stdout.split())
    bad = {c: e for c in df.clean_dir if (e := check_task(CLEAN / c, images))}
    assert not bad, f"{len(bad)} bad task dirs, e.g. {list(bad.items())[:5]}"
    for i in range(0, len(df), CHUNK):
        ds = TOPUP / f"c{i // CHUNK:03d}" / "datasets" / "o"
        ds.mkdir(parents=True, exist_ok=True)
        for r in df.iloc[i:i + CHUNK].itertuples():
            d = ds / r.trial_name
            if not d.is_symlink():
                d.symlink_to((CLEAN / r.clean_dir).resolve())
    links = list(TOPUP.glob("c*/datasets/o/*"))
    assert sorted(p.name for p in links) == list(df.trial_name), "dataset entries differ from the top-up list"
    assert all(p.is_dir() for p in links)
    print(f"[prep] ready: {len(df)} trials in {len(list(TOPUP.glob('c*')))} chunks; newly cleaned {len(missing)}")


def remove_own_images(base: Path):
    """Only the images built by this chunk's trials: Harbor names them `<trial dir lowercased>__env-main` (exact
    names, label mtu=1). Never match by task name: other jobs build mtu=1 images too."""
    own = {t.name.lower() + "__env-main" for t in (base / "jobs").glob("*/*") if t.is_dir()}
    refs = subprocess.run(["docker", "images", "--filter", "label=mtu=1", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout.split()
    for ref in refs:
        if ref.split(":")[0] in own:
            subprocess.run(["docker", "rmi", "-f", ref], capture_output=True)


def topup_run(shards: int):
    chunks = sorted(TOPUP.glob("c[0-9][0-9][0-9]"))
    assert sum(len(list((c / "datasets/o").iterdir())) for c in chunks) == len(topup_seeds()), "run topup-prep first"
    halt = threading.Event()

    def one(base: Path):
        ds, jd = base / "datasets" / "o", base / "jobs" / "o"
        if jd.exists() and not job_incomplete(ds, jd):
            return
        free = shutil.disk_usage("/").free / 1e9
        if halt.is_set() or (TOPUP / "STOP").exists() or free < MIN_FREE_GB:
            print(f"[o_topup] not starting {base.name} (halt/STOP/free {free:.0f} GB)", flush=True)
            return
        print(f"[o_topup] chunk {base.name}", flush=True)
        ensure_job("teacher-nothink", ds, "o", base / "jobs", HARBOR_N, verify=True)
        left = job_incomplete(ds, jd) if jd.exists() else [p.name for p in ds.iterdir()]
        if left:
            halt.set()
            print(f"[o_topup] {base.name}: {len(left)} unfinished, stopping", flush=True)
        else:
            remove_own_images(base)

    with ThreadPoolExecutor(shards) as ex:
        list(ex.map(one, chunks))
    done = sum(len(list((c / "datasets/o").iterdir())) - len(job_incomplete(c / "datasets/o", c / "jobs/o"))
               for c in chunks if (c / "jobs/o").exists())
    total = len(topup_seeds())
    print(f"[o_topup] finished {done}/{total}", flush=True)
    sys.exit(0 if done == total else 3)


# ------------------------------------------------------------------------------------------------------ excluded seeds
def excluded(n: int):
    """O re-solves for the first run's stage-A seeds that got no O row (stage-A insufficient)."""
    final = {json.loads(l)["seed"] for l in open(ROOT / "data/sft/o.jsonl")}
    excl = sorted({json.loads(l)["key"] for ch in glob.glob(str(ROOT / "runs/pipeline/main_c*"))
                   for l in open(f"{ch}/stage_a.jsonl")} - final)
    clean = {r["trial_name"]: r["clean_dir"] for f in glob.glob(str(ROOT / "data/sets/chunks/*.csv"))
             for r in csv.DictReader(open(f))}
    ds = EXCLUDED / "datasets" / "o"
    ds.mkdir(parents=True, exist_ok=True)
    for k in excl:
        d = ds / k
        if not d.exists():
            d.symlink_to((ROOT / "data/tasks/clean" / clean[k]).resolve())
    (EXCLUDED / "seeds.json").write_text(json.dumps(excl, indent=0))
    print(f"[val_o] {len(excl)} seeds, n={n}", flush=True)
    sys.exit(ensure_job("teacher-nothink", ds, "o", EXCLUDED / "jobs", n, verify=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("topup-prep")
    r = sub.add_parser("topup-run")
    r.add_argument("--shards", type=int, default=SHARDS, help="chunks run at once (concurrency = 4 x shards)")
    e = sub.add_parser("excluded")
    e.add_argument("--n", type=int, default=4, help="Harbor concurrency")
    a = ap.parse_args()
    if a.cmd == "topup-prep":
        topup_prep()
    elif a.cmd == "topup-run":
        topup_run(a.shards)
    else:
        excluded(a.n)


if __name__ == "__main__":
    main()
