"""Build and verify the round-2 held-out tasks, and write the final list.

    nohup vm/.venv-harbor/bin/python -m analysis.heldout_round2_verify run > runs/heldout_expand/round2/verify.log 2>&1 &
    vm/.venv-harbor/bin/python -m analysis.heldout_round2_verify finalize
    vm/.venv-harbor/bin/python -m analysis.heldout_round2_verify round1 [--until 2026-11-28T00:45Z]

The NVIDIA tasks ship no reference solution (solution/ is empty), so there is no oracle run. Each task is run once
through Harbor with the `nop` agent (no model, no API call): the image must build, the official verifier must run to
its end and write ctrf.json, and its setup must show no network error. This is the eval's own "ok" outcome
(vm/eval/common.py:classify, held-out rule). A task that is not ok is run a second time; if still not ok it is
replaced by the next task of the same (subset, domain) cell in order.csv; more than 15 replacements stop the run
(decision 2026-11-27: that would be a selection difference from round 1). Reward is recorded and never used to replace
a task. `round1` runs the same check on the existing 300, record only (round1_verify.csv), in a seeded random order
so that a run cut short by --until (no new chunk after that time) is a random sample; it can be resumed. Runs go in small chunks whose concurrency follows load1; below 20 GB free disk the run stops.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vm/eval"))
from common import classify, read_result  # noqa: E402

OUT = ROOT / "runs/heldout_expand/round2"
JOBS = OUT / "verify_jobs"
MAX_ATTEMPTS = 2
CHUNK = 6
MIN_FREE_GB = 20
MAX_REPLACED = 15


def attempts(prefix: str = "mtu-r2verify") -> dict[str, list[dict]]:
    """clean_dir -> outcomes of its finished attempts, oldest job first."""
    out: dict[str, list[dict]] = {}
    for job in sorted(JOBS.glob(prefix + "-*")):
        for d in sorted(p for p in job.iterdir() if p.is_dir()):
            r = read_result(d)
            if r is None:
                continue
            name = Path(r["config"]["task"]["path"]).name
            cls, f = classify(d, "heldout")
            rec = {"job": job.name, "trial": d.name, "cls": cls, "exc": f["exc"], "ctrf": f["ctrf"],
                   "net": f["net_signature"], "reward": f["reward"], "tests": None, "passed": None, "dep_warn": 0}
            if f["ctrf"]:
                try:
                    s = json.loads((d / "verifier/ctrf.json").read_text())["results"]["summary"]
                    rec.update(tests=s["tests"], passed=s["passed"])
                except (ValueError, KeyError):
                    rec.update(cls="suspect", ctrf=False)
            log = d / "verifier/test-stdout.txt"
            if log.exists():
                rec["dep_warn"] = log.read_text(errors="replace").count("Warning: Failed to install")
            out.setdefault(name, []).append(rec)
    return out


def selection(done: dict) -> tuple[list[dict], list[str], list[dict]]:
    """(selected rows so far, task dirs still to run, replaced rows with their reason), walking each cell in order."""
    cells: dict[tuple, list[dict]] = {}
    for r in csv.DictReader(open(OUT / "order.csv")):
        cells.setdefault((r["subset"], r["domain"]), []).append(r)
    near = {r["clean_dir"]: r for r in csv.DictReader(open(OUT / "neardup.csv")) if r["group"] == "candidate"}
    chosen, todo, dropped = [], [], []
    for cell, rows in sorted(cells.items()):
        quota, have = int(rows[0]["cell_quota"]), 0
        for r in sorted(rows, key=lambda x: int(x["rank"])):
            if have == quota:
                break
            c = r["clean_dir"]
            assert c in near, f"cell {cell} ran out of extracted candidates at {c}"
            if near[c]["drop"] == "1":
                dropped.append({**r, "reason": "near-duplicate"})
                continue
            a = done.get(c, [])
            if any(x["cls"] == "ok" for x in a):
                chosen.append(r)
                have += 1
            elif len(a) >= MAX_ATTEMPTS:
                why = "; ".join(f"{x['cls']} exc={x['exc'] or '-'} ctrf={x['ctrf']} net={x['net']}" for x in a)
                dropped.append({**r, "reason": why})
            else:
                todo.append(c)
                have += 1  # assume it passes; if it fails it is dropped above and the next rank is taken
    return chosen, todo, dropped


def run_chunks(prefix: str, state, max_n: int, until: float = float("inf")):
    """Run chunks until `state(done)` returns nothing left to do; `state` returns (todo, progress text)."""
    JOBS.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "DOCKER_HOST") if k in os.environ}
    n_job = len(list(JOBS.glob(prefix + "-*")))
    while True:
        done = attempts(prefix)
        todo, text = state(done)
        if not todo:
            print("complete:", text, flush=True)
            return
        if time.time() >= until:
            print("deadline reached:", text, flush=True)
            return
        free = shutil.disk_usage("/").free / 2**30
        if free < MIN_FREE_GB:
            sys.exit(f"stop: {free:.1f} GB free")
        load = os.getloadavg()[0]
        n = min(max_n, 3 if load < 4.5 else 2 if load < 6.5 else 1 if load < 8 else 0)
        if not n:
            print(time.strftime("%H:%M:%SZ", time.gmtime()), f"wait: load1 {load:.1f}", flush=True)
            time.sleep(60)
            continue
        todo.sort(key=lambda c: len(done.get(c, [])))  # first attempts before re-runs
        batch = todo[:CHUNK if n > 1 else 2]
        n_job += 1
        name = f"{prefix}-{n_job:03d}"
        ds = OUT / "verify_ds" / name
        ds.mkdir(parents=True)
        for c in batch:
            (ds / c).symlink_to(ROOT / "data/tasks/clean" / c)
        t = time.time()
        with open(OUT / "verify_harbor.log", "a") as log:
            rc = subprocess.run([str(ROOT / "vm/.venv-harbor/bin/harbor"), "run", "-p", str(ds), "-a", "nop", "-n",
                                 str(n), "-o", str(JOBS), "--job-name", name, "--yes"], env=env, cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        after = attempts(prefix)
        got = [after[c][-1] for c in batch if len(after.get(c, [])) > len(done.get(c, []))]
        print(time.strftime("%H:%M:%SZ", time.gmtime()), name, f"n={n} load1={load:.1f} rc={rc} {time.time() - t:.0f}s",
              f"ok={sum(x['cls'] == 'ok' for x in got)}/{len(batch)}", state(after)[1], f"free={free:.0f}GB", flush=True)
        if not got:
            sys.exit(f"stop: {name} produced no result (rc={rc}); see verify_harbor.log")


def run():
    def state(done):
        chosen, todo, dropped = selection(done)
        if len(dropped) > MAX_REPLACED:
            sys.exit(f"stop: {len(dropped)} replacements (more than {MAX_REPLACED}); check the draw by hand")
        ok = sum(any(x["cls"] == "ok" for x in done.get(r["clean_dir"], [])) for r in chosen)
        return todo, f"ok_selected={ok} todo={len(todo)} replaced={len(dropped)}"

    run_chunks("mtu-r2verify", state, 3)


def round1():
    """Record only: the same check (one re-run if not ok) on the existing 300; nothing is replaced."""
    held = [r["clean_dir"] for r in csv.DictReader(open(ROOT / "data/sets/heldout.csv"))]
    random.Random(20261128).shuffle(held)
    until = float("inf")
    if "--until" in sys.argv:
        until = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1].replace("Z", "+00:00")).timestamp()

    def state(done):
        todo = [c for c in held if not any(x["cls"] == "ok" for x in done.get(c, [])) and len(done.get(c, [])) < MAX_ATTEMPTS]
        ok = sum(any(x["cls"] == "ok" for x in done.get(c, [])) for c in held)
        bad = sum(c not in todo and not any(x["cls"] == "ok" for x in done.get(c, [])) for c in held)
        return todo, f"ok={ok} todo={len(todo)} not_ok_twice={bad}"

    run_chunks("mtu-r1verify", state, 2, until)
    done = attempts("mtu-r1verify")
    write_attempts(OUT / "round1_verify.csv", done, set(held))
    describe(f"round1 ({len(done)} of 300 tasks run)", [(c, done[c]) for c in held if c in done])


def write_attempts(path: Path, done: dict, selected: set):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["clean_dir", "selected", "attempt", "job", "trial", "cls", "exc", "ctrf", "net", "reward",
                               "tests", "passed", "dep_warn"])
        w.writeheader()
        for c, a in sorted(done.items()):
            w.writerows({"clean_dir": c, "selected": int(c in selected), "attempt": i + 1, **x} for i, x in enumerate(a))


def describe(label: str, rows: list[tuple[str, list[dict]]]):
    """The same facts for both rounds, from each task's first ok attempt."""
    last = {c: next((x for x in a if x["cls"] == "ok"), None) for c, a in rows}
    ok = {c: x for c, x in last.items() if x}
    print(f"{label}: {len(ok)}/{len(rows)} ok ({sum(a[0]['cls'] == 'ok' for _, a in rows)} on the first attempt); not ok: "
          f"{[c for c, x in last.items() if not x]}")
    print(f"{label}: nop reward 1: {[c for c, x in ok.items() if x['reward'] > 0]}; zero tests collected: "
          f"{sum(x['tests'] == 0 for x in ok.values())}; with a failed test dependency: "
          f"{sum(x['dep_warn'] > 0 for x in ok.values())}")


def finalize():
    done = attempts()
    chosen, todo, dropped = selection(done)
    assert not todo and len(chosen) == 300 and len({r["clean_dir"] for r in chosen}) == 300, (len(chosen), len(todo))
    held = list(csv.DictReader(open(ROOT / "data/sets/heldout.csv")))
    assert not {r["clean_dir"] for r in chosen} & {r["clean_dir"] for r in held}
    cols = ["subset", "domain", "task", "trial_name", "clean_dir", "final_n_files", "final_n_lines", "batch"]
    final = OUT.parent / "round2_300.csv"
    with open(final, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({**r, "batch": "round2"} for r in sorted(chosen, key=lambda r: r["clean_dir"]))
    with open(OUT / "replacements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["subset", "domain", "rank", "clean_dir", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(dropped)
    write_attempts(OUT / "verify.csv", done, {r["clean_dir"] for r in chosen})
    ds = ROOT / "runs/eval/datasets/heldout_round2"
    ds.mkdir(parents=True, exist_ok=True)
    for r in chosen:
        link = ds / r["clean_dir"]
        if not link.is_symlink():
            link.symlink_to(ROOT / "data/tasks/clean" / r["clean_dir"])
    assert sorted(os.listdir(ds)) == sorted(r["clean_dir"] for r in chosen)
    keep = ROOT / "data/sets/keep_clean_dirs.txt"
    have = set(keep.read_text().split())
    new = [r["clean_dir"] for r in chosen if r["clean_dir"] not in have]
    with open(keep, "a") as f:
        f.writelines(c + "\n" for c in new)
    near = {r["clean_dir"]: r for r in csv.DictReader(open(OUT / "neardup.csv"))}
    for label, rows in (("round1", held), ("round2", chosen)):
        for m in ("word_cos", "char_cos", "jac5"):
            v = sorted(float(near[r["clean_dir"]][m]) for r in rows)
            print(f"{label} {m}: median {(v[149] + v[150]) / 2:.4f} max {v[-1]:.4f} over 0.8: {sum(x > 0.8 for x in v)}")
    describe("round2", [(r["clean_dir"], done[r["clean_dir"]]) for r in chosen])
    print(f"replaced: {len(dropped)}; keep list +{len(new)}")
    print("sha256", hashlib.sha256(final.read_bytes()).hexdigest(), final.relative_to(ROOT))


if __name__ == "__main__":
    {"run": run, "finalize": finalize, "round1": round1}[sys.argv[1]]()
