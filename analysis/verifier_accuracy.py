"""Verifier-accuracy study (C6), EVALUATION side (reads original-task results; analysis code, outside the sealed
build). Build side: pipeline/cc/vacc_build.py. Suites are built by the pipeline's own verifier stage from the R1
instruction; references are O's official reward (O workspace) and the official result of R1's replayed command stream
(R1 workspace, from analysis/replay_transfer).

  eval --target O|R1 : for each accepted suite (rerun_cc/vacc/<key>/verifier.json status "ok"), rebuild the seed's
        completed image (pipeline.cc.rebuild_image, tag mtu-rcc-vacce:<key>, removed afterwards), replace /app with
        the target trial's saved final workspace (artifacts/app), and run the suite exactly as check_suite runs it:
        pytest from cwd /app, full junit read, cross-checked against pytest's summary line.
        Verdict "solved" means >= 1 test ran and every test passed. Reference: O, the counted O trial's official
        reward == 1.0 (pipeline/export_o_s.py's rule: earliest ok trial in the seed's root from data/sft/o_v2.meta.json).
        R1, the replay transfer's official result for R1's replayed commands, read from --r1-ref (JSONL with key and
        official_pass); without it the R1 rows carry official = None.
        Rows go to rerun_cc/vacc/eval_<target>.jsonl and the run resumes. The /app path differences between the target's
        final workspace and the reconstructed initial one are recorded, to tag workspace drift.
  report : build outcomes and acceptance rate; per target, accuracy, precision, recall and Cohen's kappa with 95%
        bootstrap CIs (10,000 resamples over seeds), confusion matrix, per-domain, disagreements. Output:
        rerun_cc/vacc/report.json.

  uv run --with numpy python -m analysis.verifier_accuracy eval --target O [--workers 4]
  uv run --with numpy python -m analysis.verifier_accuracy report
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import subprocess
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RCC = ROOT / "runs/pipeline/rerun_cc"
VACC = RCC / "vacc"
SAMPLE = ROOT / "runs/analysis/replay_transfer/r1_vacc_200.txt"
RUN = ("cd /app && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /tmp/mtu_tests/test_outputs.py -rA -p no:cacheprovider "
       "--junitxml=/tmp/mtu_junit.xml -q")  # check_suite's command, verbatim


def metrics(pairs, n_boot=10000, seed=0):
    """Accuracy, precision, recall and Cohen's kappa of (verdict, official) pairs, with 95% percentile CIs from
    n_boot bootstrap resamples over the pairs (seeds)."""
    import numpy as np
    def m(ps):
        tp = sum(v and o for v, o in ps); tn = sum((not v) and (not o) for v, o in ps)
        fp = sum(v and not o for v, o in ps); fn = sum((not v) and o for v, o in ps)
        n = len(ps)
        acc = (tp + tn) / n if n else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2 if n else float("nan")
        kappa = (acc - pe) / (1 - pe) if n and pe != 1 else float("nan")
        return {"acc": acc, "precision": prec, "recall": rec, "kappa": kappa}, {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
    point, cm = m(pairs)
    rng = random.Random(seed)
    boots = collections.defaultdict(list)
    for _ in range(n_boot):
        b = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        for k, val in m(b)[0].items():
            if val == val:
                boots[k].append(val)
    ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in boots.items()}
    return {"n": len(pairs), "confusion": cm, **{k: (round(v, 3) if v == v else None) for k, v in point.items()},
            "ci95": ci}


def keys() -> list[str]:
    return [l.strip() for l in SAMPLE.read_text().splitlines() if l.strip()]


def o_trials(want: set[str]) -> dict[str, Path]:
    """The O exporter's counted trial per seed: earliest status-ok trial in the seed's o_v2 root."""
    import pipeline.sft_format as E
    meta = json.loads((ROOT / "data/sft/o_v2.meta.json").read_text())
    root_of = meta["o_root_of_seed"]
    clean2key = {}
    for f in glob.glob(str(ROOT / "data/sets/*.csv")) + glob.glob(str(ROOT / "data/sets/chunks/*.csv")):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row.get("clean_dir") and row.get("trial_name"):
                    clean2key[row["clean_dir"]] = row["trial_name"]
    found = collections.defaultdict(list)
    for root in sorted({root_of[k] for k in want if k in root_of}):
        for d in sorted(glob.glob(str(ROOT / root))):
            for p in sorted(Path(d).glob("*/result.json")):
                t = E.load_trial(p, clean2key)
                if t["key"] in want and root_of.get(t["key"]) == root and t["status"] == "ok":
                    found[t["key"]].append((t["started_at"], p.parent))
    return {k: sorted(v)[0][1] for k, v in found.items()}


def r1_trial(key: str) -> Path | None:
    ts = [Path(p).parent for p in glob.glob(str(RCC / "resolve/r1/jobs" / f"t-{key.replace('__', '-')}" / "*/result.json"))]
    return ts[0] if len(ts) == 1 else None


def apply_suite(image: str, app_dir: Path, test_src: str) -> dict:
    from pipeline.sandbox import Sandbox
    from pipeline.suite_check import ENSURE_PYTEST
    with Sandbox(image, "vaccev", network=True, cpus=1, memory="2g") as sb:
        ens = sb.exec(ENSURE_PYTEST, timeout=600)
        if ens.exit_code != 0:
            return {"verdict": None, "error": "pytest unavailable"}
        sb.exec("rm -rf /app", timeout=120)
        cp = subprocess.run(["docker", "cp", str(app_dir), f"{sb.name}:/app"], capture_output=True, timeout=600)
        if cp.returncode != 0:
            return {"verdict": None, "error": "copy failed: " + cp.stderr.decode()[:200]}
        sb.write_file("/tmp/mtu_tests/test_outputs.py", test_src)
        run = sb.exec(RUN, timeout=900)
        xml = sb.exec("cat /tmp/mtu_junit.xml", timeout=60, max_chars=10 ** 9).output
    last = run.output.strip().splitlines()[-1] if run.output.strip() else ""
    try:
        root = ET.fromstring(xml[xml.find("<"):])
    except ET.ParseError:
        return {"verdict": None, "error": "no junit xml", "summary": last, "tail": run.output[-1500:]}
    passed, failed, errored = [], [], []
    for tc in root.iter("testcase"):
        name = tc.get("name")
        (errored if tc.find("error") is not None or tc.find("skipped") is not None
         else failed if tc.find("failure") is not None else passed).append(name)
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is not None and int(suite.get("errors", 0)) > len(errored):
        errored.append("<collection>")
    summary = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|errors)\b", last)}
    complete = not summary or summary.get("passed", 0) + summary.get("failed", 0) == len(passed) + len(failed)
    return {"verdict": bool(passed) and not failed and not errored if complete else None,
            "n_passed": len(passed), "failed": failed, "errored": errored, "junit_complete": complete,
            "summary": last, "pytest_exit": run.exit_code}


def initial_paths(key: str) -> set[str]:
    with tarfile.open(RCC / "seeds" / key / "app.tar") as tf:
        return {m.name[len("app/"):] for m in tf.getmembers() if m.isfile() and m.name.startswith("app/")}


def evaluate(a):
    from pipeline.cc.rebuild_image import rebuild, remove
    from pipeline.cc.rerun import safe
    ks = keys()
    target = a.target
    out = VACC / f"eval_{target.lower()}.jsonl"
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    ref = {}
    if target == "O":
        trials = o_trials(set(ks))
    else:
        trials = {k: r1_trial(k) for k in ks}
        if a.r1_ref:
            for l in open(a.r1_ref):
                r = json.loads(l)
                ref[r["key"]] = r.get("official_pass")
    todo = []
    for k in ks:
        v = VACC / k / "verifier.json"
        if k in done or not v.exists() or json.loads(v.read_text()).get("status") != "ok":
            continue
        todo.append(k)
    lock, state = threading.Lock(), {"running": 0}

    def acquire():
        while True:
            with lock:
                if state["running"] < a.workers and os.getloadavg()[0] < a.max_load:
                    state["running"] += 1
                    return
            time.sleep(20)

    def one(k):
        acquire()
        tag = "mtu-rcc-vacce:" + safe(k)
        t0 = time.time()
        try:
            tdir = trials.get(k)
            if tdir is None or not (tdir / "artifacts/app").is_dir():
                r = {"verdict": None, "error": "no target workspace"}
                official, final = None, set()
            else:
                res = json.loads((tdir / "result.json").read_text())
                if target == "O":
                    rw = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
                    official = None if rw is None else rw == 1.0
                else:
                    official = ref.get(k)
                rb = rebuild(k, tag=tag, allow_replay=True)
                r = apply_suite(tag, tdir / "artifacts/app", (VACC / k / "test_outputs.py").read_text())
                r["rebuild_path"] = rb.get("path")
                final = {str(p.relative_to(tdir / "artifacts/app")) for p in (tdir / "artifacts/app").rglob("*")
                         if p.is_file()}
        except Exception as e:  # noqa: BLE001 - recorded
            r, official, final = {"verdict": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}, None, set()
            tdir = trials.get(k)
        finally:
            remove(tag)
            with lock:
                state["running"] -= 1
        init = initial_paths(k)
        rec = {"key": k, "domain": k.split("_task_")[0], "target": target, "trial": str(tdir.relative_to(ROOT)) if tdir else None,
               "official": official, **r, "only_in_recon_initial": sorted(init - final)[:20] if final else [],
               "only_in_target_final": sorted(final - init)[:20], "seconds": round(time.time() - t0, 1)}
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[vacc-eval {target}] {k}: verifier={rec['verdict']} official={official} {rec['seconds']}s", flush=True)

    print(f"[vacc-eval {target}] {len(todo)} accepted suites to apply", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, todo))


def report(a):
    ks = keys()
    build = {}
    for l in (VACC / "build.jsonl").open():
        r = json.loads(l)
        build[r["key"]] = r
    st = collections.Counter(build[k]["status"] for k in ks if k in build)
    rep = {"n_seeds": len(ks), "n_built": sum(st.values()), "build_status": dict(st),
           "acceptance_rate": round(st.get("ok", 0) / sum(st.values()), 3) if st else None,
           "rebuild_paths": dict(collections.Counter((build[k].get("rebuild") or {}).get("path") for k in ks if k in build))}
    for target in ("O", "R1"):
        f = VACC / f"eval_{target.lower()}.jsonl"
        if not f.exists():
            continue
        ev = {}
        for l in f.open():
            r = json.loads(l)
            ev[r["key"]] = r
        rows = [e for e in ev.values() if e["verdict"] is not None and e["official"] is not None]
        by_dom = collections.defaultdict(list)
        for e in rows:
            by_dom[e["domain"]].append((e["verdict"], e["official"]))
        rep[target] = {
            "n_applied": len(ev), "n_scored": len(rows),
            "infra_or_missing": dict(collections.Counter(e.get("error") or ("no reference" if e["official"] is None else "no verdict")
                                                         for e in ev.values() if e not in rows)),
            "official_pass_rate": round(sum(e["official"] for e in rows) / len(rows), 3) if rows else None,
            "verifier_pass_rate": round(sum(e["verdict"] for e in rows) / len(rows), 3) if rows else None,
            "metrics": metrics([(e["verdict"], e["official"]) for e in rows]) if rows else None,
            "by_domain": {d: {"n": len(p), "acc": round(sum(v == o for v, o in p) / len(p), 3)} for d, p in sorted(by_dom.items())},
            "disagreements": [{k: e.get(k) for k in ("key", "domain", "verdict", "official", "summary", "failed", "errored",
                                                     "only_in_recon_initial", "only_in_target_final")}
                              for e in rows if e["verdict"] != e["official"]]}
    (VACC / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "disagreements"} if isinstance(v, dict) and "metrics" in v else v)
                      for k, v in rep.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "report"])
    ap.add_argument("--target", choices=["O", "R1"], default="O")
    ap.add_argument("--r1-ref", help="JSONL with key and official_pass for R1's replayed command stream")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-load", type=float, default=9.0)
    a = ap.parse_args()
    {"eval": evaluate, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
