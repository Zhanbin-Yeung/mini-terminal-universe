"""Test-validity check A (docs/final_report.md §4.1): flaky reruns of the 456 verified suites. Record-only,
no API calls.

    python3 -m analysis.suite_flaky [--workers 6] [--keys K ...]

Population: analysis.suite_checks.population() (m3 == "verified" in rerun_cc/final_results.jsonl).
Per seed:
  - the completed image is rebuilt the way the stub probe does (suite_checks.stage + pipeline.cc.workspace.rebuild,
    tag mtu-rcc-diag:<key>, LABEL mtu=1 + mtu.rebuilt=1) and removed by exact tag afterwards (rmi_rebuilt);
  - the suite runs 3 times on the untouched environment, each run in a fresh container (1 CPU / 2 GB, as
    check_suite), with the contract's command (run_suite below: ENSURE_PYTEST, cwd /app, -p no:cacheprovider,
    --junitxml read in full);
  - per run: every test's outcome (passed / failed / error; a skipped testcase counts as error and a collection error
    as the pseudo-test "<collection>", as check_suite does; a test absent from a run's junit is "missing").
Definitions (fixed by the design):
  flaky      = at least one test whose outcome differs among the 3 runs ("missing" counts as an outcome);
  red_holds  = at least one failed test in every run (failed only; red_holds_incl_error also counts error);
  agreement with the contract's original run (verifier.json check.passed / check.failed / check.errored), reported
  separately: agree_all = all 3 runs give exactly the original passed / failed / errored sets.
Output: rerun_cc/m3_flaky.jsonl (one line per seed, resumable) and rerun_cc/m3_flaky.json (summary).
Start gate: no new seed while free disk < 28 GB or load1 > 30; the run stops below 20 GB.
Sealing: reads only rerun_cc/ (final_results.jsonl, seeds/<key>/).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analysis.suite_checks import RCC, SEEDS, population, stage
from pipeline.cc.workspace import rebuild, rmi_rebuilt
from pipeline.sandbox import Sandbox
from pipeline.suite_check import ENSURE_PYTEST

OUT = RCC / "m3_flaky.jsonl"
SUMMARY = RCC / "m3_flaky.json"
N_RUNS = 3
MIN_FREE_GB, STOP_FREE_GB, MAX_LOAD = 28, 20, 30
# check_suite's command, verbatim (pipeline/suite_check.py)
PYTEST_CMD = ("cd /app && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /tmp/mtu_tests/test_outputs.py -rA "
              "-p no:cacheprovider --junitxml=/tmp/mtu_junit.xml -q")
_FORBIDDEN = re.compile(r"/data/tasks/|/data/seed_rows/|/data/corpus/|/tests/test_outputs\.py$")


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if _FORBIDDEN.search(os.path.abspath(p)):
            raise RuntimeError(f"sealing violation: opened {p}")


def free_gb() -> float:
    st = os.statvfs("/")
    return st.f_bavail * st.f_frsize / 2 ** 30


class DiskStop(Exception):
    pass


def wait_for_room(log=print) -> None:
    """Start gate for a new seed: free disk >= 28 GB and load1 <= 30; raise DiskStop below 20 GB."""
    while True:
        f, l1 = free_gb(), os.getloadavg()[0]
        if f < STOP_FREE_GB:
            raise DiskStop(f"free disk {f:.1f} GB < {STOP_FREE_GB} GB")
        if f >= MIN_FREE_GB and l1 <= MAX_LOAD:
            return
        log(f"waiting: free {f:.1f} GB, load1 {l1:.1f}")
        time.sleep(60)


def image_tag(prefix: str, key: str) -> str:
    return f"{prefix}:{key.lower()[:120]}"


def parse_junit(xml: str) -> dict | None:
    """{test name: passed|failed|error} from a junit report, as check_suite reads it; None if there is none."""
    try:
        root = ET.fromstring(xml[xml.find("<"):])
    except ET.ParseError:
        return None
    out = {}
    for tc in root.iter("testcase"):
        name = tc.get("name")
        if tc.find("error") is not None or tc.find("skipped") is not None:
            out[name] = "error"
        elif tc.find("failure") is not None:
            out[name] = "failed"
        else:
            out[name] = "passed"
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is not None and int(suite.get("errors", 0)) > sum(v == "error" for v in out.values()):
        out["<collection>"] = "error"
    return out


def run_suite(sb: Sandbox, src: str) -> dict:
    """Run a suite in `sb` exactly as check_suite does (after ENSURE_PYTEST); the suite lives only in /tmp."""
    ens = sb.exec(ENSURE_PYTEST, timeout=600)
    sb.exec("rm -rf /tmp/mtu_tests /tmp/mtu_junit.xml", timeout=60)
    sb.write_file("/tmp/mtu_tests/test_outputs.py", src)
    run = sb.exec(PYTEST_CMD, timeout=900)
    xml = sb.exec("cat /tmp/mtu_junit.xml", timeout=60, max_chars=10 ** 9).output
    outcomes = parse_junit(xml)
    last = run.output.strip().splitlines()[-1] if run.output.strip() else ""
    return {"outcomes": outcomes, "junit_ok": outcomes is not None, "pytest_exit": run.exit_code,
            "timed_out": run.timed_out, "summary": last[-300:], "pytest_version": (re.findall(r"^\d+\.\d+\.\d+\S*$", ens.output, re.M) or [None])[-1],
            "ensure_exit": ens.exit_code, "tail": run.output[-1500:]}


def original(key: str) -> dict:
    c = json.loads((SEEDS / key / "verifier.json").read_text())["check"]
    return {"passed": sorted(c.get("passed", [])), "failed": sorted(c.get("failed", [])),
            "errored": sorted(c.get("errored", []))}


def sets(outcomes: dict) -> dict:
    return {k: sorted(n for n, o in outcomes.items() if o == v)
            for k, v in (("passed", "passed"), ("failed", "failed"), ("errored", "error"))}


def flaky_one(key: str) -> dict:
    tag = image_tag("mtu-rcc-diag", key)
    t0 = time.time()
    src = (SEEDS / key / "test_outputs.py").read_text()
    with tempfile.TemporaryDirectory(prefix="mtu-rcc-diag-") as t:
        base = stage(key, Path(t))
        try:
            rb = rebuild(base / "recon" / key, tag=tag)
            t_rb = time.time() - t0
            runs = []
            for _ in range(N_RUNS):
                with Sandbox(tag, "flaky", network=True, cpus=1, memory="2g") as sb:
                    runs.append(run_suite(sb, src))
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            return {"key": key, "error": f"{type(e).__name__}: {str(e)[:300]}", "seconds": round(time.time() - t0, 1)}
        finally:
            rmi_rebuilt(tag)
    names = sorted(set().union(*[set(r["outcomes"] or {}) for r in runs]))
    per_test = {n: [(r["outcomes"] or {}).get(n, "missing") for r in runs] for n in names}
    flaky_tests = sorted(n for n, o in per_test.items() if len(set(o)) > 1)
    orig = original(key)
    agree = [r["junit_ok"] and sets(r["outcomes"]) == orig for r in runs]
    return {"key": key, "n_install": rb["setup_lines"], "failed_lines": rb["failed_lines"],
            "exact_image": rb["setup_lines"] == 0, "n_tests": len(names),
            "all_junit": all(r["junit_ok"] for r in runs),
            "flaky": bool(flaky_tests), "flaky_tests": flaky_tests,
            "red_holds": all(any(o == "failed" for o in (r["outcomes"] or {}).values()) for r in runs),
            "red_holds_incl_error": all(any(o in ("failed", "error") for o in (r["outcomes"] or {}).values())
                                        for r in runs),
            "agree_runs": sum(agree), "agree_all": all(agree),
            "runs": [{k: v for k, v in r.items() if k != "tail"} | ({"tail": r["tail"]} if not r["junit_ok"] else {})
                     for r in runs],
            "rebuild_s": round(t_rb, 1), "seconds": round(time.time() - t0, 1)}


def summarize() -> dict:
    rows = {}
    for l in OUT.open():
        r = json.loads(l)
        rows[r["key"]] = r  # last line per key wins
    res = list(rows.values())
    ok = [r for r in res if "error" not in r]

    def block(rs):
        n = len(rs)
        return {"n": n, "flaky": sum(r["flaky"] for r in rs), "red_holds": sum(r["red_holds"] for r in rs),
                "red_holds_incl_error": sum(r["red_holds_incl_error"] for r in rs),
                "agree_all": sum(r["agree_all"] for r in rs),
                "flaky_rate": round(sum(r["flaky"] for r in rs) / n, 4) if n else None,
                "red_holds_rate": round(sum(r["red_holds"] for r in rs) / n, 4) if n else None,
                "agree_all_rate": round(sum(r["agree_all"] for r in rs) / n, 4) if n else None}

    summ = {"n": len(res), "errors": len(res) - len(ok), "error_keys": sorted(r["key"] for r in res if "error" in r),
            "runs_per_seed": N_RUNS, "missing_junit_seeds": sum(not r["all_junit"] for r in ok),
            "all": block(ok), "exact_image": block([r for r in ok if r["exact_image"]]),
            "install_replay": block([r for r in ok if not r["exact_image"]]),
            "flaky_keys": sorted(r["key"] for r in ok if r["flaky"]),
            "red_fails_keys": sorted(r["key"] for r in ok if not r["red_holds"]),
            "mean_seconds_per_seed": round(sum(r["seconds"] for r in ok) / len(ok), 1) if ok else None}
    SUMMARY.write_text(json.dumps(summ, indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    import sys
    sys.addaudithook(_audit)
    pop = [k for k, _ in population() if not a.keys or k in a.keys]
    done = {json.loads(l)["key"] for l in OUT.open() if "error" not in json.loads(l)} if OUT.exists() else set()
    todo = [k for k in pop if k not in done]
    print(f"population {len(pop)}, done {len(pop) - len(todo)}, to run {len(todo)}", flush=True)
    lock, stop = threading.Lock(), threading.Event()

    def one(key):
        if stop.is_set():
            return
        try:
            wait_for_room(lambda m: print(f"[{key}] {m}", flush=True))
        except DiskStop as e:
            stop.set()
            print(f"STOP: {e}", flush=True)
            return
        r = flaky_one(key)
        with lock, OUT.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps({k: r.get(k) for k in ("key", "flaky", "red_holds", "agree_all", "seconds", "error")}),
              flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    if OUT.exists():
        print("summary:", json.dumps(summarize()), flush=True)


if __name__ == "__main__":
    main()
