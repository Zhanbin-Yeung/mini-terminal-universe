"""Verifier-accuracy study (C6), BUILD side (sealed). Evaluation side: analysis/verifier_accuracy.py. The verifier is
the pipeline's own verifier stage (pipeline.cc.stages.verifier: Claude Code 2.1.126, deepseek-flash, effort max, TU's
verifier box, check_suite contract, one re-emit turn). The query is the seed's R1 instruction (intent.json
"instruction_r1", TU's core_objective) instead of a Single-WS query.

Sample: runs/analysis/replay_transfer/r1_vacc_200.txt (200 keys, the study's u2 rule, written by
analysis/replay_transfer/r1_tranche.py).
Image: the seed's completed image, rebuilt by pipeline.cc.rebuild_image as mtu-rcc-vacc:<key>. The rebuild is exact
when the completion agent installed nothing, otherwise an install replay (pipeline.cc.workspace.rebuild; recorded per
seed). The image is removed after the seed's build.
Outputs: runs/pipeline/rerun_cc/vacc/<key>/{verifier.json, test_outputs.py, verifier_transcript.jsonl, rebuild.json};
one line per seed in runs/pipeline/rerun_cc/vacc/build.jsonl. Proxy tag rcc|<key>|vacc.

Sealing: reads only the seed list and runs/pipeline/rerun_cc/seeds/<key>/ (intent.json, app.tar, transcript.jsonl).
An audit hook aborts the process if it opens anything under the original task pool, a re-solve job or artifacts
directory, an official test file or the source trajectories.

Live control (runs/pipeline/rerun_cc/vacc/control.json, re-read before each new seed): {"workers": N} caps concurrency
at min(N, --workers); 0 pauses (in-flight seeds finish, no new seed starts). New seeds also wait while load1 >= --max-load
or free disk < 28 GB. Stops starting seeds once the projected cost (vacc spend / seeds done × 200) exceeds --max-usd.

    python3 -m pipeline.cc.vacc_build [--workers 8] [--max-load 9] [--max-usd 25]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.cc import stages
from pipeline.cc.executor import PROXY_LOG, BudgetStop, Paused
from pipeline.cc.rebuild_image import rebuild, remove
from pipeline.cc.rerun import SEEDS_DIR, balance_positive, free_gb, safe

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "runs/analysis/replay_transfer/r1_vacc_200.txt"
SAMPLE_SHA = "6d80d166ba21db1931175ef5abbe9d6c0ad09493a57a234532d5e6350e4826f1"
VACC = ROOT / "runs/pipeline/rerun_cc/vacc"
OUT = VACC / "build.jsonl"
CONTROL = VACC / "control.json"
MIN_FREE_GB = 28
_FORBIDDEN = re.compile(r"(/data/tasks/|/data/seed_rows/|/data/corpus/|/jobs/|/resolve/|/artifacts/|"
                        r"/tests/test_outputs\.py$|trajectories[^/]*\.parquet$)")


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if _FORBIDDEN.search(os.path.abspath(p)):
            raise RuntimeError(f"sealing violation: vacc_build opened {p}")


def log(msg):
    print(f"[{time.strftime('%H:%M:%SZ', time.gmtime())} vacc] {msg}", flush=True)


def vacc_spend() -> float:
    s = 0.0
    if PROXY_LOG.exists():
        for line in PROXY_LOG.open():
            if '|vacc"' in line:
                try:
                    s += json.loads(line).get("est_usd", 0)
                except json.JSONDecodeError:
                    pass
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-load", type=float, default=9.0)
    ap.add_argument("--max-usd", type=float, default=25.0)
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    import hashlib
    if hashlib.sha256(SAMPLE.read_bytes()).hexdigest() != SAMPLE_SHA:
        sys.exit("FATAL: sample file hash mismatch")
    keys = [l.strip() for l in SAMPLE.read_text().splitlines() if l.strip()]
    if a.keys:
        keys = [k for k in keys if k in a.keys]
    VACC.mkdir(parents=True, exist_ok=True)
    done, n_err = set(), {}
    if OUT.exists():
        for line in OUT.open():
            r = json.loads(line)
            if r["status"] == "error":
                n_err[r["key"]] = n_err.get(r["key"], 0) + 1
            else:
                done.add(r["key"])
    done |= {k for k, n in n_err.items() if n >= 2}  # an infra error is retried once
    sys.addaudithook(_audit)  # from here on, every open() is checked

    lock, stop = threading.Lock(), threading.Event()
    state = {"running": 0, "finished": 0}

    def limit() -> int:
        try:
            return max(0, min(a.workers, int(json.loads(CONTROL.read_text()).get("workers", a.workers))))
        except FileNotFoundError:
            return a.workers
        except (OSError, ValueError, TypeError, AttributeError):
            return 0  # unreadable control file: hold

    def acquire() -> bool:
        while not stop.is_set():
            with lock:
                if state["running"] < limit() and os.getloadavg()[0] < a.max_load and free_gb() >= MIN_FREE_GB:
                    state["running"] += 1
                    return True
            time.sleep(20)
        return False

    def one(key):
        if not acquire():
            return
        t0 = time.time()
        tag = "mtu-rcc-vacc:" + safe(key)
        out = VACC / key
        out.mkdir(exist_ok=True)
        rec = {"key": key}
        try:
            ir = json.loads((SEEDS_DIR / key / "intent.json").read_text())
            q = ir.get("instruction_r1")
            if not q:
                rec.update(status="no_instruction_r1")
            else:
                rb = rebuild(key, tag=tag, allow_replay=True)
                (out / "rebuild.json").write_text(json.dumps(rb, indent=1))
                rec["rebuild"] = {k: rb.get(k) for k in ("path", "n_install", "failed_lines", "app_diff", "cc_absent")}
                while True:
                    try:
                        v = stages.verifier(tag, q, key, out, stage="vacc")
                        break
                    except Paused as e:
                        log(f"PAUSED {key}: {e}; waiting for a positive balance")
                        while not balance_positive():
                            time.sleep(300)
                rec.update(status=v["status"], stop_reason=v["stop_reason"], turns=v["turns"], reemit=v["reemit"],
                           check_reasons=(v.get("check") or {}).get("reasons"),
                           n_tests=(v.get("check") or {}).get("n_tests"))
        except BudgetStop as e:
            stop.set()
            rec.update(status="error", error=f"BudgetStop: {e}")
            log(f"STOP proxy budget: {e}")
        except Exception as e:  # noqa: BLE001 - recorded; an infra error is retried once on the next run
            rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}", trace=traceback.format_exc()[-1500:])
        finally:
            remove(tag)
            with lock:
                state["running"] -= 1
        rec["seconds"] = round(time.time() - t0, 1)
        with lock:
            with OUT.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state["finished"] += 1
            sp = vacc_spend()
            n = len(done) + state["finished"]
            proj = sp / n * len(keys) if n else 0.0
            if n >= 20 and proj > a.max_usd and not stop.is_set():
                stop.set()
                log(f"STOP projection ${proj:.2f} > ${a.max_usd} after {n} seeds (spend ${sp:.2f})")
        log(f"done {key}: {rec['status']} rebuild={(rec.get('rebuild') or {}).get('path')} {rec['seconds']}s "
            f"vacc spend ${sp:.2f} ({n}/{len(keys)}, projection ${proj:.2f})")

    todo = [k for k in keys if k not in done]
    log(f"start: {len(keys)} seeds, {len(todo)} to build, workers<={a.workers}, load1<{a.max_load}, "
        f"spend so far ${vacc_spend():.2f}")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, todo))
    log(f"finished; vacc spend ${vacc_spend():.2f}" + (" (stopped early)" if stop.is_set() else ""))


if __name__ == "__main__":
    main()
