"""Stage-3 eval driver: run the items of one or more schedules through `harbor trial start`, one process per trial.

    nohup vm/.venv-harbor/bin/python -I vm/eval/drive.py runs/eval/v2/schedules/heldout_e1.csv -n 24 --max-networks 40 \
        --out runs/eval/v2 --base-url http://127.0.0.1:18001/v1,http://127.0.0.1:18011/v1,http://127.0.0.1:18021/v1 \
        > runs/eval/v2/drive.log 2>&1 &  echo $! > runs/eval/v2/drive.pid
  (one URL per vLLM replica: the req_probe.py proxy on port 180<g>1 in front of the tunnel on 180<g>0)

- Order: schedule order (random interleave of row x task x run, fixed by schedule.py); several schedules run one
  after another, or with --mix proportionally merged (a later batch spread over what remains of an earlier one).
  Re-runs (suspect or infra) go to the front of the queue so they stay close in time to the original.
- Resume: idempotent. On start every item's state is read from its attempt dirs (vm/eval/common.py:item_state);
  finished items are skipped, unfinished attempt dirs are never reused (the next attempt gets a new name).
- Live control files in the out dir: `concurrency` (an integer, re-read every loop), `PAUSE` (start nothing new;
  running trials finish), `STOP` (start nothing new and exit once running trials finish).
- Start gates: 1-min load average <= --max-load, free disk >= --minfree GB, docker networks < --max-networks (the
  Docker address pool may be shared with other workloads on the host), and the row's model listed by vLLM
  /v1/models. A gate that holds only delays launches; it never fails an item.
- --block-barrier: run only the lowest block that still has work, then exit (the operator removes that block's
  images, then restarts the driver for the next block).
- --skip-rows a,b: leave those rows' remaining items unscheduled (the schedule file stays as written, so the other
  rows keep their registered order and item ids). Used when a row is withdrawn mid-batch and to run a registered
  schedule without a dropped arm.
- Replicas (analysis plan amendment 2026-11-28 ~05:30Z): --base-url takes a comma list, one URL per vLLM
  replica (index = position). Each trial is assigned at its start, row-blind, to the replica with the fewest of this
  driver's trials in flight (ties go to the lowest index); all its requests go there. The replica index is written
  into the trial config (`mtu_replica`, ignored by Harbor) and the drive.log start line. The start gate requires
  every replica to answer /v1/models and list the row's model.
- Live replica control (2026-12-01, pp1/c2 on two replicas): an optional `replicas` file in the out dir, re-read
  every loop, a JSON list with one entry per --base-url: {"cap": N, "rows": [...]} ("rows" optional = all rows).
  A replica takes new trials only while it has fewer than N of this driver's trials in flight and only of the listed
  rows; cap 0 drains it (its running trials finish; it is not probed). Without the file every replica takes every row
  with no per-replica cap (the behaviour above). An item whose row has no free replica is passed over for the next
  queued item that has one, so each row keeps its schedule order. Every change of the file is logged.
- Stop: SIGTERM/SIGINT to the driver sends SIGINT to each running trial by PID (Harbor cancels and tears its
  containers down), waits up to 180 s, then SIGTERM. Processes are never matched by name.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import ROOT, harbor_env, item_state, load_rows, read_schedule, trial_config  # noqa: E402

HARBOR = ROOT / "vm/.venv-harbor/bin/harbor"
STOPPING = False


def log(msg: str):
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}", flush=True)


def served_models(base_url: str) -> set[str] | None:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as r:
            return {m["id"] for m in json.load(r)["data"]}
    except Exception:
        return None


def free_gb() -> float:
    st = os.statvfs("/")
    return st.f_bavail * st.f_frsize / 2**30


def main():
    global STOPPING
    ap = argparse.ArgumentParser()
    ap.add_argument("schedules", nargs="+")
    ap.add_argument("-n", "--concurrency", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "runs/eval/v2"))
    ap.add_argument("--base-url", default="http://127.0.0.1:18000/v1", help="comma list: one URL per vLLM replica")
    ap.add_argument("--max-load", type=float, default=0, help="start nothing while the 1-min load average exceeds this (0 = off)")
    ap.add_argument("--minfree", type=float, default=21.0)
    ap.add_argument("--max-networks", type=int, default=26,
                    help="start nothing while the host has this many docker networks (the address pool is shared)")
    ap.add_argument("--limit", type=int, default=0, help="start at most N new attempts (smoke tests)")
    ap.add_argument("--block-barrier", action="store_true")
    ap.add_argument("--mix", action="store_true", help="interleave the remaining items of several schedules proportionally")
    ap.add_argument("--skip-rows", default="", help="comma list of rows whose remaining items are not run")
    ap.add_argument("--status", action="store_true", help="print item states and exit")
    a = ap.parse_args()

    out = Path(a.out)
    rows = load_rows()
    urls = [u for u in a.base_url.split(",") if u]
    if not urls or len(set(urls)) != len(urls):
        raise SystemExit("--base-url: give one or more distinct URLs")
    items = [it for s in a.schedules for it in read_schedule(s)]
    ids = [it["item"] for it in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate item ids across schedules")
    tdir = lambda it: out / it["suite"] / "trials"  # noqa: E731

    if a.status:
        from collections import Counter
        c = Counter(item_state(tdir(it), it["item"], it["suite"])["state"] for it in items)
        print(dict(c))
        return

    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / "driver.lock", "w")
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another driver holds {out}/driver.lock")
    lock.write(str(os.getpid())); lock.flush()

    def on_signal(sig, _frame):
        global STOPPING
        STOPPING = True
        log(f"signal {sig}: stopping, waiting for running trials")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    states = {}
    pending = defaultdict(list)          # schedule file -> its items still to run, in schedule order
    for s in a.schedules:
        for it in read_schedule(s):
            st = item_state(tdir(it), it["item"], it["suite"])
            states[it["item"]] = st["state"]
            if st["state"] == "run":
                pending[s].append(it)
    skip = {r for r in a.skip_rows.split(",") if r}
    if unknown := skip - set(rows["rows"]):
        raise SystemExit(f"unknown rows in --skip-rows: {sorted(unknown)}")
    if skip:
        n_skip = sum(it["row"] in skip for v in pending.values() for it in v)
        for s in pending:
            pending[s] = [it for it in pending[s] if it["row"] not in skip]
        log(f"--skip-rows {sorted(skip)}: {n_skip} remaining items of those rows left unscheduled")
    if a.mix:
        # proportional merge of the remaining items of each schedule: a later batch (e.g. R1+ with its R1 anchor) is
        # spread evenly over the time the earlier batch still needs, instead of running after it
        keyed = [((i + 0.5) / len(v), n, it) for n, v in enumerate(pending.values()) for i, it in enumerate(v)]
        queue = deque(it for *_, it in sorted(keyed, key=lambda x: (x[0], x[1])))
    else:
        queue = deque(it for v in pending.values() for it in v)
    if a.block_barrier and queue:
        blk = min(int(it["block"]) for it in queue)
        queue = deque(it for it in queue if int(it["block"]) == blk)
        log(f"block barrier: running block {blk} only ({len(queue)} items); the driver exits when it is done")
    done = sum(s == "done" for s in states.values()); unres = sum(s == "unresolved" for s in states.values())
    log(f"{len(items)} items: {done} done, {unres} unresolved, {len(queue)} to run; out {out}")

    running: dict[str, tuple[subprocess.Popen, dict, int, float]] = {}   # name -> (process, item, replica, start)
    started = 0
    last_gate = ""
    env = harbor_env()

    rep_cfg = [{"cap": None, "rows": None} for _ in urls]
    rep_raw = None

    def read_replicas():
        nonlocal rep_cfg, rep_raw
        try:
            raw = (out / "replicas").read_text()
        except OSError:
            raw = ""
        if raw == rep_raw:
            return
        rep_raw = raw
        if not raw.strip():
            rep_cfg = [{"cap": None, "rows": None} for _ in urls]
            log("replicas file: none, every replica takes every row")
            return
        try:
            cfg = json.loads(raw)
            assert isinstance(cfg, list) and len(cfg) == len(urls)
            new = []
            for e in cfg:
                cap = int(e["cap"]); assert cap >= 0
                r = e.get("rows")
                assert r is None or (isinstance(r, list) and set(r) <= set(rows["rows"]))
                new.append({"cap": cap, "rows": None if r is None else set(r)})
        except Exception as exc:
            log(f"replicas file invalid ({exc!r}); keeping the previous setting")
            return
        rep_cfg = new
        log("replicas file: " + "; ".join(
            f"replica {i} cap {c['cap']} rows {'all' if c['rows'] is None else sorted(c['rows'])}" for i, c in enumerate(new)))

    def gate(it) -> str:
        if (out / "PAUSE").exists():
            return "PAUSE file"
        if a.max_load and os.getloadavg()[0] > a.max_load:
            return f"load {os.getloadavg()[0]:.1f} > {a.max_load}"
        if free_gb() < a.minfree:
            return f"disk {free_gb():.1f} GB < {a.minfree}"
        try:
            nnet = len(subprocess.run(["docker", "network", "ls", "-q"], capture_output=True, text=True, timeout=30).stdout.split())
        except (OSError, subprocess.TimeoutExpired):
            nnet = 0
        if nnet >= a.max_networks:
            return f"docker networks {nnet} >= {a.max_networks}"
        for i, u in enumerate(urls):
            if rep_cfg[i]["cap"] == 0:
                continue                 # drained: not probed, takes nothing
            models = served_models(u)
            if models is None:
                return f"vLLM replica {i} unreachable"
            if it["model"] not in models and (rep_cfg[i]["rows"] is None or it["row"] in rep_cfg[i]["rows"]):
                return f"model {it['model']} not served by replica {i} (served: {sorted(models)})"
        return ""

    def replica_load() -> list[int]:
        load = [0] * len(urls)
        for _, _, r, _ in running.values():
            load[r] += 1
        return load

    def free_replicas(it, load) -> list[int]:
        return [i for i, c in enumerate(rep_cfg)
                if (c["cap"] is None or load[i] < c["cap"]) and (c["rows"] is None or it["row"] in c["rows"])]

    def pick_replica(it) -> tuple[int, list[int]]:
        load = replica_load()
        return min(free_replicas(it, load), key=lambda i: (load[i], i)), load

    def launch(it):
        nonlocal started
        st = item_state(tdir(it), it["item"], it["suite"])
        if st["state"] != "run":
            return
        name = f"{it['item']}.a{st['next_attempt']}"
        td = tdir(it); (out / it["suite"] / "configs").mkdir(parents=True, exist_ok=True)
        (out / it["suite"] / "logs").mkdir(parents=True, exist_ok=True); td.mkdir(parents=True, exist_ok=True)
        rep, load = pick_replica(it)
        cfg = trial_config(rows, it["row"], it["task_path"], name, td, urls[rep], it["suite"], it["batch"])
        cfg["mtu_replica"] = rep
        cfg_path = out / it["suite"] / "configs" / f"{name}.json"
        cfg_path.write_text(json.dumps(cfg, indent=1))
        logf = open(out / it["suite"] / "logs" / f"{name}.log", "w")
        p = subprocess.Popen([str(HARBOR), "trial", "start", "-c", str(cfg_path)], cwd=ROOT, env=env,
                             stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        logf.close()
        running[name] = (p, it, rep, time.time())
        started += 1
        load[rep] += 1
        log(f"start {name} pid {p.pid} replica {rep} (running {len(running)}, per replica {load}, queued {len(queue)})")

    def conc() -> int:
        try:
            return max(0, int((out / "concurrency").read_text().strip()))
        except (OSError, ValueError):
            return a.concurrency

    stop_sent = None
    while queue or running:
        # reap
        for name, (p, it, rep, t0) in list(running.items()):
            if p.poll() is None:
                continue
            del running[name]
            if not (tdir(it) / name).exists():
                # Harbor exited before creating the trial dir (bad config, import error): nothing is recorded, so a
                # re-run would loop forever under the same attempt name. Leave the item for the operator.
                log(f"end {name} rc {p.returncode}: no trial dir, harbor failed at start "
                    f"(see {it['suite']}/logs/{name}.log); not re-run")
                continue
            st = item_state(tdir(it), it["item"], it["suite"])
            states[it["item"]] = st["state"]
            mins = (time.time() - t0) / 60
            if st["state"] == "run":
                log(f"end {name} rc {p.returncode} replica {rep} {mins:.0f} min -> re-run (suspect {st['n_suspect']}, infra {st['n_infra']})")
                if not STOPPING:
                    queue.appendleft(it)
            else:
                f = st["facts"] or {}
                log(f"end {name} rc {p.returncode} replica {rep} {mins:.0f} min -> {st['cls']} reward {f.get('reward')} {f.get('exc', '')}")
        stopping = STOPPING or (out / "STOP").exists()
        if stopping:
            if running and stop_sent is None:
                stop_sent = time.time()
                for p, *_ in running.values():
                    if STOPPING:
                        os.kill(p.pid, signal.SIGINT)
            if STOPPING and stop_sent and time.time() - stop_sent > 180:
                for p, *_ in running.values():
                    if p.poll() is None:
                        os.kill(p.pid, signal.SIGTERM)
            if not running:
                break
        else:
            read_replicas()
            while queue and len(running) < conc() and not (a.limit and started >= a.limit):
                load = replica_load()
                it = next((x for x in queue if free_replicas(x, load)), None)
                if it is None:
                    break                # every replica that could take a queued row is full or drained
                why = gate(it)
                if why:
                    if why != last_gate:
                        log(f"hold: {why}")
                    last_gate = why
                    break
                last_gate = ""
                queue.remove(it)
                launch(it)
            if a.limit and started >= a.limit and not running:
                break
        time.sleep(5)
    done = sum(s == "done" for s in states.values()); unres = sum(s == "unresolved" for s in states.values())
    log(f"exit: {done} done, {unres} unresolved, {len(queue)} queued, {len(running)} running")


if __name__ == "__main__":
    main()
