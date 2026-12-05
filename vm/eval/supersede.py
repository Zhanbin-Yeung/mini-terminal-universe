"""Supersede eval attempts by SERVER STATE only (decision 2026-11-26): every attempt whose
run overlapped any moment with more than --max-inflight trials in flight is archived (moved to <suite>/superseded/)
and its (row, task, run) is re-run by the driver under a new attempt name. Never selects by outcome.

    python3 -I vm/eval/supersede.py --out runs/eval/v2 --suite heldout --batch e1 --max-inflight 24          # dry run
    python3 -I vm/eval/supersede.py ... --apply --reason "n=32 period"
    python3 -I vm/eval/supersede.py --out runs/eval/v2 --suite heldout --batch e1 \
        --window 2026-11-26T13:08:00Z/2026-11-26T13:40:00Z [--apply --reason "VM load spike"]

--started-before selects every attempt of the batch whose trial started (result.json started_at) before the given
moment: the serving switch of 2026-11-28 (analysis plan amendment ~05:30Z; one GPU -> three replicas).

    python3 -I vm/eval/supersede.py --out runs/eval/v2 --suite heldout --batch e1 --started-before 2026-11-28T06:00:00Z \
        [--apply --reason "one GPU -> three replicas"]

--window selects instead every attempt whose AGENT run (result.json agent_execution) overlapped the given window
(server-state window fixed by a rule written before the window's outcomes were looked at; README.md).

In-flight count over time is computed from every attempt's [started_at, finished_at] in trials/ (result.json).
Refuses to run while a driver holds <out>/driver.lock or any attempt of the batch is unfinished.
Writes <out>/<suite>/superseded.jsonl (one line per archived attempt: name, row, interval, exception, reason).
"""
import argparse
import fcntl
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import read_result, superseded_dir  # noqa: E402


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--batch", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--max-inflight", type=int)
    g.add_argument("--window", help="ISO-start/ISO-end")
    g.add_argument("--started-before", help="ISO time: every attempt that started before it")
    ap.add_argument("--rows", default="", help="comma list: only attempts of these rows (default: all rows)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    out = Path(a.out)
    only = {r for r in a.rows.split(",") if r}
    in_rows = lambda d: not only or d.name.split(".")[1] in only  # noqa: E731
    with open(out / "driver.lock", "a") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("a driver is running on this out dir; stop it first")
        tdir = out / a.suite / "trials"
        atts = []
        for d in sorted(tdir.iterdir()):
            if not d.is_dir():
                continue
            r = read_result(d)
            if r is None:
                raise SystemExit(f"unfinished attempt {d.name}; wait for it or resolve it first")
            atts.append((d, ts(r["started_at"]), ts(r["finished_at"]), r))
        if a.started_before:
            t1 = ts(a.started_before)
            hit = [(d, s, f, r) for d, s, f, r in atts if d.name.startswith(a.batch + ".") and in_rows(d) and s < t1]
            print(f"attempts started before {iso(t1)}: {len(hit)}; by row {dict(Counter(d.name.split('.')[1] for d, *_ in hit))}")
            return archive(a, out, tdir, hit, [[min((s for _, s, _, _ in hit), default=t1), t1]])
        if a.window:
            w0, w1 = (ts(x) for x in a.window.split("/"))
            periods = [[w0, w1]]
            def agent_overlaps(r):
                ae = r.get("agent_execution") or {}
                if not ae.get("started_at") or not ae.get("finished_at"):
                    return False
                return ts(ae["started_at"]) <= w1 and ts(ae["finished_at"]) >= w0
            hit = [(d, s, f, r) for d, s, f, r in atts if d.name.startswith(a.batch + ".") and in_rows(d) and agent_overlaps(r)]
            print(f"window {iso(w0)} -> {iso(w1)}; attempts whose agent run overlapped: {len(hit)}; "
                  f"by row {dict(Counter(d.name.split('.')[1] for d, *_ in hit))}")
            return archive(a, out, tdir, hit, periods)
        # in-flight count at every start event (the count can only peak at a start)
        events = sorted([(s, 1) for _, s, _, _ in atts] + [(f, -1) for _, _, f, _ in atts], key=lambda x: (x[0], x[1]))
        n = 0; over = []
        for t, dlt in events:
            n += dlt
            if n > a.max_inflight:
                over.append(t)
        if not over:
            print("no moment above the limit; nothing to supersede"); return
        # contiguous periods above the limit (merge gaps shorter than 60 s)
        periods = []
        for t in over:
            if periods and t - periods[-1][1] <= 60:
                periods[-1][1] = t
            else:
                periods.append([t, t])
        # an attempt is affected if it was running at any moment above the limit; extend each period to the end of
        # the last over-limit moment: the count stays above the limit until the next finish event
        def overlaps(s, f):
            return any(s <= p1 and f >= p0 for p0, p1 in periods)
        hit = [(d, s, f, r) for d, s, f, r in atts if d.name.startswith(a.batch + ".") and in_rows(d) and overlaps(s, f)]
        for p0, p1 in periods:
            print(f"over {a.max_inflight} in flight: {iso(p0)} -> {iso(p1)}")
        print(f"attempts to supersede: {len(hit)}; by row {dict(Counter(d.name.split('.')[1] for d, *_ in hit))}")
        return archive(a, out, tdir, hit, periods)


def archive(a, out, tdir, hit, periods):
    if not a.apply:
        print("dry run; pass --apply to archive"); return
    sd = superseded_dir(tdir); sd.mkdir(parents=True, exist_ok=True)
    with open(out / a.suite / "superseded.jsonl", "a") as f:
        for d, s, fin, r in hit:
            shutil.move(str(d), str(sd / d.name))
            f.write(json.dumps(dict(attempt=d.name, row=d.name.split(".")[1], started_at=iso(s), finished_at=iso(fin),
                                    exc=(r.get("exception_info") or {}).get("exception_type"), reason=a.reason,
                                    periods=[[iso(p0), iso(p1)] for p0, p1 in periods],
                                    archived_at=iso(datetime.now(timezone.utc).timestamp()))) + "\n")
    print(f"archived {len(hit)} attempts to {sd}")


if __name__ == "__main__":
    main()
