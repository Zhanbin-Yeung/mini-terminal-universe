"""Pass rate by agent-time budget for the post-hoc 4 h check (analysis plan amendment 2026-11-29 ~02:35Z).

    python -I vm/eval/budget.py runs/eval/v2/score/p1h/trials.csv --primary runs/eval/v2/score/e1e2/trials.csv \
        --out runs/eval/v2/score/p1h/budget

Descriptive, written before any check result. Inputs are score.py trials.csv files: the check's own trials (one
schedule, rows.json round p1h) and the primary 900 s trials of e1+e2 (for the gap on the same tasks).

- At budget B (900, 1,800, 3,600, 7,200, 14,400 s of agent execution time) a trial passes only if the agent ended on
  its own (score.py `finished`: no exception of any kind, not suspect_twice) within B seconds and its reward is 1.
  Every other trial is 0 at B. "Still running at B" is the share of trials whose agent time exceeds B, plus those
  cut by the agent clock (Harbor records their agent time as about the limit itself).
- A trial stopped by Terminus-2's 500-turn cap did not end on its own (decision 2026-11-29): like a trial cut by the
  clock it counts 0 at every budget, and 0 in the timeout = 0 version, while the primary verifier-reward version keeps
  its verifier reward. score.py marks it (`turn_capped`: n_episodes reached the config's max_turns with no exception)
  and leaves it out of `finished`. The number of such trials is reported per row.
- Per row it also gives the final pass rate under the primary rule (verifier reward) and with AgentTimeout = 0.
- For each headline pair of rows.json, the paired gap at each B with a bootstrap CI over the check's tasks, and
  beside it the primary 900 s gap on the same tasks from e1/e2 (verifier reward, and AgentTimeout = 0).
  Bootstrap: score.py boot_pair, 10,000 resamples, 95% percentile interval.
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import load_rows  # noqa: E402
from vm.eval.score import boot_pair  # noqa: E402

BUDGETS = [900, 1800, 3600, 7200, 14400]
TURN_CAP = 500


def load(path: str) -> dict:
    """row -> task -> trial dict (k=1: one item per row and task)."""
    out = defaultdict(dict)
    with open(path, newline="") as f:
        for t in csv.DictReader(f):
            if t["reward"] == "":
                raise SystemExit(f"{path}: {t['item']} is not scored (state {t['state']})")
            if t["task"] in out[t["row"]]:
                raise SystemExit(f"{path}: two trials for {t['row']} {t['task']}")
            out[t["row"]][t["task"]] = t
    return out


def capped(t: dict) -> bool:
    return t.get("turn_capped") == "True"


def ended_by(t: dict, b: float) -> bool:
    return t["finished"] == "True" and not capped(t) and t["agent_secs"] != "" and float(t["agent_secs"]) <= b


def pass_at(t: dict, b: float) -> float:
    return float(ended_by(t, b) and float(t["reward"]) == 1)


def running_at(t: dict, b: float) -> bool:
    """Not ended by B: agent time beyond B, or cut by the agent clock (Harbor records ~the limit, e.g. 900.0)."""
    return t["exc"] == "AgentTimeoutError" or (t["agent_secs"] != "" and float(t["agent_secs"]) > b)


def verifier(t: dict) -> float:
    return float(float(t["reward"]) == 1)


def timeout_zero(t: dict) -> float:
    """Both forced stops (agent clock, turn cap) count 0."""
    return 0.0 if t["exc"] == "AgentTimeoutError" or capped(t) else verifier(t)


def fmt(r: dict) -> str:
    return f"{100 * r['diff']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", help="score.py trials.csv of the check")
    ap.add_argument("--primary", required=True, help="score.py trials.csv of e1+e2 (900 s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    C, P = load(a.check), load(a.primary)
    rows = load_rows()
    tasks = sorted(set.intersection(*(set(v) for v in C.values())))
    missing = [t for t in tasks for r in C if t not in P.get(r, {})]
    if missing:
        raise SystemExit(f"{len(missing)} (row, task) pairs of the check have no primary trial, e.g. {missing[:3]}")
    no_time = sum(t["agent_secs"] == "" for v in C.values() for t in v.values())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    per_row = []
    for row in sorted(C):
        ts = [C[row][t] for t in tasks]
        n = len(ts)
        d = dict(row=row, tasks=n, turn_capped=sum(map(capped, ts)),
                 final_verifier=round(sum(map(verifier, ts)) / n, 4), final_timeout0=round(sum(map(timeout_zero, ts)) / n, 4))
        for b in BUDGETS:
            d[f"pass_{b}"] = round(sum(pass_at(t, b) for t in ts) / n, 4)
            d[f"running_{b}"] = round(sum(running_at(t, b) for t in ts) / n, 4)
        per_row.append(d)
    with open(out / "by_budget.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(per_row[0]))
        w.writeheader()
        w.writerows(per_row)

    rng = random.Random(a.seed)
    pairs = []
    for p in rows["pairs"]:
        if p["role"] != "headline":
            continue
        ra, rb = p["a"][0], p["b"][0]
        if ra not in C or rb not in C:
            continue
        e = dict(pair=p["name"], a=ra, b=rb, tasks=len(tasks))
        for b in BUDGETS:
            e[f"gap_{b}"] = boot_pair({t: pass_at(C[ra][t], b) for t in tasks}, {t: pass_at(C[rb][t], b) for t in tasks},
                                      tasks, a.boot, rng)
        for k, f in (("primary900_verifier", verifier), ("primary900_timeout0", timeout_zero)):
            e[k] = boot_pair({t: f(P[ra][t]) for t in tasks}, {t: f(P[rb][t]) for t in tasks}, tasks, a.boot, rng)
        pairs.append(e)
    (out / "by_budget_pairs.json").write_text(json.dumps(pairs, indent=1))

    L = ["# Post-hoc 4 h check: pass by agent-time budget (descriptive)", "",
         f"{len(tasks)} tasks, k=1. At budget B a trial passes only if the agent ended on its own within B s and its "
         "reward is 1. 'running' is the share whose agent time exceeds B or that the clock cut. Final columns: the check's own end "
         f"(14,400 s or the {TURN_CAP}-turn cap), scored by verifier reward and with both forced stops "
         "(clock, turn cap) = 0; turn-capped trials count 0 at every budget.",
         f"Trials without agent time: {no_time}.", "",
         "| row | " + " | ".join(f"pass@{b} (running)" for b in BUDGETS) + f" | final verifier | final timeout=0 | {TURN_CAP}-turn cap |",
         "|---|" + "---|" * (len(BUDGETS) + 3)]
    for d in per_row:
        L.append(f"| {d['row']} | " + " | ".join(f"{d[f'pass_{b}']:.3f} ({d[f'running_{b}']:.2f})" for b in BUDGETS)
                 + f" | {d['final_verifier']:.3f} | {d['final_timeout0']:.3f} | {d['turn_capped']} |")
    L += ["", f"Paired gaps in points over the same {len(tasks)} tasks, 95% bootstrap CI ({a.boot} resamples). "
          "Primary 900 s: the e1/e2 trials of these tasks.", "",
          "| pair | " + " | ".join(f"@{b}" for b in BUDGETS) + " | primary 900 s verifier | primary 900 s timeout=0 |",
          "|---|" + "---|" * (len(BUDGETS) + 2)]
    for e in pairs:
        L.append(f"| {e['pair']} | " + " | ".join(fmt(e[f'gap_{b}']) for b in BUDGETS)
                 + f" | {fmt(e['primary900_verifier'])} | {fmt(e['primary900_timeout0'])} |")
    (out / "by_budget.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
