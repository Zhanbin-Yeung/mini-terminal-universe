"""Primary score (verifier reward) beside the AgentTimeout = 0 version (analysis plan amendment 2026-11-29
~02:35Z: every table shows both).

    python -I vm/eval/timeout_zero.py runs/eval/v2/score/e1e2/trials.csv --out runs/eval/v2/score/e1e2/timeout_zero.md

Both forced stops count 0 in the second version: the agent clock (AgentTimeoutError) and the Terminus-2 turn cap
(score.py `turn_capped`, round p1h; decision 2026-11-29). In the primary version both keep their verifier reward.
Input is a score.py trials.csv. Per row: pass rate both ways, the number of force-stopped trials that passed, and the turn-capped count. Pairs:
every rows.json pair whose rows are present, paired over the tasks both rows scored (task score = mean over that
row's trials of the task, so a fallback repeat averages its two runs), with score.py's boot_pair (10,000 resamples,
95% percentile interval). The primary numbers are score.py's own; this file only adds the timeout = 0 column, so the
verifier column here can differ from bootstrap.md in the CI's last digit (different resampling stream).
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import load_rows  # noqa: E402
from vm.eval.score import boot_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    S = defaultdict(lambda: defaultdict(lambda: [[], []]))  # row -> task -> [verifier scores, timeout=0 scores]
    capped = defaultdict(int)
    with open(a.trials, newline="") as f:
        for t in csv.DictReader(f):
            if t["reward"] == "":
                continue
            v = float(float(t["reward"]) == 1)
            S[t["row"]][t["task"]][0].append(v)
            forced = t["exc"] == "AgentTimeoutError" or t.get("turn_capped") == "True"
            S[t["row"]][t["task"]][1].append(0.0 if forced else v)
            capped[t["row"]] += t.get("turn_capped") == "True"
    L = [f"# {a.trials}: verifier reward (primary) and forced stops (AgentTimeout, turn cap) = 0", "",
         "| row | trials | pass (verifier) | pass (timeout=0) | forced-stop passes | turn-capped |", "|---|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for row in sorted(S):
        v = [x for s in S[row].values() for x in s[0]]
        z = [x for s in S[row].values() for x in s[1]]
        tot = [tot[0] + len(v), tot[1] + sum(v), tot[2] + sum(z)]
        L.append(f"| {row} | {len(v)} | {sum(v) / len(v):.4f} | {sum(z) / len(z):.4f} | {int(sum(v) - sum(z))} | {capped[row]} |")
    L.append(f"| pooled | {tot[0]} | {tot[1] / tot[0]:.4f} | {tot[2] / tot[0]:.4f} | {int(tot[1] - tot[2])} | {sum(capped.values())} |")
    L += ["", f"Paired gaps in points, 95% bootstrap CI over tasks ({a.boot} resamples).", "",
          "| pair | role | tasks | verifier | timeout=0 |", "|---|---|---|---|---|"]
    rng = random.Random(a.seed)
    for p in load_rows()["pairs"]:
        ra, rb = p["a"][0], p["b"][0]
        if ra not in S or rb not in S:
            continue
        tasks = sorted(set(S[ra]) & set(S[rb]))
        cells = []
        for k in (0, 1):
            m = lambda r: {t: sum(S[r][t][k]) / len(S[r][t][k]) for t in tasks}  # noqa: E731
            r = boot_pair(m(ra), m(rb), tasks, a.boot, rng)
            cells.append(f"{100 * r['diff']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]")
        L.append(f"| {p['name']} | {p['role']} | {len(tasks)} | {cells[0]} | {cells[1]} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
