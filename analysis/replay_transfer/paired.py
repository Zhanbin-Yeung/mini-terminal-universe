"""Paired replay-transfer contrasts (G3 and the phase-2 positive control), bootstrap over seeds.

    python3 -I analysis/replay_transfer/paired.py

Reads runs/analysis/replay_transfer/results_<arm>.jsonl and writes runs/analysis/replay_transfer/paired.json.
Every replayed item counts; a replay without a reward (suspect twice, unresolved) counts as 0, as in summary.json's
`replay_pass_rate_all`. Pairs use the seeds present in both arms. 10,000 resamples, seed 0, 95% percentile interval.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "runs/analysis/replay_transfer"
PAIRS = [
    # phase 1: each arm's own recordings replayed in the original environment, official tests (all 1,092 seeds)
    ("o", "r1v", "environment (G3)"),
    ("o", "r1", "environment + instruction"),
    ("r1v", "r1", "instruction"),
    # phase 2: O's recordings replayed into e0, the completed reconstruction, and the original (200 seeds)
    ("o", "o_completed", "original - completed reconstruction"),
    ("o_completed", "o_e0", "completed reconstruction - replayed workspace only"),
    ("o", "o_e0", "original - replayed workspace only"),
]


def load(arm: str) -> dict[str, float]:
    out = {}
    for line in (OUT / f"results_{arm}.jsonl").open():
        r = json.loads(line)
        out[r["seed"]] = 1.0 if r.get("replay_reward") == 1.0 else 0.0
    return out


def boot(d: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(d)
    means = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> int:
    arms = {a for p in PAIRS for a in p[:2]}
    data = {a: load(a) for a in arms}
    res = {"arms": {a: {"n": len(v), "pass": sum(v.values()), "rate": round(sum(v.values()) / len(v), 4)}
                    for a, v in sorted(data.items())}, "pairs": []}
    for a, b, name in PAIRS:
        seeds = sorted(set(data[a]) & set(data[b]))
        d = [data[a][s] - data[b][s] for s in seeds]
        lo, hi = boot(d)
        res["pairs"].append({"a": a, "b": b, "name": name, "n": len(seeds),
                             "a_rate": round(sum(data[a][s] for s in seeds) / len(seeds), 4),
                             "b_rate": round(sum(data[b][s] for s in seeds) / len(seeds), 4),
                             "diff_pts": round(100 * sum(d) / len(d), 1),
                             "ci95_pts": [round(100 * lo, 1), round(100 * hi, 1)]})
    (OUT / "paired.json").write_text(json.dumps(res, indent=1) + "\n")
    for a, v in res["arms"].items():
        print(f"{a:12s} {v['pass']:>5.0f}/{v['n']:<5d} {100 * v['rate']:.1f}%")
    for p in res["pairs"]:
        print(f"{p['a']} - {p['b']} ({p['name']}, n={p['n']}): {p['diff_pts']:+.1f} [{p['ci95_pts'][0]:+.1f}, {p['ci95_pts'][1]:+.1f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
