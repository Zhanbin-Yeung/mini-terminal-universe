"""Fix the R1 replay-transfer tranche on the training seeds (analysis plan, amendment 2026-11-27, "Replay transfer (D5)").

Selection rule = the verifier-accuracy study's (C6) own, as registered for the first run:
  u2 = sha256(key + "mtu-vacc-v1"); domain = key.split("_task_")[0]; per-domain quota = round(n * |domain| / |pool|)
  with the same rounding fix; within each domain the smallest u2 values.
Pool = the 1,092 training seeds (data/sets/train_seeds_v2.txt), in file order (this sets the tie order of the
rounding fix, as chunk order did in the first run).

Writes, before any R1 replay result exists:
  runs/analysis/replay_transfer/r1_tranche_300.txt   the first R1 tranche
  runs/analysis/replay_transfer/r1_vacc_200.txt      the study's 200 by the same rule on the same pool
  runs/analysis/replay_transfer/r1_tranche.json      quotas, nesting check, sha256 of both lists

    python3 -I analysis/replay_transfer/r1_tranche.py
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/analysis/replay_transfer"
POOL = ROOT / "data/sets/train_seeds_v2.txt"


def u2(key: str) -> float:  # the study's draw key (salt fixed when it was registered)
    return int(hashlib.sha256((key + "mtu-vacc-v1").encode()).hexdigest()[:16], 16) / 16 ** 16


def select(pool: list[str], n: int) -> tuple[list[str], dict]:
    by = collections.defaultdict(list)
    for k in pool:
        by[k.split("_task_")[0]].append(k)
    n = min(n, len(pool))
    quota = {d: round(n * len(v) / len(pool)) for d, v in by.items()}
    while sum(quota.values()) > n:  # rounding fix, as in the study
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(by, key=lambda d: len(by[d]) - quota[d])] += 1
    seeds = []
    for d, v in by.items():
        seeds += sorted(v, key=u2)[: quota[d]]
    return sorted(seeds, key=u2), quota


def main() -> None:
    pool = [s.strip() for s in POOL.read_text().split() if s.strip()]
    assert len(pool) == len(set(pool))
    s300, q300 = select(pool, 300)
    s200, q200 = select(pool, 200)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, seeds in (("r1_tranche_300.txt", s300), ("r1_vacc_200.txt", s200)):
        txt = "\n".join(seeds) + "\n"
        (OUT / name).write_text(txt)
        out[name] = {"n": len(seeds), "sha256": hashlib.sha256(txt.encode()).hexdigest()}
    nested = set(s200) <= set(s300)
    doc = {"rule": "u2 = sha256(key + 'mtu-vacc-v1'), per-domain smallest u2, quotas round(n*|d|/|pool|) + rounding fix",
           "pool": str(POOL.relative_to(ROOT)), "pool_n": len(pool),
           "pool_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
           "quota_300": q300, "quota_200": q200,
           "quota_200_le_300_every_domain": all(q200[d] <= q300[d] for d in q300),
           "nested_200_in_300": nested, "files": out}
    (OUT / "r1_tranche.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
