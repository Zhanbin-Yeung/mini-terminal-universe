"""Aggregate the leak review into the sensitivity drop set (registered: analysis plan, "Completion leaks").

    nice -n 19 python3 -I analysis/leak_final.py     # runs/analysis/leak_v2/{leak_table_v2.csv, drop_set_v2.txt, summary.json}

Inputs in runs/analysis/leak_v2/: candidates.json (analysis/leak_scan.py), verdicts_batch_*.json (first-pass hand
review, one verdict per non-fetch candidate) and adjudication.json (the adjudicator's final call on every candidate it
re-read: {"<seed>#<i>": {"tag", "at_requested_path", "drop", "finding"}}), which overrides the first pass.
Web fetches are reviewed separately and recorded in adjudication.json under "fetch:<seed>".
Drop rule (the same as for the first run): a seed is dropped iff completion pre-created a non-empty file at a path
the task asks the solver to produce, or wrote a requested deliverable in full.
drop_set_v2.txt: sorted seed keys, one per line, trailing newline; its sha256 is in summary.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/analysis/leak_v2"
SEV = {"deliverable_written": 3, "scaffold": 2, "benign": 1}


def main():
    idx = json.loads((D / "pack_index.json").read_text())
    V = {}
    for p in sorted(D.glob("verdicts_batch_*.json")):
        for v in json.loads(p.read_text()):
            V[f"{v['seed']}#{v['i']}"] = v | {"source": "first_pass"}
    want = {f"{k}#{c['i']}" for k, cs in idx.items() for c in cs}
    assert want <= set(V), sorted(want - set(V))[:10]
    A = json.loads((D / "adjudication.json").read_text()) if (D / "adjudication.json").exists() else {}
    for k, a in A.items():
        if k in V:
            V[k] = V[k] | a | {"source": "adjudicated"}
    train = set((ROOT / "data/sets/train_seeds_v2.txt").read_text().split())
    per = {}
    for k, v in V.items():
        if k not in want:
            continue
        s = v["seed"]
        r = per.setdefault(s, {"seed": s, "candidates": 0, "worst_tag": "benign", "drop": False, "findings": [],
                               "adjudicated": 0, "in_train": s in train})
        r["candidates"] += 1
        r["adjudicated"] += v["source"] == "adjudicated"
        if SEV[v["tag"]] > SEV[r["worst_tag"]]:
            r["worst_tag"] = v["tag"]
        r["drop"] |= bool(v["drop"])
        if v["tag"] != "benign" or v["drop"]:
            r["findings"].append(f"{v['path']}: [{v['tag']}{', drop' if v['drop'] else ''}] {v['finding']}")
    drop = sorted(s for s, r in per.items() if r["drop"])
    txt = "".join(s + "\n" for s in drop)
    (D / "drop_set_v2.txt").write_text(txt)
    rows = sorted(per.values(), key=lambda r: (-SEV[r["worst_tag"]], not r["drop"], r["seed"]))
    with open(D / "leak_table_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "in_train", "worst_tag", "drop", "candidates", "adjudicated", "findings"])
        w.writeheader()
        for r in rows:
            w.writerow(r | {"findings": " | ".join(r["findings"])})
    fetch = {k: v for k, v in A.items() if k.startswith("fetch:")}
    res = {"seeds_reviewed": 1100, "seeds_with_candidates": len(per), "candidates": len(want),
           "seeds_by_worst_tag": dict(Counter(r["worst_tag"] for r in per.values())),
           "candidates_by_tag": dict(Counter(V[k]["tag"] for k in want)),
           "adjudicated_candidates": sum(V[k]["source"] == "adjudicated" for k in want),
           "drop_set": drop, "drop_set_size": len(drop), "drop_set_sha256": hashlib.sha256(txt.encode()).hexdigest(),
           "drop_in_train_1092": sum(s in train for s in drop), "train_after_drop": len(train - set(drop)),
           "deliverable_written_seeds": sorted(s for s, r in per.items() if r["worst_tag"] == "deliverable_written"),
           "web_fetch_review": fetch}
    (D / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "web_fetch_review"}, indent=1))


if __name__ == "__main__":
    main()
