"""Draw the 300 new held-out tasks of eval round 2 (analysis plan amendment of 2026-11-27 ~17:30Z).

    uv run --with pandas --with pyarrow python -m analysis.heldout_round2 draw
    uv run --with pandas --with pyarrow --with scikit-learn python -m analysis.heldout_round2 neardup

draw: eligibility of pipeline/select_sets.py, minus every (subset, task) with a trajectory in the seed pool
(data/seed_rows/trajectories{,_topup}.parquet) and minus the existing 300. Each (subset, domain) cell gets as many
tasks as it has in the existing 300. Every cell's eligible tasks are put in one random order (RNG 20261124+2, the
order DataFrame.sample uses, so its first n rows are what `stratified` would draw); the first n are the draw and the
following ones are its replacements, in that order. Writes order.csv and the list of task dirs to extract.

neardup: similarity (the measures of analysis/near_dup.py) of every extracted candidate to the 1,092 training
seeds. Writes neardup.csv. A candidate with any measure above 0.8 is dropped.

Evaluation work (reads original task dirs), outside pipeline/ for the sealing rule. Output: runs/heldout_expand/round2/.
"""
from __future__ import annotations

import csv
import json
import math
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.select_sets import RNG
from pipeline.select_topup import ROOT, SETS, eligible

SEED = RNG + 2
OUT = ROOT / "runs/heldout_expand/round2"
COLS = ["subset", "domain", "task", "trial_name", "clean_dir", "final_n_files", "final_n_lines"]
POOL = [ROOT / "data/seed_rows/trajectories.parquet", ROOT / "data/seed_rows/trajectories_topup.parquet"]
THRESHOLD = 0.8


def spares(n: int) -> int:
    return max(3, math.ceil(0.1 * n))


def draw():
    elig = eligible()
    tasks = elig.drop_duplicates("clean_dir")
    cmap = pd.read_parquet(ROOT / "data/tasks/corpus_task_map.parquet", columns=["subset", "task", "trial_name"])
    pool_names = set()
    for f in POOL:
        pool_names |= set(pq.read_table(f, columns=["trial_name"]).column(0).to_pylist())
    hit = cmap[cmap["trial_name"].isin(pool_names)]
    assert set(hit["trial_name"]) == pool_names, "seed-pool trajectories missing from the task map"
    pool_keys = set(zip(hit["subset"], hit["task"]))
    held = pd.read_csv(SETS / "heldout.csv")
    assert len(held) == 300 and held["clean_dir"].nunique() == 300
    held_keys = set(zip(held["subset"], held["task"]))
    excluded = pool_keys | held_keys
    key = pd.Series(list(zip(tasks["subset"], tasks["task"])), index=tasks.index)
    rem = tasks[~key.isin(excluded) & ~tasks["clean_dir"].isin(set(held["clean_dir"]))]
    alloc = held.groupby(["subset", "domain"]).size()
    by = rem.groupby(["subset", "domain"])
    order = []
    for cell, n in alloc.items():
        g = by.get_group(cell)
        assert len(g) >= n + spares(n), f"cell {cell}: {len(g)} eligible for {n} + spares"
        perm = g.sample(frac=1, random_state=SEED)
        assert list(g.sample(n=int(n), random_state=SEED).index) == list(perm.index[:n])
        order.append(perm.assign(cell_quota=int(n), rank=range(len(perm)), cell_eligible=len(perm)))
    order = pd.concat(order)
    OUT.mkdir(parents=True, exist_ok=True)
    order[COLS + ["cell_quota", "rank", "cell_eligible"]].to_csv(OUT / "order.csv", index=False)
    want = order[order["rank"] < order["cell_quota"] + order["cell_quota"].map(spares)]
    (OUT / "extract_list.txt").write_text("".join(c + "\n" for c in want["clean_dir"]))
    info = {"seed": SEED, "eligible_trajectories": len(elig), "eligible_tasks": len(tasks),
            "seed_pool_trajectories": len(pool_names), "excluded_keys_seed_pool": len(pool_keys),
            "excluded_keys_heldout": len(held_keys), "remaining_tasks": len(rem), "cells": len(alloc),
            "draw": int(alloc.sum()), "extracted_with_spares": len(want),
            "min_eligible_over_quota": round(float((order["cell_eligible"] / order["cell_quota"]).min()), 1)}
    (OUT / "draw.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def neardup():
    from sklearn.feature_extraction.text import TfidfVectorizer

    from analysis.near_dup import jaccard_row, norm_ws, shingles
    from pipeline.cc.evidence import extract_instruction

    def task_text(c):
        return (ROOT / "data/tasks/clean" / c / "instruction.md").read_text(encoding="utf-8").strip()

    order = list(csv.DictReader(open(OUT / "order.csv")))
    want = set((OUT / "extract_list.txt").read_text().split())
    cand = [r for r in order if r["clean_dir"] in want]
    held = list(csv.DictReader(open(SETS / "heldout.csv")))
    names = (SETS / "train_seeds_v2.txt").read_text().split()
    first = {}
    for f in POOL:
        for row in pq.read_table(f, columns=["trial_name", "conversations"]).to_pylist():
            if row["trial_name"] in set(names):
                first[row["trial_name"]] = extract_instruction(row["conversations"][0]["content"])
    assert len(names) == 1092 and set(first) == set(names)
    seed_text = [first[n] for n in names]
    h_text, c_text = [task_text(r["clean_dir"]) for r in held], [task_text(r["clean_dir"]) for r in cand]
    # one vocabulary over seeds, the existing 300 and all candidates, so that the two sets are comparable
    corpus = seed_text + h_text + c_text
    vec = {"word_cos": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True).fit(corpus),
           "char_cos": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True).fit(corpus)}
    seed_sh = [shingles(t) for t in seed_text]
    seed_norm = {norm_ws(t) for t in seed_text}
    held_norm = {norm_ws(t) for t in h_text}
    out = []
    for group, rows, texts in (("round1", held, h_text), ("candidate", cand, c_text)):
        sims = {m: (v.transform(texts) @ v.transform(seed_text).T).toarray() for m, v in vec.items()}
        sims["jac5"] = np.vstack([jaccard_row(shingles(t), seed_sh) for t in texts])
        for i, (r, t) in enumerate(zip(rows, texts)):
            rec = {"group": group, "clean_dir": r["clean_dir"], "subset": r["subset"], "domain": r["domain"]}
            for m, X in sims.items():
                j = int(np.argmax(X[i]))
                rec[m] = round(float(X[i, j]), 4)
                rec[m + "_seed"] = names[j]
            rec["verbatim_seed"] = int(norm_ws(t) in seed_norm)
            rec["verbatim_round1"] = int(group == "candidate" and norm_ws(t) in held_norm)
            rec["drop"] = int(group == "candidate" and (max(rec[m] for m in sims) > THRESHOLD or rec["verbatim_seed"]
                                                         or rec["verbatim_round1"]))
            out.append(rec)
    with open(OUT / "neardup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for group in ("round1", "candidate"):
        g = [r for r in out if r["group"] == group]
        print(group, len(g), {m: (round(float(np.median([r[m] for r in g])), 4), max(r[m] for r in g))
                              for m in ("word_cos", "char_cos", "jac5")},
              "verbatim", sum(r["verbatim_seed"] + r["verbatim_round1"] for r in g), "dropped", sum(r["drop"] for r in g))


if __name__ == "__main__":
    {"draw": draw, "neardup": neardup}[sys.argv[1]]()
