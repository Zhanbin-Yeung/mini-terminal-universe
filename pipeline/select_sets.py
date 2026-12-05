"""Select the held-out evaluation tasks and the training seeds (analysis plan §2).

Inputs (all on the VM):
  data/replay_rows.parquet           one row per trajectory: seed-filter pass, replay stats
  data/tasks/corpus_task_map.parquet trajectory -> original task, matched by instruction text
                                     (all 139,841 rows match exactly one dir; `clean_dir`, `keep`)

A task is identified by its clean dir (`<archive>__<task_id>`). Task ids alone are NOT unique:
ids repeat across subsets and medium shards, and those are always different tasks
(stage 0 found 0 duplicate instruction texts in the whole pool, vm/taskprep/dup_report.py).

Rules:
  eligible trajectory = final-workspace seed filter passes, no replay error, no instruction paths missing,
                        task kept (not URL-dependent or ambiguous)
  held-out (N)        = tasks from eligible ones, stratified by (subset, domain) in proportion
  exclusion           = every trajectory of a held-out task
  seeds (M)           = one trajectory per remaining task, same stratification
  pilot subsets       = stratified by subset
Deterministic: fixed RNG seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RNG = 20261124


def proportional(counts: pd.Series, n: int) -> pd.Series:
    quota = counts / counts.sum() * n
    alloc = quota.astype(int)
    for idx in (quota - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[idx] += 1
    return alloc.clip(upper=counts)


def stratified(df: pd.DataFrame, n: int, by: list[str], seed: int) -> pd.DataFrame:
    alloc = proportional(df.groupby(by).size(), n)
    parts = []
    for k, g in df.groupby(by):
        k = k[0] if len(by) == 1 and isinstance(k, tuple) else k  # pandas gives 1-tuples for a 1-column groupby
        if alloc.get(k, 0) > 0:
            parts.append(g.sample(n=int(alloc[k]), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-heldout", type=int, default=150)
    ap.add_argument("--n-pilot-eval", type=int, default=50)
    ap.add_argument("--n-seeds", type=int, default=1100)
    ap.add_argument("--n-pilot-seeds", type=int, default=20)
    ap.add_argument("--n-reserve", type=int, default=600, help="extra seeds kept on disk as a reserve")
    ap.add_argument("--out", default="data/sets")
    a = ap.parse_args()

    rows = pd.read_parquet("data/replay_rows.parquet")
    cmap = pd.read_parquet("data/tasks/corpus_task_map.parquet")
    cmap = cmap[cmap["match"] == "exact"]
    df = rows.merge(cmap[["subset", "task", "trial_name", "clean_dir", "keep"]], on=["subset", "task", "trial_name"])
    assert len(df) == len(rows), f"mapping lost rows: {len(rows)} -> {len(df)}"
    keep = df["keep"].astype(str).str.lower().isin(["yes", "true", "1"])
    ok = keep & df["passes_seed_filter"].astype(bool) & df["error"].isna()
    if "instruction_paths_missing" in df:
        ok &= ~df["instruction_paths_missing"].fillna(False).astype(bool)
    elig = df[ok].copy()
    print(f"eligible trajectories: {len(elig)} / {len(df)}; tasks: {elig['clean_dir'].nunique()}")

    tasks = elig.drop_duplicates("clean_dir")
    held = stratified(tasks, a.n_heldout, ["subset", "domain"], RNG)
    pilot_eval = stratified(held, a.n_pilot_eval, ["subset"], RNG)

    pool = elig[~elig["clean_dir"].isin(set(held["clean_dir"]))]
    pool_tasks = pool.sample(frac=1, random_state=RNG).drop_duplicates("clean_dir")
    seeds_all = stratified(pool_tasks, a.n_seeds + a.n_reserve, ["subset", "domain"], RNG)
    seeds = stratified(seeds_all, a.n_seeds, ["subset", "domain"], RNG)
    reserve = seeds_all[~seeds_all["clean_dir"].isin(set(seeds["clean_dir"]))]
    pilot_seeds = stratified(seeds, a.n_pilot_seeds, ["subset"], RNG)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["subset", "domain", "task", "trial_name", "clean_dir", "final_n_files", "final_n_lines"]
    for name, d in [("heldout", held), ("heldout_pilot", pilot_eval), ("seeds", seeds),
                    ("seeds_reserve", reserve), ("seeds_pilot", pilot_seeds)]:
        d[cols].to_csv(out / f"{name}.csv", index=False)
        print(f"{name:14s} {len(d):5d}", d.groupby("subset").size().to_dict())
    print("trajectories excluded because their task is held out:", int(elig["clean_dir"].isin(set(held["clean_dir"])).sum()))


if __name__ == "__main__":
    main()
