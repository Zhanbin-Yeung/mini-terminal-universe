"""Top up the pipeline run's seed set to the original 1,100 (decision 2026-11-26).

    uv run --with pandas --with pyarrow python -m pipeline.select_topup

The rule first, then the draw:
  1. keep the original seeds (data/sets/seeds.csv) that pass the content-only seed rule (>= 5 files and >= 100 lines
     in the final workspace, counting only files whose content was seen: final_workspace.files[].content_known);
  2. for each (subset, domain) stratum of the original draw, draw as many new seeds as that stratum lost, so the
     per-stratum (hence per-domain) counts equal the original 1,100.
Candidates = pipeline/select_sets.py's eligibility (task kept, seed filter passes, no replay error, no instruction
paths missing), minus every trajectory of a held-out task (data/sets/heldout.csv) and minus the tasks of the original
1,100 seeds; one trajectory per task, chosen the way select_sets does (shuffle with the RNG, first per task).
Within a stratum the candidate tasks are visited in a random order (RNG 20261201) and the first ones that pass the
content-only rule are kept: a uniform draw among passing candidates. Pass/fail comes from data/sets/content_only_pass.tsv
(the full replay output on the GPU server, which the replay is deterministic to reproduce); records and trajectories of
new seeds come from data/seed_rows (reserve) or, read-only, from the GPU server (ssh host $MTU_GPU_HOST, project dir
$MTU_GPU_ROOT, a Python with pyarrow $MTU_GPU_PY; defaults are the original run's).
Outputs: data/sets/seeds_topup.csv (new seeds, select_sets columns + passes_content_only), data/seed_rows/replay_topup.jsonl
(their replay records), data/seed_rows/trajectories_topup.parquet (trajectories of
replayed new seeds), runs/pipeline/rerun_cc/full_seeds.txt (kept + new), runs/pipeline/rerun_cc/topup_seeds.txt.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RNG = 20261201
SETS = ROOT / "data/sets"


def content_only(rec: dict) -> bool:
    fs = [f for f in rec["final_workspace"]["files"] if f.get("content_known")]
    return len(fs) >= 5 and sum(f["lines"] or 0 for f in fs) >= 100


def eligible() -> pd.DataFrame:
    """select_sets.main's eligible trajectories, unchanged."""
    rows = pd.read_parquet(ROOT / "data/replay_rows.parquet")
    cmap = pd.read_parquet(ROOT / "data/tasks/corpus_task_map.parquet")
    cmap = cmap[cmap["match"] == "exact"]
    df = rows.merge(cmap[["subset", "task", "trial_name", "clean_dir", "keep"]], on=["subset", "task", "trial_name"])
    keep = df["keep"].astype(str).str.lower().isin(["yes", "true", "1"])
    ok = keep & df["passes_seed_filter"].astype(bool) & df["error"].isna()
    ok &= ~df["instruction_paths_missing"].fillna(False).astype(bool)
    return df[ok].copy()


GPU_HOST = os.environ.get("MTU_GPU_HOST", "autodl")  # ssh host of the GPU server
GPU_ROOT = os.environ.get("MTU_GPU_ROOT", "/root/autodl-tmp/mini-terminal-universe")
GPU_REPLAY = f"{GPU_ROOT}/data/replay"  # full replay records, 139,841 (Phase 0)
GPU_CORPUS = f"{GPU_ROOT}/data/corpus/synthetic_tasks/skill_based"
GPU_PY = os.environ.get("MTU_GPU_PY", "/root/miniconda3/bin/python") + " -I -"  # has pyarrow (the vLLM venv does not)


def pass_table() -> dict[str, bool]:
    """data/sets/content_only_pass.tsv: content_only() over the full replay output on the GPU server (one line per
    trajectory). Cross-checked against data/seed_rows/replay.jsonl: 0 mismatches on the 1,700 local records."""
    return {a: b == "1" for a, b in (l.rstrip("\n").split("\t") for l in open(SETS / "content_only_pass.tsv"))}


def fetch_remote(names: list[str], subsets: dict[str, tuple[str, str]]) -> tuple[list[dict], list[dict]]:
    """Replay records and corpus rows (all columns) of `names` from the GPU server, read-only."""
    import io
    import subprocess
    import pyarrow as pa
    want = json.dumps({n: subsets[n] for n in names})
    script = f"""
import json, sys, io
import pyarrow as pa, pyarrow.parquet as pq
want = json.loads({want!r})
files = {{}}
for n, (sub, dom) in want.items():
    files.setdefault((sub, dom), set()).add(n)
recs, rows = [], []
for (sub, dom), ns in files.items():
    for line in open(f"{GPU_REPLAY}/{{sub}}/{{dom}}.jsonl"):
        if any(n in line for n in ns):
            r = json.loads(line)
            if r["trial_name"] in ns:
                recs.append(r)
    pf = pq.ParquetFile(f"{GPU_CORPUS}/{{sub}}/{{dom}}/data_filtered.parquet")
    for b in pf.iter_batches(batch_size=512):
        for row in b.to_pylist():
            if row["trial_name"] in ns:
                rows.append(row)
buf = io.BytesIO()
pq.write_table(pa.Table.from_pylist(rows), buf)
sys.stdout.write(json.dumps(recs) + "\\n")
sys.stdout.buffer.write(buf.getvalue())
"""
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", GPU_HOST, GPU_PY], input=script.encode(), capture_output=True,
                         timeout=3600)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode()[-500:])
    head, _, tail = out.stdout.partition(b"\n")
    recs = json.loads(head)
    rows = pq.read_table(io.BytesIO(tail)).to_pylist()
    return recs, rows


def main():
    seeds = pd.read_csv(SETS / "seeds.csv")
    held = pd.read_csv(SETS / "heldout.csv")
    ok = pass_table()
    seeds["passes_content_only"] = seeds.trial_name.map(ok)
    kept = seeds[seeds.passes_content_only]
    by = ["subset", "domain"]
    need = (seeds.groupby(by).size() - kept.groupby(by).size().reindex(seeds.groupby(by).size().index, fill_value=0))

    elig = eligible()
    pool = elig[~elig.clean_dir.isin(set(held.clean_dir)) & ~elig.clean_dir.isin(set(seeds.clean_dir))]
    pool_tasks = pool.sample(frac=1, random_state=RNG).drop_duplicates("clean_dir")  # one trajectory per task
    new, log = [], []
    for (sub, dom), n in need.items():
        if n <= 0:
            continue
        cand = pool_tasks[(pool_tasks.subset == sub) & (pool_tasks.domain == dom)].sample(frac=1, random_state=RNG)
        passing = cand[cand.trial_name.map(ok).astype(bool)]
        got = passing.head(int(n))  # first n passing in random order = uniform among passing candidates
        log.append({"subset": sub, "domain": dom, "need": int(n), "got": len(got), "candidates": len(cand),
                    "passing": len(passing)})
        new.append(got)
        print(log[-1], flush=True)
    new = pd.concat(new)
    new["passes_content_only"] = True

    # replay records and trajectories: local for reserve seeds, fetched read-only from the GPU server otherwise
    local = {}
    for line in open(ROOT / "data/seed_rows/replay.jsonl"):
        r = json.loads(line)
        local[r["trial_name"]] = r
    remote = [t for t in new.trial_name if t not in local]
    recs, rows = fetch_remote(remote, {t: (s_, d) for t, s_, d in zip(new.trial_name, new.subset, new.domain)}) \
        if remote else ([], [])
    assert {r["trial_name"] for r in recs} == set(remote) == {r["trial_name"] for r in rows}, "fetch incomplete"
    assert all(content_only(r) for r in recs)
    allrec = {**local, **{r["trial_name"]: r for r in recs}}
    cols = ["subset", "domain", "task", "trial_name", "clean_dir", "final_n_files", "final_n_lines", "passes_content_only"]
    new[cols].to_csv(SETS / "seeds_topup.csv", index=False)
    with open(ROOT / "data/seed_rows/replay_topup.jsonl", "w") as f:
        for t in new.trial_name:
            f.write(json.dumps(allrec[t], ensure_ascii=False) + "\n")
    if rows:
        import pyarrow as pa
        pq.write_table(pa.Table.from_pylist(rows), ROOT / "data/seed_rows/trajectories_topup.parquet")
    rcc = ROOT / "runs/pipeline/rerun_cc"
    (rcc / "topup_seeds.txt").write_text("\n".join(sorted(new.trial_name)) + "\n")
    (rcc / "full_seeds.txt").write_text("\n".join(sorted(set(kept.trial_name) | set(new.trial_name))) + "\n")
    (rcc / "topup_log.json").write_text(json.dumps({"rng": RNG, "kept": len(kept), "new": len(new),
                                                   "from_reserve": len(new) - len(remote), "fetched": len(remote),
                                                   "strata": log}, indent=1))
    print(f"kept {len(kept)} + new {len(new)} (reserve {len(new) - len(remote)}, fetched {len(remote)}) = "
          f"{len(kept) + len(new)}")


if __name__ == "__main__":
    main()
