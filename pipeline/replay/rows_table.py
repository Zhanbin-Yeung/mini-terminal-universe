"""Compact one-row-per-trajectory table from run_corpus output.

    python -m pipeline.replay.rows_table --replay data/replay --out data/replay/rows.parquet --workers 22

Reads <replay>/<subset>/<domain>.jsonl and keeps only the fields needed to pick
seeds and held-out tasks, so the multi-GB jsonl never has to leave the server.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from multiprocessing import Pool

COLUMNS = ["subset", "domain", "task", "trial_name", "passes_seed_filter", "final_n_files", "final_n_lines",
           "e0_n_files_full", "e0_n_files_partial", "e0_n_path_only", "instruction_paths_missing",
           "n_instruction_paths_missing", "n_warnings", "error"]


def _rows_of(path: str) -> list[dict]:
    domain = os.path.basename(path)[: -len(".jsonl")]
    subset = os.path.basename(os.path.dirname(path))
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            fw = r.get("final_workspace") or {}
            es = r.get("e0_stats") or {}
            missing = r.get("instruction_paths_missing") or []
            out.append({
                "subset": subset,
                "domain": domain,
                "task": r.get("task"),
                "trial_name": r.get("trial_name"),
                "passes_seed_filter": bool(fw.get("passes_seed_filter")),
                "final_n_files": int(fw.get("n_files") or 0),
                "final_n_lines": int(fw.get("n_lines") or 0),
                "e0_n_files_full": int(es.get("n_full") or 0),
                "e0_n_files_partial": int(es.get("n_partial") or 0),
                "e0_n_path_only": int(es.get("n_path_only") or 0),
                "instruction_paths_missing": bool(missing),
                "n_instruction_paths_missing": len(missing),
                "n_warnings": int(sum((r.get("warning_counts") or {}).values())),
                "error": r.get("error"),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.replay, "*", "*.jsonl")))
    with Pool(args.workers) as pool:
        parts = pool.map(_rows_of, files)
    rows = [r for part in parts for r in part]
    schema = pa.schema([
        ("subset", pa.string()), ("domain", pa.string()), ("task", pa.string()), ("trial_name", pa.string()),
        ("passes_seed_filter", pa.bool_()), ("final_n_files", pa.int32()), ("final_n_lines", pa.int64()),
        ("e0_n_files_full", pa.int32()), ("e0_n_files_partial", pa.int32()), ("e0_n_path_only", pa.int32()),
        ("instruction_paths_missing", pa.bool_()), ("n_instruction_paths_missing", pa.int32()),
        ("n_warnings", pa.int32()), ("error", pa.string()),
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, args.out, compression="zstd")
    print(f"wrote {table.num_rows} rows from {len(files)} files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
