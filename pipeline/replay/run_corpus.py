"""Replay every corpus parquet under a root and write a per-subset/domain summary.

    python -m pipeline.replay.run_corpus \
        --root data/corpus/synthetic_tasks/skill_based --out data/replay --workers 22

Input layout: <root>/<subset>/<domain>/data_filtered.parquet
Output: <out>/<subset>/<domain>.jsonl and <out>/summary.json. A finished domain
(its .jsonl plus a .done marker) is skipped on re-run, so the job can resume.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

from .cli import _rows
from .replay import replay_row


def _work(row: dict) -> tuple[str, dict]:
    rec = replay_row(row)
    fw = rec.get("final_workspace") or {}
    es = rec.get("e0_stats") or {}
    stat = {
        "error": rec.get("error") is not None,
        "seed": bool(fw.get("passes_seed_filter")),
        "instr_missing": bool(rec.get("instruction_paths_missing")),
        "final_files": fw.get("n_files", 0),
        "final_lines": fw.get("n_lines", 0),
        "e0_files": es.get("n_files", 0),
        "e0_full": es.get("n_full", 0),
        "e0_partial": es.get("n_partial", 0),
        "e0_path_only": es.get("n_path_only", 0),
    }
    return json.dumps(rec, ensure_ascii=False), stat


def _summarize(stats: list[dict], seconds: float) -> dict:
    n = len(stats)
    s = {"rows": n, "errors": sum(x["error"] for x in stats), "seconds": round(seconds, 1),
         "seed_pass": sum(x["seed"] for x in stats),
         "instruction_paths_missing_rows": sum(x["instr_missing"] for x in stats),
         "seed_pass_without_instr_missing": sum(x["seed"] and not x["instr_missing"] for x in stats)}
    s["seed_pass_rate"] = round(s["seed_pass"] / n, 4) if n else None
    for k in ("final_files", "final_lines", "e0_files", "e0_full", "e0_partial", "e0_path_only"):
        s["mean_" + k] = round(sum(x[k] for x in stats) / n, 2) if n else None
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--chunksize", type=int, default=16)
    ap.add_argument("--pattern", default="*/*/data_filtered.parquet")
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.root, args.pattern)))
    summary_path = os.path.join(args.out, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    t_all = time.perf_counter()
    with Pool(args.workers) as pool:
        for f in files:
            rel = os.path.relpath(os.path.dirname(f), args.root)
            subset, domain = rel.split(os.sep)[:2]
            out_dir = os.path.join(args.out, subset)
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, domain + ".jsonl")
            if os.path.exists(out + ".done") and f"{subset}/{domain}" in summary:
                print(f"skip {subset}/{domain} (done)", file=sys.stderr)
                continue
            t0 = time.perf_counter()
            stats = []
            tmp = out + ".partial"
            with open(tmp, "w", encoding="utf-8") as fh:
                for line, st in pool.imap(_work, _rows(f, 256, None), chunksize=args.chunksize):
                    fh.write(line + "\n")
                    stats.append(st)
            os.replace(tmp, out)
            open(out + ".done", "w").close()
            summary[f"{subset}/{domain}"] = _summarize(stats, time.perf_counter() - t0)
            with open(summary_path, "w") as fh:
                json.dump(summary, fh, indent=1, sort_keys=True)
            s = summary[f"{subset}/{domain}"]
            print(f"{subset}/{domain}: {s['rows']} rows, {s['errors']} errors, seed pass {s['seed_pass']} "
                  f"({s['seed_pass_rate']}), {s['rows'] / max(s['seconds'], 1e-9):.0f} rows/s", file=sys.stderr)
    keys = ("rows", "errors", "seed_pass", "instruction_paths_missing_rows", "seed_pass_without_instr_missing")
    total = dict.fromkeys(keys, 0)
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        for key in keys:
            total[key] += v.get(key, 0)
    total["seed_pass_rate"] = round(total["seed_pass"] / total["rows"], 4) if total["rows"] else None
    by_subset: dict[str, dict] = {}
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        sub = by_subset.setdefault(k.split("/")[0], dict.fromkeys(keys, 0))
        for key in keys:
            sub[key] += v.get(key, 0)
    for sub in by_subset.values():
        sub["seed_pass_rate"] = round(sub["seed_pass"] / sub["rows"], 4) if sub["rows"] else None
    summary["_total"] = total
    summary["_by_subset"] = by_subset
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    print(f"all done in {time.perf_counter() - t_all:.0f}s: {json.dumps(total)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
