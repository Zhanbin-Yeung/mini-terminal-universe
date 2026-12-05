"""Replay a corpus parquet into JSONL records.

    python -m pipeline.replay.cli --input corpus.parquet --output e0.jsonl --workers 22

Rows are streamed in record batches and replayed in a process pool; output
order follows input order.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool

from .replay import replay_row

COLUMNS = ["conversations", "trial_name", "task", "run_id", "episode", "model", "agent"]


def _work(row: dict) -> str:
    return json.dumps(replay_row(row), ensure_ascii=False)


def _rows(path: str, batch_size: int, limit: int | None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
    n = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        for row in batch.to_pylist():
            yield row
            n += 1
            if limit is not None and n >= limit:
                return


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="corpus parquet")
    ap.add_argument("--output", required=True, help="output jsonl")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--chunksize", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    n = errors = 0
    with open(args.output, "w", encoding="utf-8") as out:
        rows = _rows(args.input, args.batch_size, args.limit)
        if args.workers <= 1:
            it = map(_work, rows)
            pool = None
        else:
            pool = Pool(args.workers)
            it = pool.imap(_work, rows, chunksize=args.chunksize)
        try:
            for line in it:
                out.write(line + "\n")
                n += 1
                if '"error": null' not in line:
                    errors += 1
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    dt = time.perf_counter() - t0
    print(f"replayed {n} rows in {dt:.1f}s ({n / dt:.1f} rows/s, {args.workers} workers); "
          f"{errors} rows with errors", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
