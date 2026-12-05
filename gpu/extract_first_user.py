"""Extract (subset, domain, task, trial_name, first user message) from the corpus parquets. Run on the GPU server with the venv python.
Usage: python extract_first_user.py <corpus_root> <out.parquet>"""
import sys, glob, os
import pyarrow as pa, pyarrow.parquet as pq
root, out = sys.argv[1], sys.argv[2]
cols = {"subset": [], "domain": [], "task": [], "trial_name": [], "first_user": []}
for p in sorted(glob.glob(f"{root}/*/*/data_filtered.parquet")):
    subset, domain = p.split("/")[-3], p.split("/")[-2]
    pf = pq.ParquetFile(p)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["conversations", "task", "trial_name"]).to_pylist()
        for r in t:
            fu = next((m["content"] for m in r["conversations"] if m["role"] == "user"), "")
            for k, v in zip(cols, (subset, domain, r["task"], r["trial_name"], fu)): cols[k].append(v)
    print(subset, domain, len(cols["task"]), flush=True)
pq.write_table(pa.table(cols), out, compression="zstd")
