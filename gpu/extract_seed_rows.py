"""Extract selected trajectories and their replay records on the GPU server.

    python gpu/extract_seed_rows.py <trial_names.txt> <out_dir>

Reads corpus parquets under data/corpus/synthetic_tasks/skill_based/<subset>/<domain>/ and replay jsonl
under data/replay/<subset>/<domain>.jsonl. Writes out_dir/trajectories.parquet (all corpus columns) and
out_dir/replay.jsonl, limited to the listed trial_names.
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
names = set(Path(sys.argv[1]).read_text().split())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

tables = []
for f in sorted((ROOT / "data/corpus/synthetic_tasks/skill_based").glob("*/*/data_filtered.parquet")):
    subset, domain = f.parent.parent.name, f.parent.name
    t = pq.read_table(f)
    t = t.filter(pc.is_in(t["trial_name"], value_set=pa.array(sorted(names))))
    if t.num_rows:
        t = t.append_column("subset", pa.array([subset] * t.num_rows)).append_column("domain", pa.array([domain] * t.num_rows))
        tables.append(t)
traj = pa.concat_tables(tables, promote_options="default")
pq.write_table(traj, out / "trajectories.parquet")

n = 0
with open(out / "replay.jsonl", "w") as w:
    for f in sorted((ROOT / "data/replay").glob("*/*.jsonl")):
        for line in open(f):
            # cheap prefilter before json parsing
            if '"trial_name"' not in line:
                continue
            rec = json.loads(line)
            if rec.get("trial_name") in names:
                rec["subset"], rec["domain"] = f.parent.name, f.stem
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
print(f"trajectories: {traj.num_rows}  replay records: {n}  (requested {len(names)})")
