"""Duplicate task ids across archives/subsets: compare instruction.md, tests, environment files. Run with `python -I`.
subset: easy->easy, medium_shard1/2->medium, mixed->mixed. Writes data/tasks/task_hashes.csv and prints a summary."""
import csv, hashlib, os, re, collections, random
from multiprocessing import Pool
SUB = {"easy": "easy", "medium_shard1": "medium", "medium_shard2": "medium", "mixed": "mixed"}
def h(b): return hashlib.sha1(b).hexdigest()[:12]
def rd(p):
    try: return open(p, "rb").read()
    except OSError: return b""
def row(r):
    p = r["path"]; ins = rd(p + "/instruction.md")
    norm = re.sub(r"\s+", " ", ins.decode(errors="replace")).strip().encode()
    tests = b"".join(rd(p + "/tests/" + f) for f in sorted(os.listdir(p + "/tests"))) if os.path.isdir(p + "/tests") else b""
    fh = hashlib.sha1()
    fd = p + "/environment/files"
    for root, ds, fs in os.walk(fd):
        ds.sort()
        for f in sorted(fs):
            fp = os.path.join(root, f); fh.update(os.path.relpath(fp, fd).encode()); fh.update(rd(fp))
    return [r["archive"], SUB[r["archive"]], r["domain"], r["task_id"], h(ins), h(norm), h(tests), fh.hexdigest()[:12], r["dockerfile_hash"]]
if __name__ == "__main__":
    rows = list(csv.DictReader(open("data/tasks/inventory.csv")))
    with Pool(4) as p, open("data/tasks/task_hashes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["archive", "subset", "domain", "task_id", "instr", "instr_norm", "tests", "files", "dockerfile"])
        for r in p.imap(row, rows, chunksize=300): w.writerow(r)
