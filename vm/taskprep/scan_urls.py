"""Scan instruction.md, Dockerfile and tests/* of every task for URLs. Writes data/tasks/url_hits.jsonl. Run with `python -I`."""
import csv, json, os, re
from multiprocessing import Pool
URL = re.compile(r"""(?:https?|ftp|git|ssh)://[^\s'"<>)\]}`,\\]+|git@[\w.\-]+:[\w./\-]+""")
def scan(row):
    tid, arch, dom, path = row
    hits = []
    cands = [("instruction", "instruction.md"), ("dockerfile", "environment/Dockerfile")]
    td = os.path.join(path, "tests")
    if os.path.isdir(td):
        cands += [("tests/" + f, "tests/" + f) for f in sorted(os.listdir(td))]
    for kind, rel in cands:
        p = os.path.join(path, rel)
        try:
            if os.path.getsize(p) > 2_000_000: continue
            lines = open(p, errors="replace").read().splitlines()
        except OSError:
            continue
        for i, ln in enumerate(lines):
            for m in URL.finditer(ln):
                hits.append({"src": kind, "url": m.group(0).rstrip(".:;"), "line": ln.strip()[:300], "lineno": i + 1})
    return {"task_id": tid, "archive": arch, "domain": dom, "hits": hits} if hits else None
def rows():
    for r in csv.DictReader(open("data/tasks/inventory.csv")):
        yield (r["task_id"], r["archive"], r["domain"], r["path"])
if __name__ == "__main__":
    with Pool(4) as pool, open("data/tasks/url_hits.jsonl", "w") as f:
        for r in pool.imap(scan, rows(), chunksize=200):
            if r: f.write(json.dumps(r) + "\n")
