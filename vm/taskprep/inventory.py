"""Stage 0 inventory: one row per original NVIDIA task. Run with `python -I`."""
import csv, hashlib, os, re, sys
from multiprocessing import Pool

ROOT = "data/tasks/extracted"
ARCHIVES = {  # archive -> path to dir holding <domain>/ (or domain dirs directly)
    "easy": "easy/easy_5000", "medium_shard1": "medium_shard1/medium_20000",
    "medium_shard2": "medium_shard2/medium_5000",
}
MIXED = ["data_processing", "data_science", "debugging", "file_operations", "scientific_computing", "security"]
COPY_RE = re.compile(r"^\s*COPY\s+files/\s+/app/?\s*$", re.M)

def norm_dockerfile(txt):
    txt = COPY_RE.sub("", txt)
    return "\n".join(l.rstrip() for l in txt.strip().splitlines())

def row(args):
    arch, domain, tid, path = args
    df = os.path.join(path, "environment", "Dockerfile")
    try:
        txt = open(df, errors="replace").read()
        h = hashlib.sha256(norm_dockerfile(txt).encode()).hexdigest()[:12]
        has_copy = bool(COPY_RE.search(txt))
    except OSError:
        h, has_copy = "", False
    n = 0
    fd = os.path.join(path, "environment", "files")
    if os.path.isdir(fd):
        for _, _, fs in os.walk(fd): n += len(fs)
    return [tid, domain, arch, h, n, int(os.path.exists(os.path.join(path, "tests", "test_requirements.txt"))), int(has_copy), path]

def items():
    for arch, rel in ARCHIVES.items():
        b = os.path.join(ROOT, rel)
        for dom in sorted(os.listdir(b)):
            if os.path.isdir(os.path.join(b, dom)):
                for t in sorted(os.listdir(os.path.join(b, dom))):
                    p = os.path.join(b, dom, t)
                    if os.path.isdir(p): yield (arch, dom, t, p)
    for dom in MIXED:
        b = os.path.join(ROOT, "mixed_" + dom, dom)
        for t in sorted(os.listdir(b)):
            p = os.path.join(b, t)
            if os.path.isdir(p): yield ("mixed", dom, t, p)

if __name__ == "__main__":
    with Pool(4) as pool, open("data/tasks/inventory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "domain", "archive", "dockerfile_hash", "n_files", "has_test_requirements", "has_copy_line", "path"])
        for r in pool.imap(row, items(), chunksize=200): w.writerow(r)
