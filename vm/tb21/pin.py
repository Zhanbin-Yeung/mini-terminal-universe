"""Write/verify vm/tb21/tb21.lock: per-task content hash of data/tb21/hub/terminal-bench-2-1. Run with `python -I`.
Source: harbor download terminal-bench/terminal-bench-2-1@6 -o data/tb21/hub --export
Usage: python -I vm/tb21/pin.py [--check]"""
import hashlib, json, os, sys
ROOT, LOCK = "data/tb21/hub/terminal-bench-2-1", "vm/tb21/tb21.lock"
def digest(d):
    h = hashlib.sha256()
    for root, ds, fs in os.walk(d):
        ds.sort()
        for f in sorted(fs):
            p = os.path.join(root, f); h.update(os.path.relpath(p, d).encode() + b"\0")
            h.update(os.readlink(p).encode() if os.path.islink(p) else open(p, "rb").read()); h.update(b"\0")
    return h.hexdigest()
cur = {"dataset": "terminal-bench/terminal-bench-2-1@6", "upstream_commit": "12b7565679ce5006230b820666353673a133db93",
       "tasks": {t: digest(os.path.join(ROOT, t)) for t in sorted(os.listdir(ROOT)) if os.path.isdir(os.path.join(ROOT, t))}}
if "--check" in sys.argv:
    old = json.load(open(LOCK))
    bad = sorted(set(old["tasks"].items()) ^ set(cur["tasks"].items()))
    print("OK" if not bad else f"MISMATCH: {sorted({k for k, _ in bad})}"); sys.exit(bool(bad))
json.dump(cur, open(LOCK, "w"), indent=1); print(len(cur["tasks"]), "tasks pinned")
