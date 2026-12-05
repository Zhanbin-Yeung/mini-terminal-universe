"""Delete every task dir under data/tasks/extracted/ and data/tasks/clean/ except the ones listed in a keep file.
Usage: python -I vm/taskprep/prune_tasks.py KEEPFILE [--execute]
KEEPFILE: one clean_dir per line (e.g. mixed__file_operations_task_0010). Dry run unless --execute.
Never touches raw/, manifest.csv, corpus_task_map.parquet, inventory.csv or anything outside the two trees.
Refuses to run if a kept id is unknown to the manifest."""
import csv, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
BASE = os.path.realpath("data/tasks")
def df(): return subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
def main():
    keepfile, execute = sys.argv[1], "--execute" in sys.argv[2:]
    keep = {l.strip() for l in open(keepfile) if l.strip()}
    inv = {(r["archive"], r["task_id"]): r["path"] for r in csv.DictReader(open("data/tasks/inventory.csv"))}
    man = {m["clean_dir"]: (m["archive"], m["task_id"]) for m in csv.DictReader(open("data/tasks/manifest.csv"))}
    unknown = keep - man.keys()
    if unknown: sys.exit(f"{len(unknown)} kept ids not in manifest, e.g. {sorted(unknown)[:3]}")
    targets = []
    for cdir, key in man.items():
        if cdir in keep: continue
        for p in (inv[key], os.path.join("data/tasks/clean", cdir)):
            rp = os.path.realpath(p)
            if os.path.lexists(p) and (rp.startswith(BASE + "/extracted/") or rp.startswith(BASE + "/clean/")): targets.append(p)
    print(f"keep={len(keep)} delete_dirs={len(targets)} execute={execute}")
    print("df before:", df())
    if execute:
        with ThreadPoolExecutor(8) as ex: list(ex.map(lambda p: shutil.rmtree(p, ignore_errors=True), targets))
        print("df after: ", df())
    else: print("dry run: nothing deleted")
main()
