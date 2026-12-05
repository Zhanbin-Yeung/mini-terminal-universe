"""Write kept tasks (manifest keep=yes) to data/tasks/clean/<archive>__<task_id>/. Run with `python -I`.
- environment/files, tests, solution, instruction.md are hardlinked from extracted/ (same filesystem; never edit in place).
- task.toml: docker_image line removed.
- Dockerfile: if the normalized hash equals a domain template -> FROM mtu-base-<domain>:v1 / WORKDIR /app / COPY files/ /app/;
  otherwise the original Dockerfile is kept and the task is listed in data/tasks/clean_outliers.txt.
Usage: python -I vm/taskprep/make_clean.py [--only CLEAN_DIR_LIST]
Reads only the extracted task dirs; no reconstruction code is involved."""
import csv, os, re, shutil, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inventory as inv
DOMAINS = ["data_processing", "data_querying", "data_science", "debugging", "dependency_management",
           "file_operations", "scientific_computing", "security", "software_engineering"]
# normalized Dockerfile hash (inventory.csv) of each domain template -> base image domain
TPL = {"6be23e1581bf": "data_processing", "8278b5e94b14": "data_querying", "b97007edfb2b": "data_science",
       "8cab9c2afd9f": "debugging", "5127c0ef589d": "dependency_management", "e00afb83eaac": "file_operations",
       "3fed5a9c79a4": "scientific_computing", "fa29791683a8": "security", "b82e73934e4f": "software_engineering"}
OUT = "data/tasks/clean"
def link_tree(src, dst):
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src); tgt = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(tgt, exist_ok=True)
        for f in files:
            s = os.path.join(root, f)
            if os.path.islink(s): continue          # untrusted: never follow/copy symlinks
            try: os.link(s, os.path.join(tgt, f))
            except OSError: shutil.copy2(s, os.path.join(tgt, f))
def one(r):
    path, cdir, h = r["path"], r["clean_dir"], r["dockerfile_hash"]
    dst = os.path.join(OUT, cdir)
    if os.path.exists(dst): shutil.rmtree(dst)
    os.makedirs(dst + "/environment")
    shutil.copy2(path + "/instruction.md", dst + "/instruction.md")
    toml = [l for l in open(path + "/task.toml").read().splitlines() if not re.match(r"\s*docker_image\s*=", l)]
    open(dst + "/task.toml", "w").write("\n".join(toml) + "\n")
    for sub in ("tests", "solution"):
        if os.path.isdir(f"{path}/{sub}"): link_tree(f"{path}/{sub}", f"{dst}/{sub}")
    if os.path.isdir(path + "/environment/files"): link_tree(path + "/environment/files", dst + "/environment/files")
    else: os.makedirs(dst + "/environment/files")
    os.makedirs(dst + "/environment/files", exist_ok=True)
    if h in TPL:
        open(dst + "/environment/Dockerfile", "w").write(f"FROM mtu-base-{TPL[h]}:v1\nWORKDIR /app\nCOPY files/ /app/\n")
        return cdir, TPL[h]
    shutil.copy2(path + "/environment/Dockerfile", dst + "/environment/Dockerfile")
    return cdir, None
if __name__ == "__main__":
    man = {(m["archive"], m["task_id"]): m for m in csv.DictReader(open("data/tasks/manifest.csv"))}
    rows = [{**r, "clean_dir": man[(r["archive"], r["task_id"])]["clean_dir"]} for r in csv.DictReader(open("data/tasks/inventory.csv"))
            if man[(r["archive"], r["task_id"])]["keep"] == "yes"]
    only = "--only" in sys.argv   # --only FILE: just these clean_dirs; existing clean dirs are left alone
    if only:
        want = {l.strip() for l in open(sys.argv[sys.argv.index("--only") + 1]) if l.strip()}
        missing = want - {r["clean_dir"] for r in rows}
        if missing: sys.exit(f"not keep=yes in manifest: {sorted(missing)[:5]}")
        rows = [r for r in rows if r["clean_dir"] in want and not os.path.exists(os.path.join(OUT, r["clean_dir"]))]
    elif len(sys.argv) > 1: rows = rows[: int(sys.argv[1])]
    os.makedirs(OUT, exist_ok=True); out = []
    with Pool(3) as p:
        for cdir, base in p.imap(one, rows, chunksize=100): 
            if base is None: out.append(cdir)
    if only and out: sys.exit(f"unexpected outliers: {out[:5]}")
    if not only: open("data/tasks/clean_outliers.txt", "w").write("\n".join(out) + ("\n" if out else ""))
    print(len(rows), "written;", len(out), "outliers")
