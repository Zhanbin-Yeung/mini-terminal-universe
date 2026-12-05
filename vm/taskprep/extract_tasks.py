"""Re-extract selected task dirs from data/tasks/raw into their original places under data/tasks/extracted/.
Usage: python -I vm/taskprep/extract_tasks.py CLEAN_DIR_LIST   (one clean_dir per line)
Only regular files and directories under the wanted task prefixes are written (no links, no '..', no absolute paths).
Each re-extracted task is checked against data/tasks/task_hashes.csv (instruction, tests, environment files)."""
import collections, csv, os, sys, tarfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dup_report
EX = "data/tasks/extracted"
def tarball(archive, domain):
    return f"data/tasks/raw/skill_based/mixed/{domain}.tar.gz" if archive == "mixed" else f"data/tasks/raw/skill_based/{archive}.tar.gz"
want = {l.strip() for l in open(sys.argv[1]) if l.strip()}
man = {m["clean_dir"]: m for m in csv.DictReader(open("data/tasks/manifest.csv"))}
inv = {(r["archive"], r["task_id"]): r for r in csv.DictReader(open("data/tasks/inventory.csv"))}
rows = [inv[(man[c]["archive"], man[c]["task_id"])] for c in sorted(want)]
groups = collections.defaultdict(dict)   # tarball -> {member prefix: destination root}
for r in rows:
    if os.path.isdir(r["path"]): continue
    top = os.path.relpath(r["path"], EX).split(os.sep)
    groups[tarball(r["archive"], r["domain"])]["/".join(top[1:])] = os.path.join(EX, top[0])
for tb, prefixes in sorted(groups.items()):
    n = 0
    with tarfile.open(tb, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            parts = name.rstrip("/").split("/")
            pre = "/".join(parts[:3] if parts[0].startswith(("easy_", "medium_")) else parts[:2])
            if pre not in prefixes or not (m.isfile() or m.isdir()) or name.startswith("/") or ".." in parts: continue
            m.name = name
            tf.extract(m, prefixes[pre], filter="data"); n += 1
    print(f"{tb}: {len(prefixes)} tasks, {n} members", flush=True)
hashes = {(h["archive"], h["task_id"]): h for h in csv.DictReader(open("data/tasks/task_hashes.csv"))}
bad = []
for r in rows:
    h = hashes[(r["archive"], r["task_id"])]
    if not os.path.isdir(r["path"]): bad.append((r["path"], "missing")); continue
    got = dict(zip(["archive", "subset", "domain", "task_id", "instr", "instr_norm", "tests", "files", "dockerfile"], dup_report.row(r)))
    diff = [k for k in ("instr", "tests", "files") if got[k] != h[k]]
    if diff: bad.append((r["path"], diff))
print(f"requested {len(rows)}; verified {len(rows) - len(bad)}; bad {len(bad)}", bad[:5])
sys.exit(bool(bad))
