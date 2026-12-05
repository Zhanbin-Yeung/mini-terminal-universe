"""Map corpus rows (subset, task, trial_name) to the original task dir by instruction text. Run with `python -I`.
Match: instruction.md (stripped) occurs in the trajectory's first user message (exact), else after whitespace normalisation, else none.
Evaluation/fidelity helper: reads original task dirs; not used by reconstruction code."""
import csv, collections, re
import pyarrow as pa, pyarrow.parquet as pq
SUB = {"easy": "easy", "medium_shard1": "medium", "medium_shard2": "medium", "mixed": "mixed"}
cand = collections.defaultdict(list)   # (subset, task_id) -> [(archive, path, clean_dir)]
man = {(m["archive"], m["task_id"]): m for m in csv.DictReader(open("data/tasks/manifest.csv"))}
for r in csv.DictReader(open("data/tasks/inventory.csv")):
    cand[(SUB[r["archive"]], r["task_id"])].append((r["archive"], r["path"], man[(r["archive"], r["task_id"])]["clean_dir"], man[(r["archive"], r["task_id"])]["keep"]))
ws = lambda s: re.sub(r"\s+", " ", s).strip()
cache = {}
def instr(path):
    if path not in cache:
        t = open(path + "/instruction.md", errors="replace").read(); cache[path] = (t.strip(), ws(t))
    return cache[path]
T = pq.read_table("data/tasks/first_user.parquet").to_pydict()
out = collections.defaultdict(list)
for sub, dom, task, trial, fu in zip(T["subset"], T["domain"], T["task"], T["trial_name"], T["first_user"]):
    cs = cand.get((sub, task), []); fun = None; hits = []; kind = "none"
    for a in cs:
        ex, nm = instr(a[1])
        if ex and ex in fu: hits.append((a, "exact"))
    if not hits:
        fun = ws(fu)
        for a in cs:
            ex, nm = instr(a[1])
            if nm and nm in fun: hits.append((a, "normalized"))
    if len(hits) == 1: a, kind = hits[0]
    else:
        a = None; kind = "none" if not hits else "ambiguous"
    for k, v in zip(("subset", "domain", "task", "trial_name", "match", "n_candidates", "n_matching", "archive", "task_dir", "clean_dir", "keep"),
                    (sub, dom, task, trial, kind, len(cs), len(hits), a[0] if a else None, a[1] if a else None, a[2] if a else None, a[3] if a else None)):
        out[k].append(v)
pq.write_table(pa.table(out), "data/tasks/corpus_task_map.parquet", compression="zstd")
n = len(out["task"]); print("rows", n)
print(collections.Counter(out["match"]))
cnt = collections.Counter(); tasks = collections.defaultdict(set)
for s, d, t, m, k in zip(out["subset"], out["domain"], out["task"], out["match"], out["keep"]):
    if m in ("exact", "normalized"): tasks[(s, d)].add(t)
    cnt[(s, d, m)] += 1
print("confirmed UNIQUE tasks per (subset,domain) and rows:")
rows = collections.defaultdict(int)
for (s, d, m), v in cnt.items():
    if m in ("exact", "normalized"): rows[(s, d)] += v
for k in sorted(tasks): print(k, len(tasks[k]), rows[k])
print("unmatched rows by (subset,domain):", {(s, d): v for (s, d, m), v in sorted(cnt.items()) if m != "exact" and m != "normalized"})
print("mismatch/ambiguous with >1 candidates:", sum(1 for c, m in zip(out["n_candidates"], out["match"]) if c > 1 and m == "none"))
print("matched where dup-id candidates>1:", sum(1 for c, m in zip(out["n_candidates"], out["match"]) if c > 1 and m in ("exact", "normalized")), "of", sum(1 for c in out["n_candidates"] if c > 1))
print("matched but keep!=yes:", collections.Counter(k for k, m in zip(out["keep"], out["match"]) if m in ("exact", "normalized")))
