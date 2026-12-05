"""C5: blind audit of 100 verified Single-WS tasks of the pipeline run (registered: analysis plan amendment
2026-11-30 "C5"). Output: runs/analysis/c5_v2/.

    nice -n 19 python3 -I analysis/task_audit.py draw        # sample.txt (+ sha256), before any review
    nice -n 19 python3 -I analysis/task_audit.py pack        # audit_pack/c5_NNN/ under shuffled ids; audit_key.json kept outside
    nice -n 19 python3 -I analysis/task_audit.py summarize   # after all verdicts + adjudication: audit.csv, summary.json

Population: the 456 seeds with m3 == "verified" in runs/pipeline/rerun_cc/final_results.jsonl.
Sample: the 100 keys with the smallest sha256(key + "mtu-c5-v2") hex digest. No other selection.
Pack (per task): query.txt (the task's instruction.md as the teacher saw it), test_outputs.py, setup.sh, app/
(extracted completed /app, files <= 200 kB) and app_listing.txt. Nothing else: no key, domain, teacher outcome or
original NVIDIA task. The map c5_NNN -> key is in audit_key.json, outside audit_pack/.
Rubric: five criteria, each pass / fail / unclear: grounded, solvable, consistent (no hidden requirements), strict (an
obviously wrong or partial solution fails), no_leak. Adjudication rule: answers spelled out in the instruction count
under strict; no_leak is about the environment only. Primary: good share (all five pass, unclear = fail) with a
Wilson CI.
Verdicts: verdicts/verdicts_c5_*.json (reviewers), adjudication.json ({"c5_NNN": {"<criterion>": "pass|fail|unclear",
"why": ...}}, the adjudicator's final call on every non-good task and a random 10 good ones), which overrides the
reviewers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RC = ROOT / "runs/pipeline/rerun_cc"
OUT = ROOT / "runs/analysis/c5_v2"
PACK = OUT / "audit_pack"
SALT = "mtu-c5-v2"
N = 100
SHUFFLE_SEED = 20261130
ADJ_GOOD_SEED = 20261201
CRIT = ["grounded", "solvable", "consistent", "strict", "no_leak"]


def wilson(x, n, z=1.96):
    if not n:
        return None
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def results() -> dict:
    return {r["key"]: r for r in map(json.loads, open(RC / "final_results.jsonl"))}


def population() -> list:
    ver = sorted(k for k, r in results().items() if r.get("m3") == "verified")
    assert len(ver) == 456, len(ver)
    return ver


def draw():
    OUT.mkdir(parents=True, exist_ok=True)
    pop = population()
    h = {k: hashlib.sha256((k + SALT).encode()).hexdigest() for k in pop}
    sample = sorted(sorted(pop, key=h.get)[:N])
    txt = "".join(k + "\n" for k in sample)
    (OUT / "sample.txt").write_text(txt)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    pop_txt = "".join(k + "\n" for k in pop)
    (OUT / "sample.json").write_text(json.dumps({
        "rule": f"the {N} keys with the smallest sha256(key + {SALT!r}) hex digest, over the 456 m3 == 'verified' keys",
        "population_sha256": hashlib.sha256(pop_txt.encode()).hexdigest(), "sample_sha256": sha,
        "sample_file": "sample.txt (sorted keys, one per line, trailing newline)"}, indent=1))
    print("sample", len(sample), "sha256", sha)


def task_dir(key: str) -> Path:
    t = "t-" + key.replace("__", "-")
    ds = RC / "resolve/r1plus/datasets" / t / key
    assert ds.is_dir(), ds
    return ds


def pack():
    sample = (OUT / "sample.txt").read_text().split()
    assert len(sample) == N
    ids = sample[:]
    random.Random(SHUFFLE_SEED).shuffle(ids)
    if PACK.exists():
        shutil.rmtree(PACK)
    keymap = {}
    for i, k in enumerate(ids, 1):
        cid = f"c5_{i:03d}"
        d = PACK / cid
        (d / "app").mkdir(parents=True)
        sd, ds = RC / "seeds" / k, task_dir(k)
        q = (ds / "instruction.md").read_text()
        chosen = json.loads((sd / "single_ws.json").read_text())["chosen"]
        assert q.strip() == chosen.strip(), k
        t = (ds / "tests/test_outputs.py").read_text()
        assert t == (sd / "test_outputs.py").read_text(), k
        (d / "query.txt").write_text(q)
        (d / "test_outputs.py").write_text(t)
        (d / "setup.sh").write_text((sd / "setup.sh").read_text() if (sd / "setup.sh").exists() else "")
        with tarfile.open(sd / "app.tar") as tf:
            mem = [m for m in tf.getmembers() if m.isfile() and ".." not in m.name and not m.name.startswith("/")]
            (d / "app_listing.txt").write_text("\n".join(f"{m.size:>9}  {m.name}" for m in mem))
            for m in mem:
                if m.size <= 200_000:
                    tf.extract(m, d, filter="data")
        keymap[cid] = k
    (PACK / "README.md").write_text(
        "# C5 blind audit pack\n\nOne directory per sampled verified re-run Single-WS task, under a shuffled id (c5_NNN).\n"
        "query.txt = the task instruction; test_outputs.py = the grading suite (run with cwd /app); setup.sh = install\n"
        "commands; app/ = the initial /app (files <= 200 kB; app_listing.txt lists all files).\n")
    (OUT / "audit_key.json").write_text(json.dumps({"shuffle_seed": SHUFFLE_SEED, "map": keymap}, indent=1))
    print("packed", len(keymap))


def summarize():
    keymap = json.loads((OUT / "audit_key.json").read_text())["map"]
    V = {}
    for p in sorted((OUT / "verdicts").glob("verdicts_c5_*.json")):
        for v in json.loads(p.read_text()):
            V[v["dir"]] = v | {"file": p.name}
    assert set(V) == set(keymap), (len(V), sorted(set(keymap) - set(V))[:5])
    A = json.loads((OUT / "adjudication.json").read_text())
    R = results()
    train = set((ROOT / "data/sets/train_seeds_v2.txt").read_text().split())
    rows = []
    for cid in sorted(keymap):
        k, v, a = keymap[cid], V[cid], A.get(cid, {})
        r = {"id": cid, "key": k, "domain": k.split("_task_")[0], "reviewer_file": v["file"], "n_tests": v.get("n_tests"),
             "summary": v.get("summary", "")}
        for c in CRIT:
            r[f"{c}_reviewer"] = v[c]["v"]
            r[c] = a.get(c, v[c]["v"])
        r["adjudicated"] = cid in A
        r["adj_changed"] = any(r[c] != r[f"{c}_reviewer"] for c in CRIT)
        r["adj_note"] = a.get("why", "")
        r["good"] = all(r[c] == "pass" for c in CRIT)
        r["good_lenient"] = all(r[c] in ("pass", "unclear") for c in CRIT)
        r["good_reviewer"] = all(r[f"{c}_reviewer"] == "pass" for c in CRIT)
        rew = (R[k].get("r1plus") or {}).get("reward")
        r["teacher_reward"] = rew
        r["in_train"] = k in train
        r["in_r1plus_v2"] = k in train and rew == 1.0
        r["note"] = v.get("overall_note", "")
        rows.append(r)
    with open(OUT / "audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def share(rs, col="good"):
        x, n = sum(r[col] for r in rs), len(rs)
        return {"x": x, "n": n, "pct": round(100 * x / n, 1) if n else None, "wilson95": wilson(x, n)}
    sub = [r for r in rows if r["in_r1plus_v2"]]
    tp = [r for r in rows if r["teacher_reward"] == 1.0]
    tf_ = [r for r in rows if r["teacher_reward"] != 1.0]
    res = {"n": len(rows), "primary_good": share(rows), "lenient_good": share(rows, "good_lenient"),
           "reviewer_only_good": share(rows, "good_reviewer"),
           "per_criterion": {c: {**dict(Counter(r[c] for r in rows)), "pass_wilson95": wilson(sum(r[c] == "pass" for r in rows), len(rows))}
                             for c in CRIT},
           "subset_r1plus_v2": share(sub), "subset_r1plus_v2_lenient": share(sub, "good_lenient"),
           "teacher_passed": share(tp), "teacher_failed": share(tf_),
           "teacher_pass_among_good": share([r for r in rows if r["good"]], "in_r1plus_v2") | {"note": "teacher pass AND in train"},
           "teacher_reward_1_among_good": sum(r["teacher_reward"] == 1.0 for r in rows if r["good"]),
           "teacher_reward_1_among_not_good": sum(r["teacher_reward"] == 1.0 for r in rows if not r["good"]),
           "not_good_failing_criteria": dict(Counter(c for r in rows if not r["good"] for c in CRIT if r[c] != "pass")),
           "adjudicated": sum(r["adjudicated"] for r in rows), "adjudication_changed": sum(r["adj_changed"] for r in rows),
           "by_reviewer_file": {f: share([r for r in rows if r["reviewer_file"] == f]) for f in sorted({r["reviewer_file"] for r in rows})},
           "by_domain": {d: share([r for r in rows if r["domain"] == d]) for d in sorted({r["domain"] for r in rows})}}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def adj_good_sample():
    """The random 10 reviewer-good tasks to re-check (fixed seed; run once all verdicts exist)."""
    V = {}
    for p in sorted((OUT / "verdicts").glob("verdicts_c5_*.json")):
        for v in json.loads(p.read_text()):
            V[v["dir"]] = v
    good = sorted(d for d, v in V.items() if all(v[c]["v"] == "pass" for c in CRIT))
    print(json.dumps(sorted(random.Random(ADJ_GOOD_SEED).sample(good, min(10, len(good))))))


if __name__ == "__main__":
    {"draw": draw, "pack": pack, "summarize": summarize, "adj_good": adj_good_sample}[sys.argv[1]]()
