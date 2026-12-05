"""N-gram decontamination check of the SFT data against Terminal-Bench 2.1 (TU: 13-gram; NVIDIA: 14-gram).

    nice -n 19 python3 -I analysis/decontam_tb21.py --v2     # the training files (*_v2) -> runs/analysis/decontam_tb21_v2/
    nice -n 19 python3 -I analysis/decontam_tb21.py          # the first run's SFT files -> runs/analysis/decontam_tb21/

TB2.1 side: instruction.md, every text file under tests/ and solution/ of each task in the pinned copy
(vm/tb21/tb21.lock). SFT side: every message of every row of data/sft/<group>.jsonl, plus the instructions of the
Single-WS tasks behind the R1+ rows. Text is lowercased and split on whitespace into words. Assistant turns are raw
Terminus-2 JSON, where newlines inside strings are the two characters backslash-n, so each such turn is matched
twice: as stored, and as the decoded JSON string values.

--v2 (2026-11-27): groups o_v2, r1_v2, r1v_v2, r1plus_v2, s_nothink_v2; the Single-WS instructions are those of the
331 R1+ new-task rows (rerun_cc/resolve/r1plus task dirs). Method and TB copy are the same in both modes.

Output in runs/analysis/decontam_tb21/ (or _v2/): summary.json, per_task.csv, per_file.csv, flagged_rows.csv and spans.jsonl
(maximal shared word spans, longest first). Analysis code; single process, standard library only.
"""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TB = ROOT / "data/tb21/hub/terminal-bench-2-1"
OUT = ROOT / "runs/analysis/decontam_tb21"
GROUPS = ["o", "r1", "r1v", "r1_half", "r1plus", "r1_half_plus", "s_nothink", "s_think"]
GROUPS_V2 = ["o_v2", "r1_v2", "r1v_v2", "r1plus_v2", "s_nothink_v2"]
NS = (13, 14)
MAX_FILE = 5_000_000
CANARY = re.compile(r"canary guid [0-9a-f-]{36}|benchmark data should never appear in training", re.I)


def words(text: str) -> list[str]:
    return text.lower().split()


def grams(w: list[str], n: int):
    return zip(*(w[i:] for i in range(n)))


def tb_texts():
    """Yield (task, part, relative file, text). Binary and oversized files are listed in `skipped`."""
    for task in sorted(os.listdir(TB)):
        d = TB / task
        if not d.is_dir():
            continue
        files = [d / "instruction.md"] + sorted(p for s in ("tests", "solution") for p in (d / s).rglob("*"))
        for p in files:
            if p.is_symlink() or not p.is_file():
                continue
            rel = str(p.relative_to(d))
            raw = p.read_bytes() if p.stat().st_size <= MAX_FILE else None
            if raw is None or b"\0" in raw[:8192]:
                skipped.append(f"{task}/{rel}")
                continue
            part = "instruction" if rel == "instruction.md" else rel.split("/")[0]
            yield task, part, rel, raw.decode("utf-8", "replace")


def json_strings(content: str) -> str | None:
    i, j = content.find("{"), content.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(content[i:j + 1], strict=False)
    except (json.JSONDecodeError, RecursionError):
        return None
    out: list[str] = []
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            stack.extend(reversed(list(x.values())))
        elif isinstance(x, list):
            stack.extend(reversed(x))
    return "\n".join(out)


def views(role: str, content: str):
    yield role, content
    if role == "assistant":
        dec = json_strings(content)
        if dec:
            yield role + "(decoded)", dec


def match(w: list[str], index: dict, n: int):
    """Positions i where w[i:i+n] is a TB n-gram, grouped by TB task."""
    hits: dict[str, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(grams(w, n)):
        tasks = index.get(g)
        if tasks:
            for t in tasks:
                hits[t].append(i)
    return hits


def spans(w: list[str], pos: list[int], n: int):
    start = prev = pos[0]
    for p in pos[1:]:
        if p != prev + 1:
            yield " ".join(w[start:prev + n])
            start = p
        prev = p
    yield " ".join(w[start:prev + n])


skipped: list[str] = []


def main():
    global OUT, GROUPS
    import sys
    if sys.argv[1:] == ["--v2"]:
        OUT, GROUPS = ROOT / "runs/analysis/decontam_tb21_v2", GROUPS_V2
    elif sys.argv[1:]:
        raise SystemExit("usage: decontam_tb21.py [--v2]")
    OUT.mkdir(parents=True, exist_ok=True)
    index = {n: {} for n in NS}          # gram -> set of TB tasks
    parts: dict[tuple, set] = {}         # (task, 13-gram) -> parts it occurs in
    tasks, canaries = [], set()
    for task, part, rel, text in tb_texts():
        if not tasks or tasks[-1] != task:
            tasks.append(task)
        canaries.update(m.group(0).lower() for m in CANARY.finditer(text))
        w = words(text)
        for n in NS:
            for g in grams(w, n):
                index[n].setdefault(g, set()).add(task)
                if n == 13:
                    parts.setdefault((task, g), set()).add(part)
    assert len(tasks) == 89, len(tasks)

    # positive control: every TB instruction long enough must be found by the matcher
    control = 0
    for t in tasks:
        w = words("prefix words " + (TB / t / "instruction.md").read_text(errors="replace") + " suffix")
        if len(w) >= 16:
            assert t in match(w, index[13], 13), t
            control += 1

    rows_by_task = {n: collections.defaultdict(lambda: collections.Counter()) for n in NS}  # task -> file -> rows
    per_file, flagged = [], []
    span_stats: dict[tuple, dict] = {}   # (task, span) -> info
    canary_hits = []

    def check(file: str, rowid: str, texts) -> dict:
        found = {n: set() for n in NS}
        for role, content in texts:
            low = content.lower()
            if "canary" in low or "benchmark data should never" in low:
                for m in CANARY.finditer(content):
                    canary_hits.append((file, rowid, role, m.group(0).lower() in canaries))
            w = words(content)
            for n in NS:
                hits = match(w, index[n], n)
                found[n].update(hits)
                if n == 13:
                    for t, pos in hits.items():
                        for s in spans(w, pos, n):
                            sw = s.split()
                            first = tuple(sw[:13])
                            info = span_stats.setdefault((t, s), {
                                "task": t, "words": len(sw), "tasks_sharing_first_gram": len(index[13][first]),
                                "tb_parts": sorted(parts.get((t, first), [])), "roles": set(), "rows": set(), "span": s})
                            info["roles"].add(role)
                            info["rows"].add((file, rowid))
        return found

    new_tasks: dict[str, str] = {}
    for group in GROUPS:
        path = ROOT / f"data/sft/{group}.jsonl"
        sha = hashlib.sha256()
        n_rows, n_flag = 0, collections.Counter()
        with path.open("rb") as f:
            for i, line in enumerate(f):
                sha.update(line)
                r = json.loads(line)
                n_rows += 1
                new = bool(r.get("r1plus_new_task"))
                if new:
                    new_tasks.setdefault(r["source"], r["seed"])
                rowid = f"{i}:{r['seed']}" + (":new" if new else "")
                found = check(group, rowid, (v for m in r["messages"] for v in views(m["role"], m.get("content") or "")))
                for n in NS:
                    n_flag[n] += bool(found[n])
                    for t in found[n]:
                        rows_by_task[n][t][group] += 1
                if found[13]:
                    flagged.append([group, i, r["seed"], int(new), len(found[13]), " ".join(sorted(found[13])),
                                    " ".join(sorted(found[14]))])
        per_file.append({"file": group, "rows": n_rows, "flagged_13": n_flag[13], "flagged_14": n_flag[14],
                         "sha256": sha.hexdigest()})
        print(group, n_rows, "rows; flagged 13/14:", n_flag[13], n_flag[14], flush=True)

    # instructions of the Single-WS tasks behind the R1+ rows (from each trial's task directory)
    missing, n_flag = [], collections.Counter()
    for source, seed in sorted(new_tasks.items()):
        try:
            res = json.loads((ROOT / source / "result.json").read_text())
            tdir = Path(res["config"]["task"]["path"])
            text = ((tdir if tdir.is_absolute() else ROOT / tdir) / "instruction.md").read_text()
        except (OSError, KeyError):
            missing.append(source)
            continue
        found = check("single_ws_instructions", seed, [("instruction", text)])
        for n in NS:
            n_flag[n] += bool(found[n])
            for t in found[n]:
                rows_by_task[n][t]["single_ws_instructions"] += 1
    per_file.append({"file": "single_ws_instructions", "rows": len(new_tasks) - len(missing),
                     "flagged_13": n_flag[13], "flagged_14": n_flag[14], "sha256": ""})

    files = GROUPS + ["single_ws_instructions"]
    with (OUT / "per_task.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tb_task"] + [f"rows13_{g}" for g in files] + ["rows13_total", "rows14_total"])
        for t in tasks:
            c13, c14 = rows_by_task[13].get(t, {}), rows_by_task[14].get(t, {})
            w.writerow([t] + [c13.get(g, 0) for g in files] + [sum(c13.values()), sum(c14.values())])
    with (OUT / "per_file.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, per_file[0].keys())
        w.writeheader()
        w.writerows(per_file)
    with (OUT / "flagged_rows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "line", "seed", "r1plus_new_task", "n_tb_tasks_13", "tb_tasks_13", "tb_tasks_14"])
        w.writerows(flagged)
    with (OUT / "spans.jsonl").open("w") as f:
        for info in sorted(span_stats.values(), key=lambda x: (-x["words"], x["task"])):
            rows = sorted(info.pop("rows"))
            info["roles"] = sorted(info["roles"])
            info.update(n_rows=len(rows), n_seeds=len({r.split(":")[1] if ":" in r else r for _, r in rows}),
                        files=sorted({g for g, _ in rows}), example_rows=rows[:5])
            f.write(json.dumps(info, ensure_ascii=False) + "\n")
    summary = {"tb_tasks": len(tasks), "tb_13grams": len(index[13]), "tb_14grams": len(index[14]),
               "tb_files_skipped_binary_or_large": skipped, "positive_control_instructions_found": control,
               "tb_canary_strings": len(canaries), "sft_canary_hits": canary_hits,
               "single_ws_missing": missing, "per_file": per_file,
               "tb_tasks_hit_13": sorted(rows_by_task[13]), "tb_tasks_hit_14": sorted(rows_by_task[14]),
               "distinct_spans": len(span_stats)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_file", "tb_files_skipped_binary_or_large")}, indent=1))
    print("skipped TB files:", len(skipped))


if __name__ == "__main__":
    main()
