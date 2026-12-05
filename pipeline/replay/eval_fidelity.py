"""Fidelity of replayed E0 against the original task environments.

This is analysis code: it is the only part of pipeline/replay that reads the
original NVIDIA task directories, and the replay package never imports it.

    python -m pipeline.replay.eval_fidelity \
        --records runs/replay/sample_e0.jsonl \
        --tasks data/samples/tasks_mixed_file_operations/file_operations \
        --out runs/replay/fidelity

Mapping: the corpus `task` column (e.g. file_operations_task_0078) is the
task directory name; each Dockerfile does `COPY files/ /app/`, so
environment/files/<rel> is /app/<rel> in the container.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict


def load_original(task_dir: str) -> tuple[dict[str, bytes], set[str], str | None]:
    """Return ({abs container path: bytes}, {dirs}, copy target) for one task."""
    env = os.path.join(task_dir, "environment")
    files_dir = os.path.join(env, "files")
    target = None
    try:
        with open(os.path.join(env, "Dockerfile")) as f:
            for line in f:
                m = re.match(r"^\s*COPY\s+files/?\s+(\S+)", line)
                if m:
                    target = m.group(1).rstrip("/") or "/"
    except FileNotFoundError:
        pass
    root = target or "/app"
    files, dirs = {}, set()
    if os.path.isdir(files_dir):
        for d, sub, names in os.walk(files_dir):
            rel_d = os.path.relpath(d, files_dir)
            if rel_d != ".":
                dirs.add(root + "/" + rel_d.replace(os.sep, "/"))
            for n in names:
                full = os.path.join(d, n)
                if os.path.islink(full) or not os.path.isfile(full):
                    continue
                rel = os.path.relpath(full, files_dir).replace(os.sep, "/")
                with open(full, "rb") as f:
                    files[root + "/" + rel] = f.read()
    return files, dirs, target


def _decode(b: bytes) -> str | None:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _mismatch_kind(got: str, want: str) -> str:
    if got == want:
        return "exact"
    if got.rstrip("\n") == want.rstrip("\n"):
        return "trailing_newline"
    exp = "\n".join(l.expandtabs(8).rstrip() for l in want.split("\n"))
    if "\t" in want and "\n".join(l.rstrip() for l in got.split("\n")) == exp:
        return "tabs_rendered_as_spaces"
    if "\n".join(l.rstrip() for l in got.split("\n")) == "\n".join(l.rstrip() for l in want.split("\n")):
        return "trailing_whitespace_trimmed"
    if "\r" in want and got == want.replace("\r\n", "\n").replace("\r", ""):
        return "carriage_returns"
    if got.replace("\n", "") == want.replace("\n", ""):
        return "line_breaks_differ(wrap)"
    if want.startswith(got):
        return "prefix_only"
    return "other"


def _ws_norm(x: str) -> str:
    return "\n".join(l.expandtabs(8).rstrip() for l in x.split("\n")).rstrip("\n")


def _partial_consistent(e: dict, want: str) -> bool:
    got = e["content"] or ""
    kind = e.get("partial_kind")
    if kind == "prefix":
        return want.startswith(got)
    if kind == "suffix":
        return want.endswith(got)
    if kind == "range":
        start = (e.get("start_line") or 1) - 1
        lines = want.split("\n")
        return "\n".join(lines[start:]).startswith(got.rstrip("\n"))
    if kind == "gapped":
        head = got.split("\n[... output limited", 1)[0]
        return want.startswith(head.rstrip("\n")[: max(0, len(head) - 200)])
    return False


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def load_first_messages(corpus: str) -> dict[str, str]:
    """trial_name -> whitespace-normalized first user message (for instruction matching)."""
    import pyarrow.parquet as pq

    out = {}
    for row in pq.read_table(corpus, columns=["trial_name", "conversations"]).to_pylist():
        conv = row["conversations"]
        out[row["trial_name"]] = _norm_ws(conv[0]["content"]) if conv else ""
    return out


def resolve_task_dir(task: str, roots: list[str], first_message: str | None) -> tuple[str | None, str]:
    """Pick <root>/<task>. Task ids can repeat across shards with different content, so when a
    first message is given the directory's instruction.md must appear in it."""
    cands = [os.path.join(r, task) for r in roots if os.path.isdir(os.path.join(r, task))]
    if not cands:
        return None, "missing_task_dir"
    if first_message is None:
        return cands[0], "ok"
    for c in cands:
        try:
            with open(os.path.join(c, "instruction.md"), encoding="utf-8", errors="replace") as f:
                if _norm_ws(f.read()) in first_message:
                    return c, "ok"
        except FileNotFoundError:
            continue
    return None, "no_instruction_match"


def evaluate(records_path: str, tasks_dir: str | list[str], seed: int = 0,
             first_messages: dict[str, str] | None = None) -> dict:
    rnd = random.Random(seed)
    agg = Counter()
    per_task = []
    cats = defaultdict(list)       # failure category -> examples
    mismatch = Counter()
    spurious_kind = Counter()
    missing_kind = Counter()
    full_by_method = defaultdict(Counter)
    origin_counts = Counter()
    seed_pass = seed_pass_e0 = 0
    n = 0
    mismatch_rows: list[str] = []
    for line in open(records_path):
        rec = json.loads(line)
        n += 1
        task = rec.get("task")
        roots = [tasks_dir] if isinstance(tasks_dir, str) else list(tasks_dir)
        fm = first_messages.get(rec.get("trial_name")) if first_messages is not None else None
        tdir, why = resolve_task_dir(task, roots, fm) if task else (None, "missing_task_dir")
        if tdir is None:
            agg[why] += 1
            continue
        orig, orig_dirs, target = load_original(tdir)
        if target is None:
            agg["no_copy_line"] += 1
        ws = rec.get("workspace_root") or "/app"
        e0 = {e["path"]: e for e in rec["e0"] if e["scope"] == "workspace"}
        excluded = {x["path"]: x for x in rec.get("excluded_observed", [])}
        # A trial that ran in some other task's container shares (almost) no paths with this
        # task's environment; comparing it would count the whole E0 as spurious.
        overlap = len(set(e0) & set(orig))
        if len(e0) >= 3 and overlap == 0 and orig:
            agg["env_mismatch_rows"] += 1
            mismatch_rows.append(task)
            continue
        agg["orig_files"] += len(orig)
        agg["e0_files"] += len(e0)
        rec_paths = set(e0) & set(orig)
        agg["recovered_paths"] += len(rec_paths)
        per_task.append({"task": task, "orig": len(orig), "e0": len(e0), "recovered": len(rec_paths)})
        if rec["final_workspace"]["passes_seed_filter"]:
            seed_pass += 1
        es = rec["e0_stats"]
        if es["n_files"] >= 5 and es["n_lines"] >= 100:
            seed_pass_e0 += 1
        for p in rec_paths:
            e = e0[p]
            want = _decode(orig[p])
            comp = e["completeness"]
            agg[f"recovered_{comp}"] += 1
            origin_counts[(e["origin"], comp)] += 1
            if want is None:
                agg["recovered_binary_original"] += 1
                if comp != "path_only":
                    agg["binary_original_with_text_content"] += 1
                    cats["binary_original_with_text_content"].append((task, p, e["provenance"]["command"][:120]))
                continue
            agg["recovered_text_original"] += 1
            if comp == "full":
                k = _mismatch_kind(e["content"], want)
                mismatch[k] += 1
                agg[f"full_{e.get('exact') or 'na'}_{'ok' if k == 'exact' else 'wrong'}"] += 1
                agg["full_ws_exact"] += _ws_norm(e["content"]) == _ws_norm(want)
                full_by_method[e["provenance"]["method"].split(":")[0]][k == "exact"] += 1
                if k == "exact":
                    agg["full_exact"] += 1
                else:
                    agg["full_wrong"] += 1
                    cats["full_but_wrong:" + k].append((task, p, e["provenance"]["method"],
                                                        e["provenance"]["command"][:120], e["flags"]))
            elif comp == "partial" and e.get("partial_kind") == "lossy":
                norm = lambda x: "\n".join(l.expandtabs(8).rstrip() for l in x.replace(" \n", "\n").split("\n"))
                if e["content"] == want:
                    agg["lossy_actually_exact"] += 1
                    cats["lossy_actually_exact"].append((task, p, e["provenance"]["method"], e["flags"]))
                elif norm(e["content"]).replace("\n", " ") == norm(want).replace("\n", " "):
                    agg["lossy_whitespace_only"] += 1
                else:
                    agg["lossy_other"] += 1
                    cats["lossy_other"].append((task, p, e["provenance"]["method"], e["flags"]))
            elif comp == "partial":
                if e["content"] == want:
                    agg["partial_actually_exact"] += 1
                    cats["partial_actually_exact:" + (e.get("partial_kind") or "?")].append(
                        (task, p, e["provenance"]["method"], e["flags"]))
                elif _partial_consistent(e, want):
                    agg["partial_consistent"] += 1
                else:
                    agg["partial_inconsistent"] += 1
                    cats["partial_inconsistent:" + (e.get("partial_kind") or "?")].append(
                        (task, p, e["provenance"]["method"], e["flags"]))
            else:
                agg["path_only_text"] += 1
        for p in set(e0) - set(orig):
            e = e0[p]
            if p in orig_dirs:
                k = "directory_listed_as_file"
            elif os.path.basename(p) == ".gitkeep":
                k = "base_image_.gitkeep"
            else:
                k = f"origin={e['origin']}/{e['origin_reason'] or '-'}".split(":")[0]
            spurious_kind[k] += 1
            agg["spurious"] += 1
            cats["spurious:" + k].append((task, p, e["provenance"]["method"], e["provenance"]["command"][:120]))
        for x in rec.get("excluded_observed", []):
            if x["path"].startswith(ws.rstrip("/") + "/"):
                agg["excluded_ws"] += 1
                agg["excluded_ws_wrong"] += x["path"] in orig and x["path"] not in e0
        for p, e in e0.items():
            if e["origin"] == "uncertain":
                agg["uncertain"] += 1
                agg["uncertain_in_orig"] += p in orig or os.path.basename(p) == ".gitkeep"
        agg["text_originals"] += sum(1 for b in orig.values() if _decode(b) is not None)
        for p in set(orig) - set(e0):
            if p in excluded:
                k = "observed_but_excluded:" + excluded[p]["origin"] + ":" + excluded[p]["reason"].split(":")[0]
                cats["wrongly_excluded:" + excluded[p]["reason"].split(":")[0]].append(
                    (task, p, excluded[p]["reason"][:120]))
            else:
                k = "never_observed"
            missing_kind[k] += 1
    a = agg
    summary = {
        "trajectories": n,
        "orig_files": a["orig_files"],
        "e0_workspace_files": a["e0_files"],
        "path_recall": a["recovered_paths"] / max(1, a["orig_files"]),
        "path_precision": a["recovered_paths"] / max(1, a["e0_files"]),
        "spurious_files": a["spurious"],
        "spurious_excl_base_image": a["spurious"] - spurious_kind["base_image_.gitkeep"],
        "path_precision_excl_base_image": a["recovered_paths"] / max(1, a["e0_files"] - spurious_kind["base_image_.gitkeep"]),
        "exact_content_recall_of_all_text_originals": a["full_exact"] / max(1, a["text_originals"]),
        "text_originals": a["text_originals"],
        "lossy_partials": {"whitespace_or_wrap_only": a["lossy_whitespace_only"], "actually_exact": a["lossy_actually_exact"],
                           "other": a["lossy_other"]},
        "excluded_observed_in_workspace": a["excluded_ws"],
        "excluded_but_original_and_missing": a["excluded_ws_wrong"],
        "uncertain_entries": a["uncertain"],
        "uncertain_entries_truly_preexisting": a["uncertain_in_orig"],
        "spurious_rate_of_e0": a["spurious"] / max(1, a["e0_files"]),
        "recovered_by_completeness": {k: a[f"recovered_{k}"] for k in ("full", "partial", "path_only")},
        "recovered_text_originals": a["recovered_text_original"],
        "recovered_binary_originals": a["recovered_binary_original"],
        "exact_match_rate_of_recovered_text": a["full_exact"] / max(1, a["recovered_text_original"]),
        "full_label_precision": a["full_exact"] / max(1, a["full_exact"] + a["full_wrong"]),
        "full_precision_whitespace_normalized": a["full_ws_exact"] / max(1, a["full_exact"] + a["full_wrong"]),
        "full_verified": {"exact": a["full_verified_ok"], "wrong": a["full_verified_wrong"]},
        "full_unverified": {"exact": a["full_unverified_ok"], "wrong": a["full_unverified_wrong"]},
        "full_exact": a["full_exact"],
        "full_wrong": a["full_wrong"],
        "partial_rate_of_recovered_text": (a["partial_consistent"] + a["partial_inconsistent"] + a["partial_actually_exact"]
                                           + a["lossy_whitespace_only"] + a["lossy_actually_exact"] + a["lossy_other"])
        / max(1, a["recovered_text_original"]),
        "partial_consistent": a["partial_consistent"],
        "partial_inconsistent": a["partial_inconsistent"],
        "partial_actually_exact": a["partial_actually_exact"],
        "path_only_text": a["path_only_text"],
        "binary_original_with_text_content": a["binary_original_with_text_content"],
        "seed_filter_pass_rate_final": seed_pass / max(1, n),
        "seed_filter_pass_rate_e0": seed_pass_e0 / max(1, n),
        "full_mismatch_kinds": dict(mismatch),
        "spurious_kinds": dict(spurious_kind.most_common()),
        "missing_kinds": dict(missing_kind.most_common()),
        "full_exact_by_method": {m: {"exact": c[True], "wrong": c[False]} for m, c in full_by_method.items()},
        "origin_x_completeness": {f"{o}/{c}": v for (o, c), v in origin_counts.items()},
        "other_counts": {k: v for k, v in a.items() if k in ("missing_task_dir", "no_copy_line",
                                                              "no_instruction_match", "env_mismatch_rows")},
        "env_mismatch_tasks": mismatch_rows[:50],
    }
    examples = {k: rnd.sample(v, min(5, len(v))) for k, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))}
    counts = {k: len(v) for k, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))}
    return {"summary": summary, "failure_counts": counts, "failure_examples": examples}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--tasks", required=True, action="append",
                    help="directory holding <task>/environment/files; repeat for several shards")
    ap.add_argument("--corpus", help="corpus parquet; if given, the task dir whose instruction.md appears "
                                     "in the first user message is used, and rows with no match are skipped")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args(argv)
    fm = load_first_messages(args.corpus) if args.corpus else None
    res = evaluate(args.records, args.tasks, first_messages=fm)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["failure_counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
