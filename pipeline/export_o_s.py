"""Export the O and S training sets (data/sft/o_v2.jsonl, s_nothink_v2.jsonl) for a given sufficient-seed list.

Row format and rules: pipeline/sft_format.py.
  O : Harbor result.json -> agent_result.metadata.all_messages (raw), counted trial = earliest finished,
      non-cancelled, non-balance trial with an assistant turn; no reward filtering.
  S : data/seed_rows/trajectories{,_topup}.parquet `conversations`, leading <think>...</think> stripped from assistant turns.
  Both: harness-rejected assistant turns get "train": false (masked), truncation at the last complete assistant turn
  so every row is <= MAX_TOKENS (40,959), render check against the expected format.
One row per seed, the SAME seed set in both files: a seed is exported only if it has a counted O trial, an S
trajectory, and its first assistant turn fits in both groups; every other seed is listed in the meta with its reason.

O trials are looked up under the --o-jobs roots, in the order given (the first run's O jobs first, then the later
re-solves of pipeline/resolve_o.py). If a seed has counted trials under more than one root, the first root wins and the seed is listed in the
meta under "o_multiple_roots".

Usage (VM, CPU only):
    HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 \
        --with jinja2 --with pyarrow --with huggingface_hub python -I pipeline/export_o_s.py \
        --seeds <file: one seed key per line, or a JSON list> --o-jobs <job glob> [<job glob> ...]
  as run (stats_v2.json): --seeds data/sets/train_seeds_v2.txt --o-jobs 'runs/pipeline/main_c*/jobs/o'
        runs/pipeline/val_o_excluded/jobs/o 'runs/pipeline/o_topup/c*/jobs/o'
Outputs: data/sft/{o_v2,s_nothink_v2}.jsonl, their .meta.json, and data/sft/stats_v2.json. Nothing else is written.
"""
import argparse
import csv
import glob
import hashlib
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pipeline.sft_format as E  # noqa: E402

SUFFIX = "_v2"
# S trajectories (DeepSeek-V3.2, think on): the original 1,700 seed rows, then the top-up seeds (pipeline/select_topup.py)
S_PARQUETS = ("data/seed_rows/trajectories.parquet", "data/seed_rows/trajectories_topup.parquet")


def read_seeds(p: Path) -> list[str]:
    txt = p.read_text().strip()
    seeds = json.loads(txt) if txt.startswith("[") else [l.split()[0] for l in txt.splitlines() if l.strip()]
    if len(set(seeds)) != len(seeds):
        sys.exit("FATAL: duplicate seeds in the seed list")
    return seeds


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--o-jobs", nargs="+", required=True, help="O job dirs (globs allowed), in priority order")
    ap.add_argument("--out", default=str(ROOT / "data/sft"))
    ap.add_argument("--suffix", default=SUFFIX, help="file and group suffix (default _v2)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    SUFFIX = a.suffix
    out = Path(a.out)
    seeds = read_seeds(Path(a.seeds))
    want = set(seeds)

    clean2key = {}
    for f in glob.glob(str(ROOT / "data/sets/*.csv")) + glob.glob(str(ROOT / "data/sets/chunks/*.csv")):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row.get("clean_dir") and row.get("trial_name"):
                    clean2key[row["clean_dir"]] = row["trial_name"]

    counted, root_of, multi, o_status = {}, {}, {}, {}
    for root in a.o_jobs:
        dirs = sorted(glob.glob(str(ROOT / root) if not Path(root).is_absolute() else root))
        found = {}
        for d in dirs:
            for p in sorted(Path(d).glob("*/result.json")):
                t = E.load_trial(p, clean2key)
                if t["key"] in want:
                    found.setdefault(t["key"], []).append(t)
        for k, ts in found.items():
            ok = sorted((t for t in ts if t["status"] == "ok"), key=lambda t: t["started_at"])
            if not ok:
                o_status.setdefault(k, []).append(f"{root}:" + "+".join(sorted({t['status'] for t in ts})))
                continue
            if k in counted:
                multi.setdefault(k, [root_of[k]]).append(root)
                continue
            counted[k], root_of[k] = ok[0], root

    import pyarrow.parquet as pq
    s_rows, s_src = {}, {}
    for f in S_PARQUETS:
        for r in pq.read_table(ROOT / f, columns=["trial_name", "conversations"]).to_pylist():
            if r["trial_name"] in want:
                if r["trial_name"] in s_rows:
                    sys.exit(f"FATAL: {r['trial_name']} has S rows in more than one parquet")
                s_rows[r["trial_name"]], s_src[r["trial_name"]] = r["conversations"], f

    drop = {}
    for k in seeds:
        if k not in counted:
            drop[k] = "no_counted_o_trial" + (f" ({'; '.join(o_status[k])})" if k in o_status else "")
        elif k not in s_rows:
            drop[k] = "no_s_trajectory"
    cand = [k for k in seeds if k not in drop]
    raw = {"o": {}, "s_nothink": {}}
    for k in cand:
        raw["o"][k] = E.mark_rejected(counted[k]["messages"])
        conv = [{"role": m["role"], "content": m["content"]} for m in s_rows[k]]
        raw["s_nothink"][k] = E.mark_rejected([dict(m, content=E.strip_think(m["content"])) if m["role"] == "assistant"
                                               else m for m in conv])
    problems = [(g, k, p) for g in raw for k, m in raw[g].items() for p in E.body_problems(g, m)]

    E.get_tok()
    with Pool(a.workers) as pool:
        res = pool.map(E.fit_job, [(g, k, raw[g][k]) for g in raw for k in raw[g]], chunksize=2)
    fitted = {"o": {}, "s_nothink": {}}
    for g, k, msgs, n, full, trunc, ok_render, sp in res:
        if not ok_render:
            sys.exit(f"FATAL: render mismatch {g} {k}")
        if msgs is None:
            drop[k] = f"first_turn_too_long:{g}"
        fitted[g][k] = (msgs, n, full, trunc, sp)
    final = [k for k in cand if k not in drop]

    meta_all = {}
    for g in ("o", "s_nothink"):
        rows = []
        for k in final:
            msgs, n, full, trunc, sp = fitted[g][k]
            assert n <= E.MAX_TOKENS < E.TRAIN_MAX_LENGTH and msgs[-1]["role"] == "assistant", (g, k, n)
            src = counted[k]["path"] if g == "o" else f"{s_src[k]}#{k}"
            rows.append(({"seed": k, "group": g + SUFFIX, "messages": msgs, "n_tokens": n, "truncated": trunc,
                          "n_tokens_full": full, "source": src}, sp))
        p = out / f"{g}{SUFFIX}.jsonl"
        tmp = p.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as fo:
            for r, _ in rows:
                fo.write(json.dumps(r) + "\n")
        tmp.replace(p)
        ns = [r["n_tokens"] for r, _ in rows]
        meta = {"group": g + SUFFIX, "rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "max_tokens": E.MAX_TOKENS, "template_sha256": hashlib.sha256(E.TEMPLATE_PATH.read_bytes()).hexdigest(),
                "truncated": sum(r["truncated"] for r, _ in rows),
                "truncated_token_share": round(1 - sum(ns) / sum(r["n_tokens_full"] for r, _ in rows), 4) if rows else None,
                "tokens_total": sum(ns), "tokens_median": E.pct(ns, .5), "tokens_p90": E.pct(ns, .9),
                "supervised_tokens_total": sum(sp[0] for _, sp in rows),
                "rejected_turns": sum(m.get("train") is False for r, _ in rows for m in r["messages"]),
                "turns_median": statistics.median([sum(m["role"] == "assistant" for m in r["messages"]) for r, _ in rows])
                if rows else None,
                "seeds": final}
        if g == "o":
            rw = [counted[k]["reward"] for k in final]
            meta["official_pass_rate"] = round(sum(x == 1.0 for x in rw) / len(rw), 4) if rw else None
            meta["o_trials_by_root"] = {r: sum(root_of[k] == r for k in final) for r in a.o_jobs}
            meta["o_root_of_seed"] = {k: root_of[k] for k in final}
        else:
            meta["s_rows_by_parquet"] = {f: sum(s_src[k] == f for k in final) for f in S_PARQUETS}
        (out / f"{g}{SUFFIX}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        meta_all[g + SUFFIX] = {k: v for k, v in meta.items() if k != "seeds"}
    stats = {"seed_list": str(a.seeds), "seeds_in_list": len(seeds), "final": len(final), "dropped": drop,
             "o_multiple_roots": multi, "o_jobs": a.o_jobs, "body_problems": problems[:50], "groups": meta_all}
    (out / f"stats{SUFFIX}.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped"} | {"n_dropped": len(drop)}, indent=1))


if __name__ == "__main__":
    main()
