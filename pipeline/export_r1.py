"""Export the R1-family training sets (data/sft/r1_v2, r1v_v2, r1plus_v2) from the pipeline run (runs/pipeline/rerun_cc).

Same rules and code path as pipeline/export_o_s.py (o_v2), row format in pipeline/sft_format.py:
  Harbor result.json -> agent_result.metadata.all_messages (raw, never ATIF); counted trial = earliest (started_at)
  trial with load_trial status "ok" (finished, not cancelled, not out-of-balance, at least one assistant turn), whatever
  its outcome or exception type; harness-rejected assistant turns get "train": false (kept in context, masked);
  truncation at the last complete assistant turn so every row is <= MAX_TOKENS (40,959); render check.
Index: --seeds (the sufficient-seed list, one key per line) and runs/pipeline/rerun_cc/final_results.jsonl.
  r1_v2      one row per seed with a counted R1 trial (seeds whose intent recovery failed have no R1 task)
  r1v_v2     one row per seed with a counted R1v trial
  r1plus_v2  every r1_v2 row (group r1plus_v2), then one new-task row (r1plus_new_task: true) per seed whose env is
             verified in final_results (m3 == "verified") and has a counted R1+ trial; --r1plus-rule pass keeps only
             new-task trials with reward 1.0, --r1plus-rule all keeps them whatever the outcome.
Rows follow the seed-list order. A seed missing from a file is listed in the meta with its reason; no seed is dropped
for its outcome.

Usage (VM, CPU only):
    HF_HOME=$PWD/data/hf uv run --no-project --with transformers==5.24.0 --with tokenizers==0.23.3 \
        --with jinja2 --with pyarrow --with huggingface_hub python -I pipeline/export_r1.py \
        --seeds data/sets/train_seeds_v2.txt --r1plus-rule {all,pass} [--groups r1 r1v r1plus]
  (as run: --r1plus-rule pass)
Outputs: data/sft/{r1,r1v,r1plus}_v2.jsonl, their .meta.json, and data/sft/stats_r1_v2.json.
"""
import argparse
import collections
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
from pipeline.export_o_s import read_seeds  # noqa: E402

SUFFIX = "_v2"
RERUN = ROOT / "runs/pipeline/rerun_cc"
ARMS = ("r1", "r1v", "r1plus")


def counted_trials(arm: str, want: set) -> tuple[dict, dict]:
    found = collections.defaultdict(list)
    for p in sorted((RERUN / "resolve" / arm / "jobs").glob("*/*/result.json")):
        t = E.load_trial(p, {})
        if t["key"] in want:
            found[t["key"]].append(t)
    counted, status = {}, {}
    for k, ts in found.items():
        ok = sorted((t for t in ts if t["status"] == "ok"), key=lambda t: t["started_at"])
        if ok:
            counted[k] = ok[0]
        else:
            status[k] = "+".join(sorted({t["status"] for t in ts}))
    return counted, status


def write_group(out: Path, g: str, rows: list, extra: dict) -> dict:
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
            if rows else None, **extra, "seeds": [r["seed"] for r, _ in rows]}
    (out / f"{g}{SUFFIX}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return {k: v for k, v in meta.items() if k != "seeds"}


def pass_rate(trials: list) -> dict:
    rw = [t["reward"] for t in trials]
    scored = [x for x in rw if x is not None]  # R1/R1v tasks carry no tests: no reward, no pass rate
    return {"teacher_official_pass_rate": round(sum(x == 1.0 for x in scored) / len(rw), 4) if scored else None,
            "reward_counts": {str(k): v for k, v in collections.Counter(rw).items()},
            "exception_types": dict(collections.Counter(t["exc"] or "none" for t in trials))}


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--r1plus-rule", choices=("all", "pass"), required=True)
    ap.add_argument("--groups", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--out", default=str(ROOT / "data/sft"))
    ap.add_argument("--suffix", default=SUFFIX, help="file and group suffix (default _v2)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    SUFFIX = a.suffix
    out = Path(a.out)
    seeds = read_seeds(Path(a.seeds))
    want = set(seeds)
    fr = {r["key"]: r for r in map(json.loads, open(RERUN / "final_results.jsonl"))}
    if want - set(fr):
        sys.exit(f"FATAL: seeds missing from final_results.jsonl: {sorted(want - set(fr))[:5]}")
    if any(fr[k]["status"] != "sufficient" for k in seeds):
        sys.exit("FATAL: seed list has seeds that final_results does not mark sufficient")

    counted, missing = {}, {}
    for arm in ARMS:
        counted[arm], st = counted_trials(arm, want)
        missing[arm] = {}
        for k in seeds:
            if k in counted[arm]:
                # the counted trial must be the one final_results points at (one trial per seed in this rerun)
                names = [t["trial"] for t in (fr[k].get(arm) or {}).get("trials", [])]
                if Path(counted[arm][k]["path"]).name not in names:
                    sys.exit(f"FATAL: {arm} {k}: counted trial {counted[arm][k]['path']} not in final_results {names}")
            elif arm != "r1plus" or fr[k].get("m3") == "verified":
                missing[arm][k] = st.get(k, "no_trial") + ("" if fr[k].get(arm) else " (no job in final_results)")

    # R1+ new-task rows: verified env (latest stage record) and a counted trial; outcome rule from --r1plus-rule
    from pipeline.m3_subset import u_of
    plus, plus_skip = {}, {}
    for k in seeds:
        if fr[k].get("m3") != "verified":
            continue
        if u_of(k) >= E.HALF_P:  # the shared M3 subset rule (pipeline/m3_subset.py): only u < 0.5 envs get R1+
            sys.exit(f"FATAL: {k} is verified in final_results but outside the M3 subset (u >= {E.HALF_P})")
        if k not in counted["r1"]:  # extras only from seeds that have an R1 row (the training intersection)
            plus_skip[k] = "no_r1_row"
            continue
        t = counted["r1plus"].get(k)
        if t is None:
            plus_skip[k] = "no_counted_r1plus_trial"
        elif a.r1plus_rule == "pass" and t["reward"] != 1.0:
            plus_skip[k] = (f"r1plus_tests_failed (reward {t['reward']})" if t["reward"] is not None
                            else f"r1plus_no_reward ({t['exc'] or 'no exception'})")
        else:
            plus[k] = t

    raw = {"r1": {k: E.mark_rejected(t["messages"]) for k, t in counted["r1"].items()},
           "r1v": {k: E.mark_rejected(t["messages"]) for k, t in counted["r1v"].items()},
           "r1plus_new": {k: E.mark_rejected(t["messages"]) for k, t in plus.items()}}
    problems = [(g, k, p) for g in raw for k, m in raw[g].items() for p in E.body_problems("r1", m)]
    E.get_tok()
    with Pool(a.workers) as pool:
        res = pool.map(E.fit_job, [(g, k, raw[g][k]) for g in raw for k in raw[g]], chunksize=2)
    fitted = {g: {} for g in raw}
    too_long = []
    for g, k, msgs, n, full, trunc, ok_render, sp in res:
        if not ok_render:
            sys.exit(f"FATAL: render mismatch {g} {k}")
        if msgs is None:
            too_long.append((g, k))
            continue
        assert n <= E.MAX_TOKENS < E.TRAIN_MAX_LENGTH and msgs[-1]["role"] == "assistant", (g, k, n)
        fitted[g][k] = (msgs, n, full, trunc, sp)
    for g, k in too_long:
        (plus_skip if g == "r1plus_new" else missing[g])[k] = "first_turn_too_long"

    trial_of = {"r1": counted["r1"], "r1v": counted["r1v"], "r1plus_new": plus}

    def row(group, src, k, new=False):
        msgs, n, full, trunc, sp = fitted[src][k]
        r = {"seed": k, "group": group + SUFFIX, "messages": msgs, "n_tokens": n, "truncated": trunc,
             "n_tokens_full": full, "source": trial_of[src][k]["path"]}
        if new:
            r["r1plus_new_task"] = True
        return r, sp

    rows = {"r1": [row("r1", "r1", k) for k in seeds if k in fitted["r1"]],
            "r1v": [row("r1v", "r1v", k) for k in seeds if k in fitted["r1v"]]}
    new_rows = [row("r1plus", "r1plus_new", k, True) for k in seeds if k in fitted["r1plus_new"]]
    rows["r1plus"] = [row("r1plus", "r1", k) for k in seeds if k in fitted["r1"]] + new_rows

    metas = {}
    for g in a.groups:
        if g == "r1plus":
            extra = {"r1plus_rule": a.r1plus_rule, "r1_rows": len(rows["r1plus"]) - len(new_rows),
                     "new_task_rows": len(new_rows),
                     "new_task": pass_rate([plus[r["seed"]] for r, _ in new_rows]),
                     "new_task_skipped": plus_skip}
        else:
            extra = {"seeds_in_list": len(seeds), "missing": missing[g],
                     **pass_rate([counted[g][r["seed"]] for r, _ in rows[g]])}
        metas[g + SUFFIX] = write_group(out, g, rows[g], extra)
    stats = {"seed_list": str(a.seeds), "seeds_in_list": len(seeds), "r1plus_rule": a.r1plus_rule,
             "missing": missing, "r1plus_new_task_skipped": plus_skip, "body_problems": problems[:50],
             "groups": metas}
    (out / f"stats_r1{SUFFIX}.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({g: {k: v for k, v in m.items() if k not in ("new_task_skipped",)} for g, m in metas.items()},
                     indent=1))
    print("missing:", json.dumps(missing), "\nr1plus skipped:", json.dumps(collections.Counter(plus_skip.values())))


if __name__ == "__main__":
    main()
