"""Data-side analyses of the pipeline run (funnel and cost, reconstruction fidelity, instruction coverage, teacher
statistics, Single-WS suite quality).

    python -m analysis.data_side [funnel|fidelity|coverage|teacher|m3|all]     # runs/analysis/v2/*.json, *.csv

The run (runs/pipeline/rerun_cc/, configuration in docs/run_config.md) ran every stage with Claude Code +
deepseek-flash on 1,100 content-only seeds (748 kept from the first draw + 352 top-up). Its per-seed outputs are
rerun_cc/seeds/<key>/ (intent.json, app.tar, judge.json, single_ws.json, verifier.json, test_outputs.py) and one record
per seed in rerun_cc/final_results.jsonl. The training set is data/sets/train_seeds_v2.txt (1,092 = sufficient minus
the 4 intent wall-clock timeouts, which have no R1 task).

Definitions (the same as for the first run):
  fidelity  per-seed exact-content recall of the original /app: file recall = share of original regular files present
            at the same relative path with byte-identical content in the reconstructed /app; byte recall = bytes of
            those files / total original bytes; path recall (same path, any content); and, as a diagnostic, file
            recall after whitespace normalization (norm_hash). Seeds with an empty original /app have no recall.
            Strata (tie-respecting, fixed before any outcome was joined): none (= 0), partial, all (= 1) on raw file
            recall; the same on the normalized recall (stratum_ws); within original-size bands "1" and "2+".
  coverage  test-anchored instruction coverage (analysis/anchors.py: anchors, covered; seed-bootstrap CIs of the
            paired differences); r1 = the recovered core_objective, r1v = the verbatim instruction, both from
            intent.json.
  teacher   trial_row / summarize on the SFT rows' counted Harbor trials (turns, tokens, truncation, rejected turns,
            exceptions, time, list-price cost); O pass rates with Wilson CIs.
Paired views against the first run use its per-seed csvs (runs/analysis/fidelity.csv, instruction_coverage.csv) on
the seeds present in both draws.
Cost: our call logs only (rerun_cc/proxy_usage.jsonl `est_usd` for the Claude Code stages; Harbor `cost_usd` of every
re-solve trial under rerun_cc/resolve/). All calls are counted, including the dry run and the re-judges.
Reads original task dirs (fidelity, coverage, O test detail), so it lives in analysis/ (sealing rule). CPU only.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import random
import re
import statistics as st
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from analysis.anchors import anchors, covered
from analysis.stats import boot_ci, wilson

ROOT = Path(__file__).resolve().parents[1]
RC = ROOT / "runs/pipeline/rerun_cc"
OUT = ROOT / "runs/analysis/v2"
CLEAN = ROOT / "data/tasks/clean"
TIMEOUTS = {"data_science_task_1109__xHeeoRE", "security_task_14191__SPDEWL9", "data_science_task_0176__Hb5mUck",
            "scientific_computing_task_17195__hy7xBpq"}
# Terminus-2 replies that reject the previous assistant turn (pipeline/sft_format.py REJECT_PREFIXES)
OVERFLOW_PREFIX = "ERROR!! NONE of the actions you just requested were performed because you exceeded"
PARSE_ERROR_PREFIX = "Previous response had parsing errors:\n"


# ---------------------------------------------------------------- fidelity helpers
# Original /app = data/tasks/clean/<clean_dir>/environment/files/. That is exact here: every seed's original Dockerfile
# is `FROM mtu-base-<domain>` + `WORKDIR /app` + `COPY files/ /app/` with no RUN line (asserted below), and the
# vm/base images create nothing under /app. Reconstructed /app = the seed's app.tar.
def norm_hash(b: bytes) -> str:
    """Whitespace-normalized content: tabs expanded, trailing whitespace per line and trailing blank lines dropped."""
    t = b.decode("utf-8", errors="replace").expandtabs(8)
    t = "\n".join(l.rstrip() for l in t.splitlines()).rstrip("\n")
    return hashlib.sha256(t.encode()).hexdigest()


def original_files(env: Path) -> dict[str, tuple[int, str]]:
    df = [l.strip() for l in (env / "Dockerfile").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    assert len(df) == 3 and df[0].startswith("FROM ") and df[1] == "WORKDIR /app" and df[2] == "COPY files/ /app/", df
    out = {}
    base = env / "files"
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file() and not p.is_symlink():
                b = p.read_bytes()
                out[str(p.relative_to(base))] = (len(b), hashlib.sha256(b).hexdigest(), norm_hash(b))
    return out


def recon_files(app_tar: Path) -> dict[str, str]:
    out = {}
    with tarfile.open(app_tar) as t:
        for m in t:
            if not m.isfile():
                continue
            name = re.sub(r"^(\./)?app/", "", m.name)
            b = t.extractfile(m).read()
            out[name] = (hashlib.sha256(b).hexdigest(), norm_hash(b))
    return out


# ---------------------------------------------------------------- teacher-trial helpers
def q(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))] if s else None


def trial_row(src: str, sft: dict | None) -> dict:
    d = ROOT / src
    r = json.loads((d / "result.json").read_text())
    ar = r.get("agent_result") or {}
    md = ar.get("metadata") or {}
    msgs = md.get("all_messages") or []
    ov = sum(1 for i in range(len(msgs) - 1) if msgs[i]["role"] == "assistant"
             and msgs[i + 1]["content"].startswith(OVERFLOW_PREFIX))
    pe = sum(1 for i in range(len(msgs) - 1) if msgs[i]["role"] == "assistant"
             and msgs[i + 1]["content"].startswith(PARSE_ERROR_PREFIX))
    ae = r.get("agent_execution") or {}
    import datetime as dt
    secs = None
    if ae.get("started_at") and ae.get("finished_at"):
        f = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        secs = (f(ae["finished_at"]) - f(ae["started_at"])).total_seconds()
    reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    row = {"src": src, "reward": reward, "exc": (r.get("exception_info") or {}).get("exception_type"),
           "turns": sum(m["role"] == "assistant" for m in msgs), "in_tok": ar.get("n_input_tokens") or 0,
           "cache_tok": ar.get("n_cache_tokens") or 0, "out_tok": ar.get("n_output_tokens") or 0,
           "cost": ar.get("cost_usd") or 0.0, "agent_s": secs, "overflow_turns": ov, "parse_err_turns": pe}
    if sft:
        row.update(n_tokens=sft["n_tokens"], n_tokens_full=sft["n_tokens_full"], truncated=sft["truncated"])
    return row


def summarize(rows: list[dict], pass_defined: bool) -> dict:
    n = len(rows)
    s = {"n": n}
    if pass_defined:
        s["pass_rate"] = round(sum(r["reward"] == 1.0 for r in rows) / n, 4)
    s["exceptions"] = dict(Counter(r["exc"] for r in rows if r["exc"]))
    for k in ("turns", "out_tok", "agent_s"):
        xs = [r[k] for r in rows if r[k] is not None]
        s[k] = {"median": q(xs, 0.5), "p90": q(xs, 0.9), "mean": round(st.mean(xs), 1)}
    s["in_tok_total"] = sum(r["in_tok"] for r in rows)
    s["cache_share"] = round(sum(r["cache_tok"] for r in rows) / max(1, s["in_tok_total"]), 3)
    s["cost_usd_offpeak_total"] = round(sum(r["cost"] for r in rows), 3)
    s["cost_usd_offpeak_per_trial"] = round(s["cost_usd_offpeak_total"] / n, 5)
    s["trials_with_rejected_turn"] = sum(1 for r in rows if r["overflow_turns"] + r["parse_err_turns"])
    s["rejected_turns_overflow"] = sum(r["overflow_turns"] for r in rows)
    s["rejected_turns_parse_error"] = sum(r["parse_err_turns"] for r in rows)
    if "n_tokens" in rows[0]:
        s["sft_tokens_median"] = q([r["n_tokens_full"] for r in rows], 0.5)
        s["overlength"] = sum(r["truncated"] for r in rows)
        s["truncated_token_share"] = round(sum(r["n_tokens_full"] - r["n_tokens"] for r in rows)
                                           / sum(r["n_tokens_full"] for r in rows), 4)
    return s


def results() -> dict:
    return {r["key"]: r for r in map(json.loads, open(RC / "final_results.jsonl"))}


def meta() -> dict:
    full = set((RC / "full_seeds.txt").read_text().split())
    m = {}
    for f in ("data/sets/seeds.csv", "data/sets/seeds_topup.csv"):
        for r in csv.DictReader(open(ROOT / f)):
            if r["trial_name"] in full:
                m[r["trial_name"]] = r | {"topup": f.endswith("topup.csv")}
    assert len(m) == len(full) == 1100, (len(m), len(full))
    return m


def train_seeds() -> set:
    return set((ROOT / "data/sets/train_seeds_v2.txt").read_text().split())


def write(name: str, res: dict, rows: list | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    if rows:
        cols = list(dict.fromkeys(c for r in rows for c in r))
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(res, indent=1)[:6000])


def paired_old_new(new: dict, old_csv: Path, col: str, old_ok, new_ok) -> dict:
    """Mean old vs new of `col` on seeds in both draws (both rows passing their filter), bootstrap CI of new - old."""
    old = {r["seed"]: r for r in csv.DictReader(open(old_csv))}
    ks = sorted(k for k in set(old) & set(new) if old_ok(old[k]) and new_ok(new[k])
                and old[k].get(col) not in (None, "") and new[k].get(col) is not None)
    a = [float(old[k][col]) for k in ks]
    b = [float(new[k][col]) for k in ks]
    d = [y - x for x, y in zip(a, b)]
    return {"n": len(ks), "old_mean": round(st.mean(a), 4), "new_mean": round(st.mean(b), 4),
            "diff_mean": round(st.mean(d), 4), "diff_ci95": boot_ci(d),
            "share_new_gt_old": round(sum(x > 0 for x in d) / len(d), 3),
            "share_new_lt_old": round(sum(x < 0 for x in d) / len(d), 3)}


# ---------------------------------------------------------------- funnel and cost
def funnel():
    R, M, T = results(), meta(), train_seeds()
    suff = {k for k, r in R.items() if r["status"] == "sufficient"}
    m3 = {k: r for k, r in R.items() if r.get("m3") not in (None, "not_in_subset")}
    rp = {k: r["r1plus"] for k, r in R.items() if "r1plus" in r}
    res = {"seeds": len(R), "topup": sum(M[k]["topup"] for k in R),
           "sufficient": len(suff), "insufficient": sorted(set(R) - suff),
           "intent_timeouts": sorted(k for k, r in R.items() if r["intent"]["status"] != "ok"),
           "train_intersection": len(T), "train_check": T == {k for k in suff if R[k]["intent"]["status"] == "ok"},
           "rejudged": sorted(k for k, r in R.items() if "rejudge" in r),
           "u_lt_half": sum(r["u"] < 0.5 for r in R.values()),
           "m3": {"envs_attempted": len(m3), "outcome": dict(Counter(r["m3"] for r in m3.values())),
                  "verified": sum(r["m3"] == "verified" for r in m3.values()),
                  "verified_share": round(sum(r["m3"] == "verified" for r in m3.values()) / len(m3), 4),
                  "verified_ci95": wilson(sum(r["m3"] == "verified" for r in m3.values()), len(m3)),
                  "single_ws_no_candidate": sum(r["m3"] == "no_candidate" for r in m3.values()),
                  "in_train": {"envs": sum(k in T for k in m3), "verified": sum(m3[k]["m3"] == "verified" for k in m3 if k in T)}},
           "r1plus": {"trials": len(rp), "reward": dict(Counter(str(x.get("reward")) for x in rp.values())),
                      "passed": sum(x.get("reward") == 1.0 for x in rp.values()),
                      "pass_rate": round(sum(x.get("reward") == 1.0 for x in rp.values()) / len(rp), 4),
                      "pass_ci95": wilson(sum(x.get("reward") == 1.0 for x in rp.values()), len(rp)),
                      "passed_in_train": sum(rp[k].get("reward") == 1.0 for k in rp if k in T)}}
    by = defaultdict(Counter)
    for k, r in R.items():
        for dim in ("domain", "subset"):
            by[f"{dim}|{M[k][dim]}"]["n"] += 1
            by[f"{dim}|{M[k][dim]}"]["sufficient"] += r["status"] == "sufficient"
            if k in m3:
                by[f"{dim}|{M[k][dim]}"]["m3"] += 1
                by[f"{dim}|{M[k][dim]}"]["verified"] += m3[k]["m3"] == "verified"
                by[f"{dim}|{M[k][dim]}"]["r1plus_pass"] += (rp.get(k) or {}).get("reward") == 1.0
    res["by"] = {k: dict(v) for k, v in sorted(by.items())}
    comp = [r["completion"] for r in R.values()]
    res["completion"] = {"installs_seeds": sum((c.get("installs") or 0) > 0 for c in comp),
                         "new_files_seeds": sum((c.get("n_new_files") or 0) > 0 for c in comp),
                         "path_collisions_seeds": sum(bool(c.get("created_path_collisions")) for c in comp),
                         "modified_full_files_seeds": sum(bool(c.get("modified_full_files")) for c in comp),
                         "compactions_seeds": sum((c.get("compactions") or 0) > 0 for c in comp),
                         "stop_reason": dict(Counter(c.get("stop_reason") for c in comp)),
                         "cc_absent_in_image_false": sum(c.get("cc_absent_in_image") is False for c in comp)}
    res["intent_clipped"] = sum(bool(r["intent"].get("trace_clipped")) for r in R.values())

    # cost: proxy (Claude Code stages) + Harbor re-solves
    stage = defaultdict(float)
    calls = Counter()
    for r in map(json.loads, open(RC / "proxy_usage.jsonl")):
        t = r["tag"].split("|")
        s = t[2] if t[0] == "rcc" and len(t) > 2 else "other"
        stage[s] += r["est_usd"]
        calls[s] += 1
    teacher = defaultdict(float)
    ntr = Counter()
    for p in glob.glob(str(RC / "resolve/*/jobs/*/*/result.json")):
        a = Path(p).parts[-5]
        ar = json.load(open(p)).get("agent_result") or {}
        teacher[a] += ar.get("cost_usd") or 0.0
        ntr[a] += 1
    tot = sum(stage.values()) + sum(teacher.values())
    res["cost_usd"] = {"proxy_by_stage": {k: round(v, 3) for k, v in sorted(stage.items(), key=lambda x: -x[1])},
                       "proxy_calls": dict(calls), "proxy_total": round(sum(stage.values()), 2),
                       "teacher_by_arm": {k: round(v, 3) for k, v in teacher.items()}, "teacher_trials": dict(ntr),
                       "teacher_total": round(sum(teacher.values()), 2), "total": round(tot, 2),
                       "per_seed_1100": round(tot / 1100, 4), "per_train_seed_1092": round(tot / len(T), 4),
                       "verifier_per_m3_env": round(stage["verif"] / len(m3), 4),
                       "m3_stages_per_env": round((stage["sws"] + stage["verif"] + teacher["r1plus"]) / len(m3), 4),
                       "per_kept_r1plus_row": round((stage["sws"] + stage["verif"] + teacher["r1plus"])
                                                     / sum(rp[k].get("reward") == 1.0 for k in rp if k in T), 4)}
    # O re-solves are outside the pipeline driver (first-run chunks, val_o_excluded, o_topup: pipeline/resolve_o.py);
    # counted rows only
    oc = [(json.load(open(ROOT / json.loads(l)["source"] / "result.json")).get("agent_result") or {}).get("cost_usd") or 0
          for l in open(ROOT / "data/sft/o_v2.jsonl")]
    res["cost_usd"]["o_counted_trials_1092"] = round(sum(oc), 2)
    write("funnel", res)


# ---------------------------------------------------------------- fidelity
def fidelity():
    R, M, T = results(), meta(), train_seeds()
    rows = []
    for k in sorted(R):
        orig = original_files(CLEAN / M[k]["clean_dir"] / "environment")
        rec = recon_files(RC / "seeds" / k / "app.tar")
        n, tot = len(orig), sum(v[0] for v in orig.values())
        same = [p for p, v in orig.items() if p in rec and rec[p][0] == v[1]]
        same_n = [p for p, v in orig.items() if p in rec and rec[p][1] == v[2]]
        row = {"seed": k, "domain": M[k]["domain"], "subset": M[k]["subset"], "topup": M[k]["topup"],
               "sufficient": R[k]["status"] == "sufficient", "train": k in T, "orig_files": n, "orig_bytes": tot,
               "recon_files": len(rec), "path_present": sum(p in rec for p in orig), "identical": len(same),
               "identical_bytes": sum(orig[p][0] for p in same), "identical_ws_norm": len(same_n)}
        if n:
            row |= {"path_recall": round(row["path_present"] / n, 4), "file_recall": round(len(same) / n, 4),
                    "byte_recall": round(row["identical_bytes"] / tot, 4) if tot else 1.0,
                    "file_recall_ws_norm": round(len(same_n) / n, 4)}
        g = lambda x: "none" if x == 0 else "all" if x == 1 else "partial"
        row["stratum"] = g(row["file_recall"]) if n else "empty_original"
        row["stratum_ws"] = g(row["file_recall_ws_norm"]) if n else "empty_original"
        row["size_band"] = "0" if n == 0 else "1" if n == 1 else "2+"
        rows.append(row)

    def summ(rs):
        rs = [r for r in rs if "file_recall" in r]
        if not rs:
            return {"n": 0}
        f = [r["file_recall"] for r in rs]
        return {"n": len(rs), "file_recall_mean": round(st.mean(f), 4), "file_recall_median": st.median(f),
                "byte_recall_mean": round(st.mean(r["byte_recall"] for r in rs), 4),
                "path_recall_mean": round(st.mean(r["path_recall"] for r in rs), 4),
                "file_recall_ws_norm_mean": round(st.mean(r["file_recall_ws_norm"] for r in rs), 4),
                "share_all_identical": round(sum(x == 1 for x in f) / len(rs), 3),
                "share_none_identical": round(sum(x == 0 for x in f) / len(rs), 3),
                "orig_files_median": st.median(r["orig_files"] for r in rs)}
    tr = [r for r in rows if r["train"]]
    res = {"n_seeds": len(rows), "empty_original_app": sum(r["orig_files"] == 0 for r in rows),
           "all_1100": summ(rows), "train_1092": summ(tr),
           "train_kept_748": summ([r for r in tr if not r["topup"]]), "train_topup": summ([r for r in tr if r["topup"]]),
           "strata_train": {g: summ([r for r in tr if r["stratum"] == g]) for g in ("none", "partial", "all")},
           "strata_ws_train": {g: summ([r for r in tr if r["stratum_ws"] == g]) for g in ("none", "partial", "all")},
           "strata_by_size_band_train": {f"{b}|{g}": summ([r for r in tr if r["size_band"] == b and r["stratum"] == g])
                                         for b in ("1", "2+") for g in ("none", "partial", "all")},
           "by_domain_train": {d: summ([r for r in tr if r["domain"] == d]) for d in sorted({r["domain"] for r in tr})},
           "by_subset_train": {d: summ([r for r in tr if r["subset"] == d]) for d in sorted({r["subset"] for r in tr})}}
    new = {r["seed"]: r for r in rows}
    ok_old = lambda r: r["sufficient"] == "True"
    res["old_vs_new_same_seeds"] = {c: paired_old_new(new, ROOT / "runs/analysis/fidelity.csv", c, ok_old,
                                                      lambda r: r["train"])
                                    for c in ("file_recall", "file_recall_ws_norm", "byte_recall", "path_recall")}
    write("fidelity", res, rows)


# ---------------------------------------------------------------- instruction coverage
def coverage():
    R, M, T = results(), meta(), train_seeds()
    rows = []
    for k in sorted(R):
        src = (CLEAN / M[k]["clean_dir"] / "tests/test_outputs.py").read_text()
        an = anchors(src, False)
        it = json.loads((RC / "seeds" / k / "intent.json").read_text())
        row = {"seed": k, "domain": M[k]["domain"], "topup": M[k]["topup"], "train": k in T,
               "sufficient": R[k]["status"] == "sufficient", "parse_fallback": "_fallback" in an}
        for cls in ("path", "field", "value", "format"):
            row[f"n_{cls}"] = len(an[cls])
        for inst in ("r1", "r1v"):
            text = it.get(f"instruction_{inst}")
            if not text:
                continue
            row[f"{inst}_chars"] = len(text)
            for cls in ("path", "field", "value"):
                if an[cls]:
                    hits = [covered(cls, a, text) for a in an[cls]]
                    for m in hits[0]:
                        row[f"{inst}_{cls}_{m}"] = round(sum(h[m] for h in hits) / len(hits), 4)
            pf = [covered(c, a, text)["strict"] for c in ("path", "field") for a in an[c]]
            if pf:
                row[f"{inst}_pathfield"] = round(sum(pf) / len(pf), 4)
        rows.append(row)

    def table(rs):
        t = {}
        for col in ("path_strict", "path_loose", "field_strict", "value_strict", "pathfield"):
            pairs = [(r[f"r1_{col}"], r[f"r1v_{col}"]) for r in rs if f"r1_{col}" in r and f"r1v_{col}" in r]
            if pairs:
                d = [b - a for a, b in pairs]
                t[col] = {"n": len(pairs), "r1_mean": round(st.mean(a for a, _ in pairs), 4),
                          "r1v_mean": round(st.mean(b for _, b in pairs), 4), "diff_mean": round(st.mean(d), 4),
                          "diff_ci95": boot_ci(d), "r1_zero_share": round(sum(a == 0 for a, _ in pairs) / len(pairs), 3),
                          "r1v_full_share": round(sum(b == 1 for _, b in pairs) / len(pairs), 3)}
        return t
    tr = [r for r in rows if r["train"]]
    res = {"n_seeds": len(rows), "train": table(tr), "all_with_r1": table(rows),
           "anchors_per_seed_median": {c: st.median(r[f"n_{c}"] for r in tr) for c in ("path", "field", "value", "format")},
           "r1_chars_median": st.median(r["r1_chars"] for r in tr), "r1v_chars_median": st.median(r["r1v_chars"] for r in tr),
           "by_domain_train_pathfield": {}}
    by = defaultdict(list)
    for r in tr:
        by[r["domain"]].append(r)
    for d, rs in sorted(by.items()):
        tb = table(rs).get("pathfield")
        if tb:
            res["by_domain_train_pathfield"][d] = {x: tb[x] for x in ("n", "r1_mean", "r1v_mean", "diff_mean")}
    new = {r["seed"]: r for r in rows}
    # old r1 = the first run's core_objective (V4.1-Flash intent recovery) on the same seed
    res["old_vs_new_r1_same_seeds"] = {c: paired_old_new(new, ROOT / "runs/analysis/instruction_coverage.csv", f"r1_{c}",
                                                         lambda r: r["sufficient"] == "True", lambda r: r["train"])
                                       for c in ("pathfield", "path_strict", "field_strict", "value_strict")}
    write("instruction_coverage", res, rows)


# ---------------------------------------------------------------- teacher stats (O rows first)
def ctrf_share(src: str):
    p = ROOT / src / "verifier/ctrf.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())["results"]["summary"]
    n = s.get("passed", 0) + s.get("failed", 0)
    return s["passed"] / n if n else None


def teacher():
    M = meta()
    res = {}
    o = []
    for line in open(ROOT / "data/sft/o_v2.jsonl"):
        x = json.loads(line)
        r = trial_row(x["source"], x)
        r |= {"seed": x["seed"], "subset": M[x["seed"]]["subset"], "domain": M[x["seed"]]["domain"],
              "test_share": ctrf_share(x["source"]), "root": x["source"].split("/jobs/")[0].split("/")[2]}
        o.append(r)
    passed = [r for r in o if r["reward"] == 1.0]
    failed = [r for r in o if r["reward"] is not None and r["reward"] != 1.0]
    nos = [r for r in o if r["reward"] is None]
    fs = [r["test_share"] for r in failed if r["test_share"] is not None]

    def pr(rs):
        k = sum(r["reward"] == 1.0 for r in rs)
        return {"n": len(rs), "passed": k, "rate": round(k / len(rs), 4), "ci95": wilson(k, len(rs)),
                "no_score": sum(r["reward"] is None for r in rs)}
    res["o"] = {"overall": pr(o), "by_tier": {t: pr([r for r in o if r["subset"] == t]) for t in sorted({r["subset"] for r in o})},
                "by_domain": {d: pr([r for r in o if r["domain"] == d]) for d in sorted({r["domain"] for r in o})},
                "by_trial_root": {t: pr([r for r in o if r["root"] == t]) for t in sorted({r["root"] for r in o})},
                "no_score_seeds": sorted(r["seed"] for r in nos),
                "failed_test_share": {"n_failed": len(failed), "with_detail": len(fs),
                                      "median": round(st.median(fs), 3), "mean": round(st.mean(fs), 3),
                                      "share_ge_0.8": round(sum(x >= 0.8 for x in fs) / len(fs), 3),
                                      "share_gt_0.5": round(sum(x > 0.5 for x in fs) / len(fs), 3),
                                      "share_ge_0.5": round(sum(x >= 0.5 for x in fs) / len(fs), 3),
                                      "share_zero": round(sum(x == 0 for x in fs) / len(fs), 3)},
                "passed_vs_failed": {k: {"median_turns": st.median(r["turns"] for r in rs),
                                         "median_tokens": st.median(r["n_tokens_full"] for r in rs),
                                         "truncated_share": round(sum(r["truncated"] for r in rs) / len(rs), 3),
                                         "rejected_turn_share": round(sum(r["overflow_turns"] + r["parse_err_turns"] > 0
                                                                          for r in rs) / len(rs), 3)}
                                     for k, rs in (("passed", passed), ("failed", failed))},
                "summary": summarize(o, True)}
    for g in ("r1_v2", "r1v_v2"):
        rs = [trial_row(x["source"], x) for x in map(json.loads, open(ROOT / f"data/sft/{g}.jsonl"))]
        res[g] = summarize(rs, False)
    new = [trial_row(x["source"], x) for x in map(json.loads, open(ROOT / "data/sft/r1plus_v2.jsonl"))
           if "/resolve/r1plus/" in x["source"]]
    res["r1plus_v2_new_rows"] = summarize(new, True)
    rows = [{k: r[k] for k in ("seed", "subset", "domain", "root", "reward", "test_share", "turns", "n_tokens_full",
                               "truncated", "overflow_turns", "parse_err_turns", "cost")} for r in o]
    write("teacher_stats", res, rows)


# ---------------------------------------------------------------- M3 quality
def m3():
    R, T = results(), train_seeds()
    sc = {r["key"]: r for r in csv.DictReader(open(RC / "m3_static_check.csv"))}
    sp = {r["key"]: r for r in map(json.loads, open(RC / "m3_stub_probe.jsonl"))}
    ver = sorted(k for k, r in R.items() if r.get("m3") == "verified")
    assert set(sc) == set(ver) == set(sp), (len(sc), len(ver), len(sp))
    rew = {k: R[k]["r1plus"].get("reward") for k in ver}
    flag = [k for k in ver if sc[k]["flag_v2"] == "True"]
    shares = [sp[k]["pass_share_under_stub"] for k in ver if sp[k].get("pass_share_under_stub") is not None]
    res = {"verified": len(ver),
           "static_v2": {"flagged": len(flag), "keys": flag, "answer_cov_mean": round(st.mean(float(sc[k]["answer_cov"])
                                                                                            for k in ver if sc[k]["answer_cov"]), 4),
                         "own_fixtures_share": round(sum(sc[k]["own_fixtures"] == "True" for k in ver) / len(ver), 3),
                         "flag_0.5": sum(sc[k]["flag_0.5"] == "True" for k in ver)},
           "stub_probe": {"probed": len(sp), "errors": sum("error" in r for r in sp.values()),
                          "suite_fails_under_stub": sum(bool(r.get("suite_fails")) for r in sp.values()),
                          "mean_pass_share_under_stub": round(st.mean(shares), 3),
                          "median_pass_share_under_stub": round(st.median(shares), 3),
                          "share_ge_0.5_under_stub": round(sum(x >= 0.5 for x in shares) / len(shares), 3),
                          "exact_image": sum(bool(r.get("exact_image")) for r in sp.values()),
                          "with_failed_install_lines": sum((r.get("failed_lines") or 0) > 0 for r in sp.values()),
                          "note": "stub run only (no untouched run in this probe), so no stub-gain"},
           "r1plus_reward_by_stub_share": {}}
    for lo, hi in ((0, .2), (.2, .5), (.5, 1.01)):
        ks = [k for k in ver if sp[k].get("pass_share_under_stub") is not None and lo <= sp[k]["pass_share_under_stub"] < hi]
        res["r1plus_reward_by_stub_share"][f"[{lo},{min(hi, 1)})"] = {
            "n": len(ks), "teacher_pass": sum(rew[k] == 1.0 for k in ks),
            "rate": round(sum(rew[k] == 1.0 for k in ks) / len(ks), 3) if ks else None}
    res["in_train"] = {"verified": sum(k in T for k in ver), "teacher_pass": sum(rew[k] == 1.0 for k in ver if k in T)}
    # verifier report: initial (red) run on the untouched workspace, from verifier.json
    red = []
    for k in ver:
        v = json.loads((RC / "seeds" / k / "verifier.json").read_text())
        ir = (v.get("report") or {}).get("initial_run") or {}
        n = (ir.get("passed") or 0) + (ir.get("failed") or 0) + (ir.get("errors") or 0)
        red.append({"key": k, "n_tests": (v.get("check") or {}).get("n_tests"),
                    "initial_pass_share": round((ir.get("passed") or 0) / n, 3) if n else None})
    nt = [r["n_tests"] for r in red if r["n_tests"]]
    ip = [r["initial_pass_share"] for r in red if r["initial_pass_share"] is not None]
    res["suites"] = {"n_tests_median": st.median(nt), "n_tests_p10_p90": [sorted(nt)[len(nt) // 10], sorted(nt)[9 * len(nt) // 10]],
                     "initial_pass_share_median_self_reported": st.median(ip),
                     "initial_pass_share_mean_self_reported": round(st.mean(ip), 3)}

    # stub-gain: cc-ab's probe ran the stub condition only, so the untouched baseline is the verifier contract's own
    # code-run pytest on the untouched workspace (verifier.json check.pytest_tail, last summary line). The two runs are
    # in different containers (contract: the completed image during M3; probe: a rebuild, exact image for 88).
    def tail_share(t: str):
        ls = [l for l in (t or "").strip().splitlines() if re.search(r"\d+ (passed|failed|error)", l)]
        if not ls:
            return None
        g = lambda w: int((re.search(r"(\d+) " + w, ls[-1]) or [0, 0])[1])
        n = g("passed") + g("failed") + g("error")
        return g("passed") / n if n else None
    gains, base = {}, []
    for k in ver:
        a = tail_share(json.loads((RC / "seeds" / k / "verifier.json").read_text())["check"].get("pytest_tail"))
        b = sp[k].get("pass_share_under_stub")
        if a is not None and b is not None:
            base.append(a)
            gains[k] = b - a
    gv = list(gains.values())
    res["stub_gain"] = {"n": len(gv), "untouched_pass_share_mean": round(st.mean(base), 3),
                        "untouched_pass_share_median": round(st.median(base), 3),
                        "mean": round(st.mean(gv), 4), "median": round(st.median(gv), 4),
                        "flag_ge_0.25": sum(x >= 0.25 for x in gv), "flag_keys": sorted(k for k, x in gains.items() if x >= 0.25),
                        "positive": sum(x > 0 for x in gv), "negative": sum(x < 0 for x in gv),
                        "teacher_pass_flagged": sum(rew[k] == 1.0 for k, x in gains.items() if x >= 0.25),
                        "note": "baseline = verifier contract's untouched run, stub = cc-ab probe; different containers"}
    write("m3_quality", res)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"funnel": funnel, "fidelity": fidelity, "coverage": coverage, "teacher": teacher, "m3": m3}
    for n, f in fns.items():
        if what in (n, "all"):
            f()
