"""Summarize replay-transfer results: agreement of replay reward with the live reward, per arm.

    python3 -I analysis/replay_transfer/summarize.py [arm ...]     # default: every results_<arm>.jsonl present

Writes runs/analysis/replay_transfer/summary.json and prints the tables.
Only `ok` / `suspect_twice` items with a live reward are scored; infra-unresolved items and live trials without a
verifier result (live VerifierTimeoutError) are counted separately and never scored.

Fixed thresholds (decision 2026-11-26, set after the 20-seed O pilot and BEFORE any R1v/R1 replay existed):
- diverged = transcript_similarity < DIVERGED_Q of O's transcript_similarity over the FULL O run (results_o.jsonl);
- similarity bins = SIM_BINS.
"""
from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "runs/analysis/replay_transfer"
DIVERGED_Q = 0.05
SIM_BINS = [(0.0, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.0)]   # last bin includes 1.0


def in_bin(x: float, lo: float, hi: float) -> bool:
    return lo <= x < hi or (hi == 1.0 and x == 1.0)


def o_threshold() -> tuple[float | None, int]:
    """DIVERGED_Q quantile of O's transcript_similarity (scored items), and how many it was computed from."""
    v = sorted(r["transcript_similarity"] for r in load("o")
               if r["state"] == "done" and r.get("live_reward") is not None and r.get("transcript_similarity") is not None)
    return (v[int(DIVERGED_Q * len(v))] if v else None), len(v)


def secs(a, b):
    try:
        return (datetime.fromisoformat(b.replace("Z", "+00:00")) - datetime.fromisoformat(a.replace("Z", "+00:00"))).total_seconds()
    except (AttributeError, ValueError):
        return None


def load(arm: str) -> list[dict]:
    p = OUT / f"results_{arm}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def table(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["state"] == "done" and r.get("live_reward") is not None]
    t = {"live1_replay1": 0, "live1_replay0": 0, "live0_replay1": 0, "live0_replay0": 0}
    for r in scored:
        t[f"live{int(r['live_reward'] >= 1)}_replay{int((r.get('replay_reward') or 0) >= 1)}"] += 1
    n = len(scored)
    # replay-only statistics use every finished replay: R1v/R1 recordings have no live reward (no official
    # verifier in the reconstructed environment), so they would otherwise be empty for those arms
    graded = [r for r in rows if r["state"] == "done"]
    live_pass = t["live1_replay1"] + t["live1_replay0"]
    out = {"n_items": len(rows), "n_scored": n, "unresolved": sum(r["state"] == "unresolved" for r in rows),
           "live_no_reward": sum(r.get("live_reward") is None for r in rows), **t,
           "agreement": round((t["live1_replay1"] + t["live0_replay0"]) / n, 4) if n else None,
           "live_pass_rate": round(live_pass / n, 4) if n else None,
           "replay_pass_rate": round((t["live1_replay1"] + t["live0_replay1"]) / n, 4) if n else None,
           "transfer_rate": round(t["live1_replay1"] / live_pass, 4) if live_pass else None,
           "suspect_twice": sum(r.get("cls") == "suspect_twice" for r in rows),
           "exhausted": sum(bool(r.get("exhausted")) for r in graded),
           "replay_exceptions": {},
           "n_replayed": len(graded),
           "replay_pass_rate_all": round(sum((r.get("replay_reward") or 0) >= 1 for r in graded) / len(graded), 4)
           if graded else None}
    for r in graded:
        if r.get("replay_exc"):
            out["replay_exceptions"][r["replay_exc"]] = out["replay_exceptions"].get(r["replay_exc"], 0) + 1
    w = [s for s in (secs(r.get("started_at"), r.get("finished_at")) for r in graded) if s is not None]
    if w:
        out["wall_seconds"] = {"median": round(statistics.median(w)), "mean": round(statistics.mean(w)), "max": round(max(w))}
    rej = [r for r in graded if r.get("live_rejected_turns")]
    out["recordings_with_rejected_turn"] = len(rej)
    out["rejected_turns_replayed_identically"] = sum(bool(r.get("rejected_match")) for r in rej)
    out["rejected_mismatch_seeds"] = [r["seed"] for r in graded if r.get("rejected_match") is False][:20]
    comp = [r for r in graded if r.get("obs_compared")]
    div = [r for r in comp if r.get("first_divergence_turn") is not None]
    out["divergence"] = {"compared": len(comp), "diverged": len(div),
                         "rate": round(len(div) / len(comp), 4) if comp else None,
                         "median_first_turn": statistics.median([r["first_divergence_turn"] for r in div]) if div else None}
    for lab, grp in (("diverged", div), ("never_diverged", [r for r in comp if r.get("first_divergence_turn") is None])):
        g = [r for r in grp if r.get("live_reward") is not None]
        if g:
            out["divergence"][f"replay_pass_rate_{lab}"] = round(sum((r.get("replay_reward") or 0) >= 1 for r in g) / len(g), 4)
    ts = sorted(r["transcript_similarity"] for r in graded if r.get("transcript_similarity") is not None)
    if ts:
        out["transcript_similarity"] = {"n": len(ts), "min": ts[0], "q05": ts[int(0.05 * len(ts))],
                                        "q25": ts[int(0.25 * len(ts))], "median": ts[len(ts) // 2]}
        out["replay_pass_rate_by_transcript_similarity"] = {}
        for lo, hi in SIM_BINS:
            g = [r for r in graded if r.get("transcript_similarity") is not None and in_bin(r["transcript_similarity"], lo, hi)]
            if g:
                out["replay_pass_rate_by_transcript_similarity"][f"[{lo},{hi}{']' if hi == 1.0 else ')'}"] = {
                    "n": len(g), "replay_pass": round(sum((r.get("replay_reward") or 0) >= 1 for r in g) / len(g), 4),
                    "live_pass": (round(sum(r["live_reward"] >= 1 for r in gl) / len(gl), 4)
                                  if (gl := [r for r in g if r.get("live_reward") is not None]) else None)}
        thr, n_o = o_threshold()
        if thr is not None:
            dv = [r for r in graded if r.get("transcript_similarity") is not None and r["transcript_similarity"] < thr]
            ok = [r for r in graded if r.get("transcript_similarity") is not None and r["transcript_similarity"] >= thr]
            out["diverged_vs_o_floor"] = {
                "threshold": thr, "rule": f"transcript_similarity < O q{int(DIVERGED_Q * 100):02d}", "o_n": n_o,
                "rate": round(len(dv) / (len(dv) + len(ok)), 4) if dv or ok else None,
                "replay_pass_diverged": round(sum((r.get("replay_reward") or 0) >= 1 for r in dv) / len(dv), 4) if dv else None,
                "replay_pass_not_diverged": round(sum((r.get("replay_reward") or 0) >= 1 for r in ok) / len(ok), 4) if ok else None}
    gk = {}
    for r in graded:
        k = r.get("grade_kind") or "unknown"
        gk[k] = gk.get(k, 0) + 1
    out["grade_kind"] = gk     # tests_ran | collection_error (test-harness) | no_pytest_run (grader never ran)
    # phase-2 grader bootstrap (envs.BOOTSTRAP): installed python3+pip only where missing; None = original grader
    boot = {}
    for r in graded:
        b = r.get("grader_bootstrap")
        k = "not_used" if b is None else ("installed" if b.startswith("installed") else
                                          "install_failed" if "failed" in b else "no-op")
        boot[k] = boot.get(k, 0) + 1
    out["grader_bootstrap"] = boot
    if any(r.get("grader_bootstrap") is not None for r in graded):
        nb = [r for r in graded if not (r.get("grader_bootstrap") or "").startswith("installed")]
        # the bootstrap can only lift a replay (it adds python for the grader); this view excludes it
        out["replay_pass_rate_bootstrap_noop_only"] = {
            "n": len(nb), "replay_pass": round(sum((r.get("replay_reward") or 0) >= 1 for r in nb) / len(nb), 4) if nb else None}
    tr = [r for r in graded if r.get("grade_kind") == "tests_ran"]
    out["replay_pass_rate_tests_ran"] = round(sum((r.get("replay_reward") or 0) >= 1 for r in tr) / len(tr), 4) if tr else None
    sims = [r["obs_sim_mean"] for r in graded if r.get("obs_sim_mean") is not None]
    if sims:
        out["obs_similarity_mean"] = {"median": round(statistics.median(sims), 4), "min": round(min(sims), 4)}
    return out


def main() -> int:
    arms = sys.argv[1:] or [p.stem[len("results_"):] for p in sorted(OUT.glob("results_*.jsonl"))]
    summary = {arm: table(load(arm)) for arm in arms}
    o = {r["seed"]: r for r in load("o")}
    for arm in arms:
        if arm == "o":
            continue
        pairs = [(o[r["seed"]], r) for r in load(arm) if r["seed"] in o and o[r["seed"]]["state"] == "done"
                 and r["state"] == "done"]
        if pairs:   # same seeds: O-replay vs this arm's replay, both in the original environment
            c = {"o1_arm1": 0, "o1_arm0": 0, "o0_arm1": 0, "o0_arm0": 0}
            for a, b in pairs:
                c[f"o{int((a.get('replay_reward') or 0) >= 1)}_arm{int((b.get('replay_reward') or 0) >= 1)}"] += 1
            summary[arm]["vs_o_replay_same_seeds"] = {"n": len(pairs), **c}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
