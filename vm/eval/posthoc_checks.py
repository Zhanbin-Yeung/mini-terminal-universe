"""Shared checks for the post-hoc rounds pp1 and c2 (analysis plan amendment 2026-12-01 ~02:30Z; the conditional
round pp2 was registered with them and not triggered).

- Serving check: per-request output tokens per LLM-second and request duration, for the requests of a set of trials
  (matched like vm/eval/score.py: each agent or subagent step's (prompt_tokens, completion_tokens) looked up in its
  replica's req_probe log inside the trial's agent window). Medians of a new round against e1 on the same tasks;
  tolerance +-5% on both. Outside it, the faster round's 900 s budget is shortened by the speed ratio
  (slower tok/s / faster tok/s) and every contrast is also reported at that speed-matched budget.
- Speed-matched budget: a trial of the faster round counts as completed only if it ended on its own within B agent
  seconds (score.py agent_secs, from result.json agent_execution), and passes only if it also has reward 1; the slower
  round keeps its 900 s.
- Over-length: a trial has at least one "Output length exceeded" line in its final attempt's trial.log.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

OVERLEN = "Output length exceeded"
TOL = 0.05
BUDGET = 900.0


def iso_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def trial_dir(root: Path, t: dict) -> Path | None:
    if not t.get("final_attempt"):
        return None
    base = root / t["suite"]
    for sub in ("trials", "superseded"):
        d = base / sub / t["final_attempt"]
        if d.exists():
            return d
    return None


def overlength(root: Path, t: dict) -> bool:
    d = trial_dir(root, t)
    try:
        return OVERLEN in (d / "trial.log").read_text(errors="replace")
    except (OSError, TypeError):
        return False


def load_requests(paths: list[str]) -> dict:
    reqs = defaultdict(list)
    for rep, path in enumerate(paths):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            u = r.get("usage") or {}
            if "dur" in r and u:
                reqs[(rep, u.get("prompt_tokens"), u.get("completion_tokens"))].append((r["t"], r["dur"]))
    return reqs


def _steps(d: Path) -> list:
    out = []
    paths = [d / "agent/trajectory.json"]
    paths += sorted(d.glob("agent/trajectory.cont-*.json"), key=lambda x: int(x.name.split("-")[1].split(".")[0]))
    paths += sorted(d.glob("agent/trajectory.summarization-*.json"))
    for p in paths:
        out += [x for x in json.loads(p.read_text())["steps"] if x.get("source") == "agent" and not x.get("is_copied_context")]
    return out


def request_samples(root: Path, trials: list, reqs: dict) -> list[tuple[float, int]]:
    """(duration s, completion tokens) of every matched request of these trials."""
    out = []
    for t in trials:
        d = trial_dir(root, t)
        if d is None:
            continue
        try:
            ae = json.loads((d / "result.json").read_text()).get("agent_execution") or {}
            a0, a1 = iso_ts(ae["started_at"]), iso_ts(ae["finished_at"])
            steps = _steps(d)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        rep = int(t["replica"]) if str(t.get("replica", "")).strip() else 0
        for x in steps:
            mt = x.get("metrics") or {}
            for rt, dur in reqs.get((rep, mt.get("prompt_tokens"), mt.get("completion_tokens")), []):
                if a0 - 5 <= rt <= a1 + 5:
                    if dur > 0:
                        out.append((dur, mt.get("completion_tokens") or 0))
                    break
    return out


def serving_check(root: Path, new: list, ref: list, reqs: dict, new_name: str, ref_name: str) -> dict:
    s_new, s_ref = request_samples(root, new, reqs), request_samples(root, ref, reqs)
    if not s_new or not s_ref:
        raise SystemExit("serving check: no matched requests (check --requests)")
    tps = {k: statistics.median(c / d for d, c in s) for k, s in ((new_name, s_new), (ref_name, s_ref))}
    dur = {k: statistics.median(d for d, _ in s) for k, s in ((new_name, s_new), (ref_name, s_ref))}
    r_tps, r_dur = tps[new_name] / tps[ref_name], dur[new_name] / dur[ref_name]
    within = abs(r_tps - 1) <= TOL and abs(r_dur - 1) <= TOL
    fast = new_name if tps[new_name] >= tps[ref_name] else ref_name
    slow = ref_name if fast == new_name else new_name
    budget = BUDGET * tps[slow] / tps[fast]
    return dict(n_requests={new_name: len(s_new), ref_name: len(s_ref)}, tok_per_llm_s=tps, median_request_s=dur,
                ratio_tok_per_s=r_tps, ratio_duration=r_dur, tolerance=TOL, within=within, faster_round=fast,
                speed_matched_budget_s=round(budget, 1))


def serving_md(sc: dict) -> list[str]:
    a, b = list(sc["tok_per_llm_s"])
    L = ["## Serving check (computed before any contrast)", "",
         "| round | matched requests | median output tok per LLM-second | median request s |", "|---|---|---|---|"]
    for k in (a, b):
        L.append(f"| {k} | {sc['n_requests'][k]} | {sc['tok_per_llm_s'][k]:.2f} | {sc['median_request_s'][k]:.2f} |")
    L += ["", f"Ratios {a}/{b}: tok/s {sc['ratio_tok_per_s']:.3f}, duration {sc['ratio_duration']:.3f}; tolerance "
          f"+-{100 * sc['tolerance']:.0f}%: " + ("within; contrasts at 900 s only." if sc["within"] else
          f"OUTSIDE; every contrast is also reported with {sc['faster_round']}'s budget shortened to "
          f"{sc['speed_matched_budget_s']:.0f} s.")]
    return L


def at_budget(f, B: float | None):
    """Wrap a per-trial metric (completed / verifier / timeout0) so trials tagged as the faster round count only if
    the agent ended on its own within B agent seconds."""
    if B is None:
        return f

    def g(t):
        if t.get("_fast") and (t.get("agent_secs") in ("", None) or float(t["agent_secs"]) > B):
            return 0.0
        return f(t)
    return g
