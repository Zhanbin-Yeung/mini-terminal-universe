"""T1 report: the teacher under the student eval's context settings against teacher reference round 1, paired over the
300 e1 tasks (analysis plan amendment 2026-11-30 ~19:30Z; post-hoc diagnostic, descriptive). The two arms are the
runs/teacher_ref/heldout_r1 and heldout_r1c outputs of pipeline/teacher_ref.py (ref-run, capped-run --set t1).

    python3 -I vm/eval/t1_report.py     # writes runs/teacher_ref/heldout_r1c/report.{md,json}

Completed, pass and the task bootstrap are the code of vm/eval/pp_contrasts.py. Turns = Harbor's n_episodes.
Cost: Harbor's list cost, and the peak-aware cost (docs/pricing.md: 2x for a trial whose agent starts 01-04Z or
06-10Z, Monday to Friday; holidays not modelled).
"""
import glob
import json
import os
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vm.eval.pp_contrasts import boot, completed, fmt, timeout_zero, verifier  # noqa: E402

REF = ROOT / "runs/teacher_ref"
ARMS = {"r1 (reference)": "heldout_r1", "r1c (student context)": "heldout_r1c"}
OVER = "ERROR!! NONE of the actions you just requested were performed because you exceeded"


def peak_factor(started_at: str) -> float:
    t = datetime.fromisoformat(started_at.replace("Z", "+00:00")).astimezone(timezone.utc)
    return 2.0 if t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10) else 1.0


def trial_cost(r: dict) -> tuple[float, float]:
    usd = (r.get("agent_result") or {}).get("cost_usd") or 0
    start = (r.get("agent_execution") or {}).get("started_at") or r["started_at"]
    return usd, usd * peak_factor(start)


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load(name):
    out = {}
    for f in glob.glob(str(REF / name / "c*/jobs/o/*/result.json")):
        r = json.load(open(f))
        if not r.get("finished_at"):
            continue
        task = os.path.basename(r["task_id"]["path"])
        assert task not in out, f"two finished trials for {task}"
        d, a = os.path.dirname(f), r.get("agent_result") or {}
        m, ae = a.get("metadata") or {}, r.get("agent_execution") or {}
        hist = [json.load(open(p))["messages"] for p in glob.glob(f"{d}/agent/mtu_segment-*.json")
                if p.endswith(("-summarize.json", "-unwind.json"))] + [m.get("all_messages") or []]
        out[task] = dict(
            exc=(r.get("exception_info") or {}).get("exception_type") or "",
            reward=((r.get("verifier_result") or {}).get("rewards") or {}).get("reward", 0),
            turns=m.get("n_episodes"), summ=m.get("summarization_count") or 0,
            summ_ok=len(glob.glob(f"{d}/agent/trajectory.summarization-*-answers.json")),
            over=sum(x["role"] == "user" and (x["content"] or "").startswith(OVER) for h in hist for x in h),
            secs=ts(ae["finished_at"]) - ts(ae["started_at"]) if ae.get("finished_at") else None,
            cost=a.get("cost_usd"), peak_cost=trial_cost(r)[1], tok_in=a.get("n_input_tokens") or 0, tok_out=a.get("n_output_tokens") or 0)
    return out


def main():
    data = {arm: load(d) for arm, d in ARMS.items()}
    (a, b) = ARMS
    tasks = sorted(data[a])
    assert len(tasks) == 300 and sorted(data[b]) == tasks, f"{len(data[a])} / {len(data[b])} finished trials"
    rng = random.Random(0)
    res = {"n_tasks": len(tasks), "per_arm": {}, "paired r1c - r1": {}}
    L = ["# T1: teacher under the student eval's context settings (post-hoc diagnostic, descriptive)", "",
         "300 e1 tasks, k=1, V4.1-Flash with thinking disabled. r1c adds summarization (threshold 8,000), Qwen token "
         "count, max input 40,960 and max_tokens 8,192. The teacher decodes through the API, so its speed under the "
         "900 s clock differs from the students'.", "",
         "| arm | completed | pass (verifier) | pass (timeout=0) | AgentTimeout | other exceptions | turns median (p90) | "
         "summarized | over-length replies (trials) | median agent s | cost USD, Harbor list | cost USD, peak-aware |",
         "|" + "---|" * 12]
    for arm in ARMS:
        t = [data[arm][k] for k in tasks]
        n = len(t)
        turns = sorted(x["turns"] for x in t if x["turns"] is not None)
        other = {}
        for x in t:
            if x["exc"] not in ("", "AgentTimeoutError"):
                other[x["exc"]] = other.get(x["exc"], 0) + 1
        d = dict(completed=sum(map(completed, t)) / n, verifier=sum(map(verifier, t)) / n,
                 timeout0=sum(map(timeout_zero, t)) / n, agent_timeout=sum(x["exc"] == "AgentTimeoutError" for x in t),
                 other_exc=other, turns_known=len(turns), median_turns=statistics.median(turns),
                 p90_turns=turns[int(0.9 * (len(turns) - 1))], summarized=sum(x["summ"] > 0 for x in t),
                 summarized_completed=sum(x["summ_ok"] > 0 for x in t), handoffs=sum(x["summ"] for x in t),
                 over_length_trials=sum(x["over"] > 0 for x in t), over_length_turns=sum(x["over"] for x in t),
                 median_agent_secs=statistics.median(x["secs"] for x in t if x["secs"] is not None),
                 cost_usd=sum(x["cost"] or 0 for x in t), cost_usd_peak_aware=sum(x["peak_cost"] for x in t),
                 cost_missing=sum(x["cost"] is None for x in t),
                 input_tokens=sum(x["tok_in"] for x in t), output_tokens=sum(x["tok_out"] for x in t))
        res["per_arm"][arm] = d
        L.append(f"| {arm} | {d['completed']:.3f} | {d['verifier']:.3f} | {d['timeout0']:.3f} | {d['agent_timeout']} | "
                 f"{other or '-'} | {d['median_turns']:g} ({d['p90_turns']}) | {d['summarized']} ({d['summarized'] / n:.1%}) | "
                 f"{d['over_length_turns']} ({d['over_length_trials']}) | {d['median_agent_secs']:.0f} | {d['cost_usd']:.2f} | "
                 f"{d['cost_usd_peak_aware']:.2f} |")
    L += ["", "Paired over tasks, r1c - r1, 10,000 task bootstrap resamples, seed 0, 95% percentile interval:", "",
          "| measure | difference |", "|---|---|"]
    for name, f in (("completed", completed), ("pass (verifier)", verifier), ("pass (timeout=0)", timeout_zero)):
        r = boot([f(data[b][k]) - f(data[a][k]) for k in tasks], 10000, rng)
        res["paired r1c - r1"][name] = r
        L.append(f"| {name} | {fmt(r)} |")
    L += ["", "Pass with and without summarization (r1c). Which trials summarize is not random (long trials do), so the "
          "same tasks' r1 pass rate is shown beside each group:", "",
          "| r1c group | tasks | r1c pass | r1 pass, same tasks | r1c completed | r1c median turns |", "|---|---|---|---|---|---|"]
    res["by_summarization"] = {}
    for label, keep in (("at least one summarization", lambda x: x["summ"] > 0), ("none", lambda x: x["summ"] == 0)):
        s = [k for k in tasks if keep(data[b][k])]
        d = dict(tasks=len(s), r1c_pass=sum(verifier(data[b][k]) for k in s) / len(s),
                 r1_pass_same_tasks=sum(verifier(data[a][k]) for k in s) / len(s),
                 r1c_completed=sum(completed(data[b][k]) for k in s) / len(s),
                 r1c_median_turns=statistics.median(data[b][k]["turns"] for k in s if data[b][k]["turns"] is not None))
        res["by_summarization"][label] = d
        L.append(f"| {label} | {d['tasks']} | {d['r1c_pass']:.3f} | {d['r1_pass_same_tasks']:.3f} | "
                 f"{d['r1c_completed']:.3f} | {d['r1c_median_turns']:g} |")
    c = res["per_arm"][b]
    L += ["", f"Handoffs in r1c: {c['handoffs']} (Harbor's count, failed attempts included); trials with a completed one: "
          f"{c['summarized_completed']}.", "",
          f"Output cap: r1 {res['per_arm'][a]['over_length_turns']} over-length replies (cut off and asked again), r1c "
          f"{c['over_length_turns']}. r1 sent no max_tokens, yet it was cut off too: no recorded turn of either arm "
          "exceeds 8,192 completion tokens and the cut-off replies are 29,000-39,000 characters, so the API's default "
          "limit evidently was about the same (inference). The 8,192 setting therefore barely differs between the arms. "
          "The re-ask message names the harness's limit (393,216 tokens in r1, 40,960 in r1c, as for the students), not "
          "the cap that bound. The training export masks the cut-off turns (mark_rejected).", "",
          "Cost is Harbor's per-trial figure at list price; peak-aware cost doubles trials whose agent starts in a weekday "
          f"peak window (docs/pricing.md). Trials without a cost: r1 {res['per_arm'][a]['cost_missing']}, r1c "
          f"{c['cost_missing']}. Completed = ended by the agent itself (a verifier timeout counts as ended).", ""]
    out = REF / "heldout_r1c"
    (out / "report.md").write_text("\n".join(L))
    (out / "report.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
