"""Registered contrasts of the training-distribution check T2, round c2, with its same-condition reference c2r
(analysis plan amendments 2026-11-30 ~19:30Z, 2026-12-01 ~02:30Z (wording, near-replicate reading) and
2026-12-01 ~07:30Z (c2r: new primary reference, two serving checks, test-retest); post-hoc diagnostic).

    python -I vm/eval/c2_contrasts.py runs/eval/v2/score/c2/trials.csv runs/eval/v2/score/c2r/trials.csv \
        runs/eval/v2/score/e1/trials.csv --trials-root runs/eval/v2 \
        --requests runs/eval/v2/probe/requests.jsonl,runs/eval/v2/probe/requests_r1.jsonl,runs/eval/v2/probe/requests_r2.jsonl \
        --handoff-share <data/sft/o_v2c.meta.json share_trials_with_handoff> \
        --train-info "o_v2: N rows, S optimizer steps; o_v2c: N rows, S optimizer steps" \
        --out runs/eval/v2/score/c2/contrasts

Inputs are score.py trials.csv files: c2 (row o_v2c), c2r (row o_v2, e1's settings re-run one model at a time) and e1
(rows o_v2, base_nothink). Paired over the tasks all four rows scored (the 300 e1 tasks), k=1, task bootstrap (10,000
resamples, seed 0, 95% percentile interval).

- Serving checks first (vm/eval/posthoc_checks.py), each +-5% on output tok per LLM-second and request duration:
  c2 vs c2r (for the primary), c2 vs e1 (for the e1-based contrast), and c2r vs e1 (the test-retest, descriptive).
  A contrast between two rounds whose check is outside the tolerance is also reported at the speed-matched budget:
  the faster round's trials count only if they ended on their own within B = 900 x slower/faster tok/s.
- Completed: as vm/eval/pp_contrasts.py. Primary: completion o_v2c (c2) - o_v2 (c2r). Beside it: o_v2c - o_v2 (e1).
  Secondary: pass (verifier; AgentTimeout or turn cap = 0 beside it) and the gaps to base_nothink (e1, cross-round).
  Descriptive: median agent turns, summarized share, parse-fail per turn, over-length share, completion and pass split
  by whether the trial summarized, training rows and steps.
- Near-replicate reading: o_v2c - o_v2 on pass uses c2r; o_v2c - Base and o_v2 (c2r) - Base use e1's base_nothink and
  are labelled cross-round (o_v2 - Base within e1 beside them).
- Test-retest (descriptive): o_v2 c2r - o_v2 e1 on completion, pass and the over-length share, with the serving ratio.
- Wording of the 2026-12-01 ~02:30Z amendment, applied mechanically on the primary CI lower bound (c2 vs c2r); the
  same rule on the e1-based contrast is printed beside it.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.posthoc_checks import at_budget, load_requests, overlength, serving_check, serving_md  # noqa: E402
from vm.eval.pp_contrasts import boot, capped, completed, fmt, load, timeout_zero, verifier  # noqa: E402

C2R = "o_v2@c2r"
ROUND = {"o_v2c": "c2", C2R: "c2r", "o_v2": "e1", "base_nothink": "e1"}
LABEL = {"o_v2c": "o_v2c (c2)", C2R: "o_v2 (c2r)", "o_v2": "o_v2 (e1)", "base_nothink": "base_nothink (e1)"}
PRIMARY = "o_v2c (c2) - o_v2 (c2r) [primary on completion]"
E1BASED = "o_v2c (c2) - o_v2 (e1)"
RETEST = "o_v2 (c2r) - o_v2 (e1) [test-retest]"
CONTRASTS = ((PRIMARY, "o_v2c", C2R),
             (E1BASED, "o_v2c", "o_v2"),
             ("o_v2c (c2) - base_nothink (e1) [cross-round]", "o_v2c", "base_nothink"),
             ("o_v2 (c2r) - base_nothink (e1) [cross-round]", C2R, "base_nothink"),
             ("o_v2 (e1) - base_nothink (e1)", "o_v2", "base_nothink"),
             (RETEST, C2R, "o_v2"))
CHECKS = (("c2", "c2r"), ("c2", "e1"), ("c2r", "e1"))


def summarized(t):
    return int(t["summarizations"] or 0) > 0


def cut(f, B):
    """f with the trial counted as the faster round at budget B (posthoc_checks.at_budget)."""
    g = at_budget(f, B)
    return lambda t: g({**t, "_fast": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("c2")
    ap.add_argument("c2r")
    ap.add_argument("e1")
    ap.add_argument("--trials-root", default="runs/eval/v2")
    ap.add_argument("--requests", required=True, help="req_probe logs, one per replica, comma list in replica order")
    ap.add_argument("--handoff-share", type=float, default=None,
                    help="share of the T2 teacher trials with at least one summary handoff (o_v2c export meta)")
    ap.add_argument("--train-info", default="", help="training rows and optimizer steps of o_v2 and o_v2c (export meta, training logs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.trials_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = {**load(a.c2, {"o_v2c"}), **{(C2R, t): v for (_, t), v in load(a.c2r, {"o_v2"}).items()},
         **load(a.e1, {"o_v2", "base_nothink"})}
    rows = ["o_v2c", C2R, "o_v2", "base_nothink"]
    tasks = sorted(set.intersection(*({k[1] for k in T if k[0] == r} for r in rows)))
    if not tasks:
        raise SystemExit("no task scored by all four rows")

    # Serving checks, before any contrast. Round -> its trials of the O-family row on these tasks.
    reqs = load_requests([x for x in a.requests.split(",") if x])
    tr = {"c2": [T[("o_v2c", t)] for t in tasks], "c2r": [T[(C2R, t)] for t in tasks], "e1": [T[("o_v2", t)] for t in tasks]}
    sc = {f"{x} vs {y}": serving_check(root, tr[x], tr[y], reqs, x, y) for x, y in CHECKS}
    (out / "serving.json").write_text(json.dumps(sc, indent=1))
    S = []
    for k, v in sc.items():
        S += serving_md(v)[2:] if S else serving_md(v)
        S[-1] = f"{k}: " + S[-1]
        S.append("")
    S[0] = "## Serving checks (computed before any contrast)"
    (out / "serving.md").write_text("\n".join(S) + "\n")

    def check_for(x, y):
        rx, ry = ROUND[x], ROUND[y]
        if rx == ry:
            return None
        for k, v in sc.items():
            if {rx, ry} == set(k.split(" vs ")):
                return v
        raise KeyError((rx, ry))

    rng = random.Random(a.seed)
    res = {"n_tasks": len(tasks), "serving": sc, "train_info": a.train_info, "per_row": {}, "contrasts": {},
           "contrasts_speed_matched": {}}
    L = ["# Training-distribution check T2 (c2) with its same-condition reference (c2r): registered contrasts "
         "(post-hoc diagnostic)", "",
         f"{len(tasks)} tasks, k=1. o_v2c (c2) against o_v2 re-run under e1's settings one model at a time (c2r, the "
         f"primary reference), and against o_v2 and base_nothink from e1. Task bootstrap, {a.boot} resamples, seed "
         f"{a.seed}, 95% percentile interval. Completed = ended by the agent itself (not AgentTimeout, not turn cap).",
         "", f"Training: {a.train_info or '(rows and optimizer steps not supplied)'}", ""] + S + [
         "## Per row (900 s)", "",
         "| row | trials | completed | pass (verifier) | pass (timeout=0) | AgentTimeout | other exceptions | median turns | "
         "summarized share | over-length share | parse-fail / turn |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    split = ["", "| row | summarized | trials | completed | pass (verifier) |", "|---|---|---|---|---|"]
    for r in rows:
        ts = [T[(r, t)] for t in tasks]
        n = len(ts)
        other = {}
        for t in ts:
            if t["exc"] not in ("", "AgentTimeoutError"):
                other[t["exc"]] = other.get(t["exc"], 0) + 1
        pf = sum(int(t["parse_fail_turns"] or 0) for t in ts); tu = sum(int(t["agent_turns"] or 0) for t in ts)
        turns = [int(t["agent_turns"] or 0) for t in ts]
        for t in ts:
            t["_overlen"] = overlength(root, t)
        nol = sum(t["_overlen"] for t in ts)
        d = dict(round=ROUND[r], trials=n, completed=sum(map(completed, ts)) / n, verifier=sum(map(verifier, ts)) / n,
                 timeout0=sum(map(timeout_zero, ts)) / n, agent_timeout=sum(t["exc"] == "AgentTimeoutError" for t in ts),
                 turn_capped=sum(map(capped, ts)), other_exc=other, median_turns=statistics.median(turns),
                 p90_turns=sorted(turns)[int(0.9 * (n - 1))], summarized_share=sum(map(summarized, ts)) / n,
                 overlength_share=nol / n, parse_fail_per_turn=pf / tu if tu else None, by_summarized={})
        for flag in (True, False):
            sub = [t for t in ts if summarized(t) == flag]
            if sub:
                bs = dict(trials=len(sub), completed=sum(map(completed, sub)) / len(sub),
                          verifier=sum(map(verifier, sub)) / len(sub))
                d["by_summarized"][str(flag)] = bs
                split.append(f"| {LABEL[r]} | {'yes' if flag else 'no'} | {len(sub)} | {bs['completed']:.3f} | "
                             f"{bs['verifier']:.3f} |")
            else:
                split.append(f"| {LABEL[r]} | {'yes' if flag else 'no'} | 0 | - | - |")
        res["per_row"][r] = d
        L.append(f"| {LABEL[r]} | {n} | {d['completed']:.3f} | {d['verifier']:.3f} | {d['timeout0']:.3f} | "
                 f"{d['agent_timeout']} | {other or '-'} | {d['median_turns']:g} (p90 {d['p90_turns']}) | "
                 f"{d['summarized_share']:.3f} | {d['overlength_share']:.3f} ({nol}/{n}) | "
                 f"{d['parse_fail_per_turn']:.4f} ({pf}/{tu}) |")
    L += ["", "Completion and pass by whether the trial summarized (descriptive; summarizing is itself an outcome)."] + split

    metrics = (("completed", completed), ("verifier", verifier), ("timeout0", timeout_zero))
    head = ["| contrast | completed | pass (verifier) | pass (timeout=0) |", "|---|---|---|---|"]
    L += ["", "## Contrasts at 900 s", ""] + head
    LB = []
    for lab, x, y in CONTRASTS:
        c = {m: boot([f(T[(x, t)]) - f(T[(y, t)]) for t in tasks], a.boot, rng) for m, f in metrics}
        res["contrasts"][lab] = c
        L.append(f"| {lab} | {fmt(c['completed'])} | {fmt(c['verifier'])} | {fmt(c['timeout0'])} |")
        chk = check_for(x, y)
        if chk is not None and not chk["within"]:
            B, fast = chk["speed_matched_budget_s"], chk["faster_round"]
            fx = {m: (cut(f, B) if ROUND[x] == fast else f) for m, f in metrics}
            fy = {m: (cut(f, B) if ROUND[y] == fast else f) for m, f in metrics}
            cb = {m: boot([fx[m](T[(x, t)]) - fy[m](T[(y, t)]) for t in tasks], a.boot, rng) for m, _ in metrics}
            cb["budget"] = dict(faster_round=fast, B=B)
            res["contrasts_speed_matched"][lab] = cb
            LB.append(f"| {lab} | {fast} at {B:.0f} s | {fmt(cb['completed'])} | {fmt(cb['verifier'])} | "
                      f"{fmt(cb['timeout0'])} |")
    L += ["", "## Contrasts at the speed-matched budget (only between rounds whose serving check is outside +-5%; the "
          "faster round cut at B, the other at 900 s)", ""]
    L += (["| contrast | cut | completed | pass (verifier) | pass (timeout=0) |", "|---|---|---|---|---|"] + LB
          if LB else ["None: every serving check is within tolerance."])

    # Test-retest (descriptive): o_v2 c2r - o_v2 e1.
    ol = boot([float(T[(C2R, t)]["_overlen"]) - float(T[("o_v2", t)]["_overlen"]) for t in tasks], a.boot, rng)
    rt = res["contrasts"][RETEST]
    s_rt = sc["c2r vs e1"]
    res["test_retest"] = dict(completed=rt["completed"], verifier=rt["verifier"], overlength_share=ol,
                              ratio_tok_per_s=s_rt["ratio_tok_per_s"], ratio_duration=s_rt["ratio_duration"])
    L += ["", "## Test-retest: o_v2 c2r - o_v2 e1 (descriptive)", "",
          f"Same adapter and settings, a different round and serving mix (c2r: one model in flight on 2 GPUs; e1: 9 rows "
          f"on 3 GPUs). Completion {fmt(rt['completed'])}, pass (verifier) {fmt(rt['verifier'])}, over-length share "
          f"{fmt(ol)}; serving ratio c2r/e1 tok/s {s_rt['ratio_tok_per_s']:.3f}, duration {s_rt['ratio_duration']:.3f}. "
          "This is the project's first same-model, same-setting repeat across rounds and serving configurations."]

    C = res["contrasts"]
    L += ["", "## Near-replicate reading (descriptive)", "",
          f"o_v2c is a near-replicate of O (a new teacher sample under different context settings plus a new training "
          f"run). On pass (verifier): o_v2c - o_v2 (c2r) {fmt(C[PRIMARY]['verifier'])}; o_v2c - Base "
          f"{fmt(C['o_v2c (c2) - base_nothink (e1) [cross-round]']['verifier'])} beside o_v2 (c2r) - Base "
          f"{fmt(C['o_v2 (c2r) - base_nothink (e1) [cross-round]']['verifier'])} (both cross-round, Base from e1) and "
          f"o_v2 - Base within e1 {fmt(C['o_v2 (e1) - base_nothink (e1)']['verifier'])}. This is the project's first "
          "look at how far an arm moves across a data redraw plus a training run."]

    def wording(prim):
        if prim["lo"] > 0:
            return ("Training on teacher data generated under the eval's context settings reduced non-termination by "
                    f"{100 * prim['est']:.1f} points [{100 * prim['lo']:.1f}, {100 * prim['hi']:.1f}]; o_v2c also differs "
                    "from o_v2 by a new teacher sample and a new training run.")
        hs = f"{100 * a.handoff_share:.0f}%" if a.handoff_share is not None else "X% (share not supplied)"
        return (f"Adding the summary handoffs the teacher produces under the eval's context settings ({hs} of trials) "
                "did not reduce non-termination. Whether longer teacher trajectories would is not tested.")
    W = {"primary (vs c2r)": wording(C[PRIMARY]["completed"]), "beside (vs e1)": wording(C[E1BASED]["completed"])}
    for lab in (PRIMARY, E1BASED):
        if lab in res["contrasts_speed_matched"]:
            k = "primary (vs c2r)" if lab == PRIMARY else "beside (vs e1)"
            W[k + ", speed-matched"] = wording(res["contrasts_speed_matched"][lab]["completed"])
    res["wording"] = W
    L += ["", "## Wording (amendment 2026-12-01 ~02:30Z, applied mechanically; primary reference c2r per ~07:30Z)", ""]
    L += [f"- {k}: {v}" for k, v in W.items()]
    L += ["", "T1 showed the teacher's turn count does not change under the eval's settings (median 9 -> 9), so cause (3) "
          "(short teacher trajectories) is not manipulated. Pass-rate differences are bounds only.",
          "Caveats: post-hoc; c2 and c2r ran on different hours and replica counts (c2r on 2 GPUs while o_v2c trained on "
          "the third; c2 on 3); e1 a different day (load, network); beside replay."]
    for t in T.values():
        t.pop("_overlen", None)
    (out / "contrasts.json").write_text(json.dumps(res, indent=1))
    (out / "contrasts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
