"""Registered contrasts of the presence-penalty check, round pp1 (analysis plan amendments 2026-11-30 ~19:05Z
and 2026-12-01 ~02:30Z, which replaces the wording rules and the pp2 trigger; post-hoc diagnostic).

    python -I vm/eval/pp_contrasts.py runs/eval/v2/score/pp1/trials.csv runs/eval/v2/score/e1/trials.csv \
        --trials-root runs/eval/v2 \
        --requests runs/eval/v2/probe/requests.jsonl,runs/eval/v2/probe/requests_r1.jsonl,runs/eval/v2/probe/requests_r2.jsonl \
        --out runs/eval/v2/score/pp1/contrasts

Inputs are score.py trials.csv files: the pp1 trials (rows base_nothink_pp, o_v2_pp) and the e1 trials (rows
base_nothink, o_v2). Every contrast is paired over the tasks all four rows scored (the 300 e1 tasks), k=1, with a task
bootstrap (10,000 resamples, seed 0, 95% percentile interval). The 1.5 rows are "the card's non-thinking general-task
setting"; presence_penalty 0 follows the papers.

1. Serving check, written out before any contrast (vm/eval/posthoc_checks.py): pooled over both pp1 rows against e1's
   base_nothink and o_v2 on the same tasks, median output tokens per LLM-second and median request duration, +-5%.
   Outside it, every contrast is also reported at a speed-matched budget (the faster round's 900 s shortened by the
   speed ratio).
2. Completed: the agent ended the trial itself (not AgentTimeoutError, not turn-capped; a verifier timeout counts as
   ended; any other exception counts as not completed and is listed). Pass (verifier reward; AgentTimeout or turn cap
   = 0 beside it) and pass-given-completion are reported beside completion.
3. Primary: completion o_v2_pp - o_v2. Secondary: base_nothink_pp - base_nothink; the gap change
   (O_pp - Base_pp) - (O - Base) on completion and on verifier pass, with CIs; parse-fail turns per agent turn.
4. Mechanism (descriptive): per row, the share of trials with >= 1 over-length reply ("Output length exceeded" in the
   final attempt's trial.log), pp1 against e1.
5. Wording rules of the 2026-12-01 ~02:30Z amendment, applied mechanically, and the pp2 trigger: (a) primary CI lower
   bound > 0 AND (b) point estimate of the verifier-pass gap change > 0.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.posthoc_checks import at_budget, load_requests, overlength, serving_check, serving_md  # noqa: E402

PAIRS = {"O": ("o_v2_pp", "o_v2"), "Base": ("base_nothink_pp", "base_nothink")}
DONE_EXC = {"", "VerifierTimeoutError"}


def load(path: str, rows: set) -> dict:
    out = {}
    with open(path, newline="") as f:
        for t in csv.DictReader(f):
            if t["row"] not in rows:
                continue
            if t["reward"] == "":
                raise SystemExit(f"{path}: {t['item']} is not scored (state {t['state']})")
            key = (t["row"], t["task"])
            if key in out:
                raise SystemExit(f"{path}: two trials for {key}")
            out[key] = t
    return out


def capped(t):
    return t.get("turn_capped") == "True"


def completed(t):
    return float(t["exc"] in DONE_EXC and not capped(t))


def verifier(t):
    return float(float(t["reward"]) == 1)


def timeout_zero(t):
    return 0.0 if t["exc"] == "AgentTimeoutError" or capped(t) else verifier(t)


def boot(vals: list, n: int, rng: random.Random, stat=lambda xs: sum(xs) / len(xs)) -> dict:
    k = len(vals)
    bs = sorted(stat([vals[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
    return dict(est=stat(vals), lo=bs[int(0.025 * n)], hi=bs[int(0.975 * n) - 1])


def fmt(r, scale=100, unit=" pts"):
    return f"{scale * r['est']:+.1f} [{scale * r['lo']:+.1f}, {scale * r['hi']:+.1f}]{unit}"


def excl0(r):
    return r["lo"] > 0 or r["hi"] < 0


def pgc_diff(x_vals, y_vals):
    """Pass-given-completion difference x - y as a ratio of sums over (pass, completed) pairs, for a paired bootstrap."""
    pairs = list(zip(x_vals, y_vals))

    def stat(ps):
        cx = sum(p[0][1] for p in ps); cy = sum(p[1][1] for p in ps)
        return (sum(p[0][0] for p in ps) / cx if cx else 0.0) - (sum(p[1][0] for p in ps) / cy if cy else 0.0)
    return pairs, stat


def contrast_block(T, tasks, rows, metrics, nboot, rng, label=""):
    """The five completion/pass contrasts and pass-given-completion differences; returns (results, markdown lines)."""
    res = {}
    L = ["", f"| contrast{label} | completed | pass (verifier) | pass (timeout=0) |", "|---|---|---|---|"]
    defs = (("O_pp - O (primary on completion)", lambda v, t: v["o_v2_pp"][t] - v["o_v2"][t]),
            ("Base_pp - Base", lambda v, t: v["base_nothink_pp"][t] - v["base_nothink"][t]),
            ("(O_pp - Base_pp) - (O - Base)", lambda v, t: (v["o_v2_pp"][t] - v["base_nothink_pp"][t])
             - (v["o_v2"][t] - v["base_nothink"][t])),
            ("O - Base (e1)", lambda v, t: v["o_v2"][t] - v["base_nothink"][t]),
            ("O_pp - Base_pp (pp1)", lambda v, t: v["o_v2_pp"][t] - v["base_nothink_pp"][t]))
    for name, f in metrics:
        v = {r: [f(T[(r, t)]) for t in tasks] for r in rows}
        for lab, g in defs:
            res.setdefault(lab, {})[name] = boot([g(v, i) for i in range(len(tasks))], nboot, rng)
    for c, d in res.items():
        L.append(f"| {c} | {fmt(d['completed'])} | {fmt(d['verifier'])} | {fmt(d['timeout0'])} |")
    comp, ver = dict(metrics)["completed"], dict(metrics)["verifier"]
    L += ["", f"| pass given completion{label} | difference |", "|---|---|"]
    for lab, (x, y) in (("O_pp - O", PAIRS["O"]), ("Base_pp - Base", PAIRS["Base"])):
        pairs, stat = pgc_diff([(ver(T[(x, t)]) * comp(T[(x, t)]), comp(T[(x, t)])) for t in tasks],
                               [(ver(T[(y, t)]) * comp(T[(y, t)]), comp(T[(y, t)])) for t in tasks])
        r = boot(pairs, nboot, rng, stat)
        res[f"pass_given_completion {lab}"] = r
        L.append(f"| {lab} | {fmt(r)} |")
    return res, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pp1")
    ap.add_argument("e1")
    ap.add_argument("--trials-root", default="runs/eval/v2")
    ap.add_argument("--requests", required=True, help="req_probe logs, one per replica, comma list in replica order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.trials_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = {**load(a.pp1, {"o_v2_pp", "base_nothink_pp"}), **load(a.e1, {"o_v2", "base_nothink"})}
    rows = ["o_v2_pp", "o_v2", "base_nothink_pp", "base_nothink"]
    tasks = sorted(set.intersection(*({k[1] for k in T if k[0] == r} for r in rows)))
    if not tasks:
        raise SystemExit("no task scored by all four rows")

    # 1. serving check first, written out before any contrast is computed
    pp_tr = [T[(r, t)] for r in ("o_v2_pp", "base_nothink_pp") for t in tasks]
    e1_tr = [T[(r, t)] for r in ("o_v2", "base_nothink") for t in tasks]
    sc = serving_check(root, pp_tr, e1_tr, load_requests([x for x in a.requests.split(",") if x]), "pp1", "e1")
    (out / "serving.json").write_text(json.dumps(sc, indent=1))
    S = serving_md(sc)
    (out / "serving.md").write_text("\n".join(S) + "\n")
    B = None if sc["within"] else sc["speed_matched_budget_s"]
    for t in (pp_tr if sc["faster_round"] == "pp1" else e1_tr):
        t["_fast"] = True

    rng = random.Random(a.seed)
    res = {"n_tasks": len(tasks), "serving": sc, "per_row": {}, "contrasts": {}}
    L = ["# Presence-penalty check (pp1): registered contrasts (post-hoc diagnostic)", "",
         f"{len(tasks)} tasks, k=1, each _pp row (pp1, presence_penalty 1.5: the card's non-thinking general-task "
         f"setting) against the same row's e1 run (presence_penalty 0, as in the papers); task bootstrap, {a.boot} "
         f"resamples, seed {a.seed}, 95% percentile interval. Completed = ended by the agent itself (not AgentTimeout, "
         "not turn cap).", ""] + S + [
         "", "## Per row (900 s)", "",
         "| row | trials | completed | pass (verifier) | pass (timeout=0) | pass given completion | AgentTimeout | "
         "other exceptions | over-length share | parse-fail / turn |", "|---|---|---|---|---|---|---|---|---|---|"]
    ol = {}
    for r in rows:
        ts = [T[(r, t)] for t in tasks]
        n = len(ts)
        other = {}
        for t in ts:
            if t["exc"] not in ("", "AgentTimeoutError"):
                other[t["exc"]] = other.get(t["exc"], 0) + 1
        ol[r] = [float(overlength(root, t)) for t in ts]
        pf = sum(int(t["parse_fail_turns"] or 0) for t in ts); tu = sum(int(t["agent_turns"] or 0) for t in ts)
        nc = sum(map(completed, ts))
        d = dict(trials=n, completed=nc / n, verifier=sum(map(verifier, ts)) / n,
                 timeout0=sum(map(timeout_zero, ts)) / n,
                 pass_given_completion=(sum(verifier(t) * completed(t) for t in ts) / nc) if nc else None,
                 agent_timeout=sum(t["exc"] == "AgentTimeoutError" for t in ts), turn_capped=sum(map(capped, ts)),
                 other_exc=other, overlength_share=sum(ol[r]) / n, overlength_n=int(sum(ol[r])),
                 parse_fail_turns=pf, agent_turns=tu, parse_fail_per_turn=pf / tu if tu else None)
        res["per_row"][r] = d
        pgc = f"{d['pass_given_completion']:.3f}" if d["pass_given_completion"] is not None else "-"
        L.append(f"| {r} | {n} | {d['completed']:.3f} | {d['verifier']:.3f} | {d['timeout0']:.3f} | {pgc} | "
                 f"{d['agent_timeout']} | {other or '-'} | {d['overlength_share']:.3f} ({d['overlength_n']}/{n}) | "
                 f"{d['parse_fail_per_turn']:.4f} ({pf}/{tu}) |")

    metrics = (("completed", completed), ("verifier", verifier), ("timeout0", timeout_zero))
    c900, Lc = contrast_block(T, tasks, rows, metrics, a.boot, rng)
    res["contrasts"] = c900
    L += ["", "## Contrasts at 900 s"] + Lc

    # parse-fail per turn and over-length share: paired task bootstrap of the differences
    L += ["", "| descriptive difference | parse-fail per turn | over-length share |", "|---|---|---|"]
    for lab, (x, y) in (("O_pp - O", PAIRS["O"]), ("Base_pp - Base", PAIRS["Base"])):
        pairs = [(int(T[(x, t)]["parse_fail_turns"] or 0), int(T[(x, t)]["agent_turns"] or 0),
                  int(T[(y, t)]["parse_fail_turns"] or 0), int(T[(y, t)]["agent_turns"] or 0)) for t in tasks]
        stat = lambda ps: (sum(p[0] for p in ps) / max(1, sum(p[1] for p in ps))  # noqa: E731
                           - sum(p[2] for p in ps) / max(1, sum(p[3] for p in ps)))
        r_pf = boot(pairs, a.boot, rng, stat)
        r_ol = boot([p - q for p, q in zip(ol[x], ol[y])], a.boot, rng)
        res["contrasts"][f"parse_fail_per_turn {lab}"] = r_pf
        res["contrasts"][f"overlength_share {lab}"] = r_ol
        L.append(f"| {lab} | {r_pf['est']:+.4f} [{r_pf['lo']:+.4f}, {r_pf['hi']:+.4f}] | {fmt(r_ol)} |")

    if B is not None:
        mB = tuple((k, at_budget(f, B)) for k, f in metrics)
        cB, LB = contrast_block(T, tasks, rows, mB, a.boot, rng, label=f" ({sc['faster_round']} at {B:.0f} s)")
        res["contrasts_speed_matched"] = cB
        L += ["", f"## Contrasts at the speed-matched budget ({sc['faster_round']} cut at {B:.0f} s, the other round at 900 s)"] + LB

    # wording (amendment 2026-12-01 ~02:30Z)
    def wording(C, tag):
        prim = C["O_pp - O (primary on completion)"]["completed"]
        gap = C["(O_pp - Base_pp) - (O - Base)"]["completed"]
        if prim["lo"] > 0:
            w = (f"A presence penalty of 1.5 mitigates the trained model's non-termination by {100 * prim['est']:.1f} "
                 f"points [{100 * prim['lo']:.1f}, {100 * prim['hi']:.1f}].")
            if gap["lo"] > 0:
                w += (f" Eval sampling mitigates a substantial part of the completion deficit: the O - Base completion "
                      f"gap changes by {fmt(gap)}.")
            elif gap["hi"] < 0:
                w += (f" The O - Base completion gap widens ({fmt(gap)}), so the deficit is not mitigated "
                      "(note: the rule's 'excludes 0' clause fires on the negative side).")
            else:
                w += f" The O - Base completion gap change, {fmt(gap)}, does not exclude 0."
        else:
            w = ("The trained model's non-termination is not changed by a presence penalty of 1.5, which in vLLM "
                 "penalises repetition inside one reply only.")
        return f"{tag}{w}"
    wv = wording(res["contrasts"], "")
    o_ol = res["contrasts"]["overlength_share O_pp - O"]
    prim = res["contrasts"]["O_pp - O (primary on completion)"]["completed"]
    mech = ""
    if prim["est"] > 0 and not o_ol["est"] < 0:
        mech = (" Completion rose while the over-length share did not fall "
                f"({fmt(o_ol)}), so the gain did not come by the expected route.")
    res["wording"] = wv + mech
    if B is not None:
        res["wording_speed_matched"] = wording(res["contrasts_speed_matched"], f"At the speed-matched budget: ")

    # pp2 trigger (evaluated once, here, on the 900 s contrasts)
    gap_v = res["contrasts"]["(O_pp - Base_pp) - (O - Base)"]["verifier"]
    trig_a, trig_b = prim["lo"] > 0, gap_v["est"] > 0
    res["pp2_trigger"] = dict(a_primary_lo=prim["lo"], a=trig_a, b_gap_change_verifier_est=gap_v["est"], b=trig_b,
                              triggered=trig_a and trig_b)
    L += ["", "## Wording (amendment 2026-12-01 ~02:30Z, applied mechanically)", "", res["wording"]]
    if B is not None:
        L += ["", res["wording_speed_matched"]]
    L += ["", "Completion is read beside pass and pass-given-completion: completion also rises if the agent declares "
          "completion earlier. Between two pp=0 rounds the completion gap change moved +12.0 [+1.3, +22.7] at n=150 "
          "with no change of setting. Pass-rate differences are bounds only.",
          "", f"pp2 trigger: (a) primary completion CI lower bound {100 * prim['lo']:+.1f} > 0: {trig_a}; (b) verifier-pass "
          f"gap change point estimate {100 * gap_v['est']:+.1f} > 0: {trig_b} -> "
          + ("TRIGGERED" if trig_a and trig_b else "NOT triggered") + ".",
          "", "Caveats: post-hoc; a different day from e1 (load, network); same server type, 3 replicas at 8 each as e1, "
          "but pp1 has 2 rows in flight where e1 had 9; beside replay."]
    (out / "contrasts.json").write_text(json.dumps(res, indent=1))
    (out / "contrasts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
