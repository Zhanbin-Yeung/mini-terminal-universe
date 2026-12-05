"""Score stage-3 eval items: per-trial rows, per-row pass rates, task x row matrix, paired bootstrap.

    python -I vm/eval/score.py runs/eval/v2/schedules/heldout_e1.csv runs/eval/v2/schedules/heldout_e2.csv \
        --trials-root runs/eval/v2 --out runs/eval/v2/score/e1e2 \
        --requests runs/eval/v2/probe/requests.jsonl,runs/eval/v2/probe/requests_r1.jsonl,runs/eval/v2/probe/requests_r2.jsonl

Writes to --out (default runs/eval/v2/score/<suite>/primary, or .../with_superseded):
- trials.csv     one row per schedule item: final attempt, reward, exception, overflow, suspect/infra re-run counts.
                 Pending items are listed with state=pending and are excluded from every rate.
- rows.csv       per (row, batch): items, finished, pass rate (trial-level), task-level mean, exception counts.
- matrix.csv     task x row: mean pass over that row's finished runs in its PRIMARY batch (the first batch the row
                 appears in), plus the task's strata. This is the bootstrap hand-off.
- finished.csv, finished_pairs.json/.md: descriptive (post-interim-look 2026-11-26) finished share, pass given
                 finished, harness warning and JSON parse-failure rates per turn; see finished_outputs().
- bootstrap.json and bootstrap.md: paired bootstrap over tasks (resamples tasks; each task's score is its mean over
                 runs) for rows.json headline_pairs, the retention ratios, and the drift of any row that appears in more
                 than one batch (anchor). Only tasks with >= 1 finished run in both rows enter a pair; n is reported.
- stage 4 (rows.json "pairs", analysis plan amendment 2026-11-27 ~17:30Z), in bootstrap.json/.md:
  - pairs: each side is the row's task mean over its runs in the pair's rounds; paired bootstrap over tasks.
  - precision: per pair, from round 1 (e1) only: SD of the per-task differences, then the 95% half-width
                 1.96 * SD / sqrt(n) and the minimum detectable gap (two-sided 5%, 80% power) 2.80 * SD / sqrt(n), at
                 the round-1 n and projected to the pair's planned_tasks.
  - retention_v2: (R - Base) / (O - Base), only if the G1 pair's CI lower bound is above 0.
- diagnostics.csv (descriptive): per (row, batch) and per (row, ALL): completion (finished) rate x pass rate given
                 completion, plus the pass rate without completion (the verifier also scores timed-out trials), format-warning and parse-failure rates per turn and per trial, completed summarizations
                 (mean, share of trials with >= 1), and the pass rate split by >= 1 completed summarization vs none.
Scoring: done -> reward (agent exceptions 0); suspect_twice -> 0. An item left unresolved after its infra re-runs
excludes its (batch, task, run) from EVERY row of that batch (excluded.json; trials.csv excluded=True), not just its
own. (Keyed by batch since stage 4: run indices restart at 0 in each round, and a fallback round 2 repeats tasks.)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vm.eval.common import ROOT, item_state, load_rows, read_schedule  # noqa: E402

TRIAL_FIELDS = ["item", "suite", "batch", "row", "model", "task", "run", "state", "cls", "final_attempt", "n_attempts",
                "n_suspect_reruns", "n_infra_reruns", "excluded", "reward", "exc", "overflow", "ctrf", "net_signature", "turns",
                "n_input_tokens", "n_output_tokens", "served_model", "started_at", "finished_at", "agent_secs", "llm_secs",
                "llm_matched_turns", "env_secs", "period", "finished", "agent_turns", "warn_turns", "parse_fail_turns", "windows", "summarizations", "summarizations_ok", "replica",
                "n_episodes", "turn_capped"]
# Terminus-2 (JSON parser) feedback in the observation of the agent step it answers
WARN_MARK = "Previous response had warnings"
PARSE_FAIL_MARK = "Previous response had parsing errors"
# Harbor's Terminus-2 substitutes this text for the model's reply when a context-overflow fallback call itself
# fails. The parse error that follows is the harness's, not the model's, so such steps are not parse failures
# (fixed 2026-12-01; before that, 155 such turns were counted, 84 of them in p1h r1plus_v2).
HARNESS_PLACEHOLDER = "Technical difficulties. Please continue with the task."


def iso_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def strata() -> dict:
    out = {}
    # stage 4: near-duplicate strata of all 600 tasks against the 1,092 training seeds (analysis/near_dup.py, keyed by
    # clean_dir; sha256 c050a324...). It replaces the 2026-11-25 file of round 1 vs the first run's seeds.
    with open(ROOT / "data/sets/heldout600_nearest_seed_v2.csv", newline="") as f:
        for r in csv.DictReader(f):
            out[r["heldout_clean_dir"]] = dict(subset=r["heldout_subset"], domain=r["heldout_domain"],
                                               set_batch=r["heldout_batch"], tercile_within_domain=r["tercile_within_domain"],
                                               tercile_raw=r["tercile_global"], task_round=r["heldout_round"])
    return out


def boot_pair(a: dict, b: dict, tasks: list, n: int, rng: random.Random) -> dict:
    """Paired difference mean(a) - mean(b) over tasks; a, b map task -> task score."""
    d = [a[t] - b[t] for t in tasks]
    k = len(d)
    est = sum(d) / k
    bs = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return dict(n_tasks=k, a_mean=sum(a[t] for t in tasks) / k, b_mean=sum(b[t] for t in tasks) / k, diff=est,
                lo=bs[int(0.025 * n)], hi=bs[int(0.975 * n) - 1])


def boot_retention(r: dict, o: dict, base: dict, tasks: list, n: int, rng: random.Random) -> dict:
    """(R - Base) / (O - Base) with a task bootstrap CI; reported only if the O - Base CI excludes 0."""
    k = len(tasks)
    def ratio(idx):
        num = sum(r[tasks[i]] - base[tasks[i]] for i in idx); den = sum(o[tasks[i]] - base[tasks[i]] for i in idx)
        return num / den if den else float("nan")
    est = ratio(range(k))
    bs = sorted(x for x in (ratio([rng.randrange(k) for _ in range(k)]) for _ in range(n)) if x == x)
    return dict(n_tasks=k, ratio=est, lo=bs[int(0.025 * len(bs))] if bs else None,
                hi=bs[int(0.975 * len(bs)) - 1] if bs else None, n_valid_resamples=len(bs))


Z95, Z_MDG = 1.96, 1.96 + 0.8416   # two-sided 5%; 80% power


def pooled(T, row, batches, keep=lambda t: True, val=lambda t: t["reward"]):
    """task -> mean of val over the row's scored trials in the given batches that pass keep"""
    v = defaultdict(list)
    for t in T:
        if t["row"] == row and t["batch"] in batches and t["reward"] is not None and keep(t):
            v[t["task"]].append(val(t))
    return {k: sum(x) / len(x) for k, x in v.items()}


def precision(a: dict, b: dict, planned: int) -> dict | None:
    """Precision of a paired difference from per-task scores (round 1): SD of differences, half-width and minimum
    detectable gap at the observed n and projected to planned tasks."""
    c = sorted(set(a) & set(b))
    if len(c) < 3:
        return None
    sd = statistics.stdev([a[t] - b[t] for t in c])
    at = lambda n: dict(n=n, half_width=round(Z95 * sd / n ** 0.5, 4), min_detectable_gap=round(Z_MDG * sd / n ** 0.5, 4))  # noqa: E731
    return dict(sd_diff=round(sd, 4), observed=at(len(c)), planned=at(planned))


def diagnostics(T, out):
    """Descriptive per-row diagnostics (stage 4): diagnostics.csv per (row, batch) and per (row, ALL)."""
    groups = defaultdict(list)
    for t in T:
        if t["reward"] is not None:
            groups[(t["row"], t["batch"])].append(t); groups[(t["row"], "ALL")].append(t)
    rate = lambda n, d: round(n / d, 4) if d else ""  # noqa: E731
    D = []
    for (row, batch), sc in sorted(groups.items()):
        fin = [t for t in sc if t["finished"]]
        tr = [t for t in sc if t["agent_turns"]]
        turns = sum(t["agent_turns"] for t in tr)
        sm = [t for t in sc if t["summarizations_ok"] is not None]
        s1 = [t for t in sm if t["summarizations_ok"] >= 1]; s0 = [t for t in sm if t["summarizations_ok"] == 0]
        cr, pgc = rate(len(fin), len(sc)), rate(sum(t["reward"] == 1 for t in fin), len(fin))
        D.append(dict(row=row, batch=batch, scored=len(sc), pass_rate=rate(sum(t["reward"] == 1 for t in sc), len(sc)),
                      completion_rate=cr, pass_given_completion=pgc,
                      completion_x_pass_given_completion=round(cr * pgc, 4) if cr != "" and pgc != "" else "",
                      # the verifier also runs after an agent exception (e.g. a timeout), so such trials can pass:
                      # pass_rate = completion x pass|completion + (1 - completion) x pass|no completion
                      pass_given_no_completion=rate(sum(t["reward"] == 1 for t in sc if not t["finished"]),
                                                    sum(not t["finished"] for t in sc)),
                      trials_with_trajectory=len(tr), agent_turns=turns,
                      format_warning_rate_per_turn=rate(sum(t["warn_turns"] for t in tr), turns),
                      trials_with_format_warning=rate(sum(t["warn_turns"] > 0 for t in tr), len(tr)),
                      parse_fail_rate_per_turn=rate(sum(t["parse_fail_turns"] for t in tr), turns),
                      trials_with_parse_fail=rate(sum(t["parse_fail_turns"] > 0 for t in tr), len(tr)),
                      summarizations_ok_mean=round(statistics.mean(t["summarizations_ok"] for t in sm), 3) if sm else "",
                      summarization_attempts_mean=round(statistics.mean(t["summarizations"] or 0 for t in sm), 3) if sm else "",
                      share_with_summarization=rate(len(s1), len(sm)),
                      n_with_summarization=len(s1), pass_with_summarization=rate(sum(t["reward"] == 1 for t in s1), len(s1)),
                      n_without_summarization=len(s0), pass_without_summarization=rate(sum(t["reward"] == 1 for t in s0), len(s0))))
    if D:
        with open(out / "diagnostics.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(D[0])); w.writeheader(); w.writerows(D)


def finished_outputs(T, by, primary, rows_order, cfg, a, out):
    """Descriptive (post-interim-look, 2026-11-26): finished share, pass given finished, harness feedback rates.
    finished.csv per (row, batch); finished_pairs.json/.md per headline pair, paired over tasks:
    finished share on tasks both rows scored; pass-given-finished on tasks where BOTH rows have >= 1 finished run
    (task score = mean reward over that row's finished runs). Rates per turn are pooled: sum(flagged turns) /
    sum(agent turns) over scored trials with a trajectory."""
    F = []
    for (row, batch), ts in sorted(by.items()):
        sc = [t for t in ts if t["reward"] is not None]
        fin = [t for t in sc if t["finished"]]
        tr = [t for t in sc if t["agent_turns"]]
        turns = sum(t["agent_turns"] for t in tr)
        F.append(dict(row=row, batch=batch, scored=len(sc), finished=len(fin),
                      finished_share=round(len(fin) / len(sc), 4) if sc else "",
                      pass_given_finished=round(sum(t["reward"] == 1 for t in fin) / len(fin), 4) if fin else "",
                      unfinished_overflow=sum(t["exc"] == "ContextLengthExceededError" for t in sc),
                      unfinished_timeout=sum(t["exc"] == "AgentTimeoutError" for t in sc),
                      unfinished_other=sum(bool(t["exc"]) and t["exc"] not in ("ContextLengthExceededError", "AgentTimeoutError") for t in sc),
                      unfinished_suspect_twice=sum(t["cls"] == "suspect_twice" for t in sc),
                      trials_with_trajectory=len(tr), agent_turns=turns,
                      warn_rate_per_turn=round(sum(t["warn_turns"] for t in tr) / turns, 4) if turns else "",
                      parse_fail_rate_per_turn=round(sum(t["parse_fail_turns"] for t in tr) / turns, 4) if turns else "",
                      trials_with_any_parse_fail=sum(t["parse_fail_turns"] > 0 for t in tr)))
    if F:
        with open(out / "finished.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(F[0])); w.writeheader(); w.writerows(F)
    fs, pf = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for t in T:
        if t["reward"] is None or t["batch"] != primary.get(t["row"]):
            continue
        fs[t["row"]][t["task"]].append(float(bool(t["finished"])))
        if t["finished"]:
            pf[t["row"]][t["task"]].append(t["reward"])
    mean = lambda d: {k: sum(v) / len(v) for k, v in d.items()}  # noqa: E731
    rng = random.Random(a.seed + 1)
    res = []
    for ra, rb in cfg["headline_pairs"]:
        if ra not in fs or rb not in fs:
            continue
        e = dict(a=ra, b=rb)
        x, y = mean(fs[ra]), mean(fs[rb]); c = sorted(set(x) & set(y))
        if len(c) >= 2:
            e["finished_share"] = boot_pair(x, y, c, a.boot, rng)
        x, y = mean(pf[ra]), mean(pf[rb]); c = sorted(set(x) & set(y))
        if len(c) >= 2:
            e["pass_given_finished"] = boot_pair(x, y, c, a.boot, rng)
        res.append(e)
    (out / "finished_pairs.json").write_text(json.dumps(res, indent=1))
    pct = lambda v: f"{100 * v:+.1f}"  # noqa: E731
    L = ["# finished share and pass given finished (descriptive, post-interim-look 2026-11-26)", "",
         "| a | b | measure | tasks | a | b | a - b | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for e in res:
        for m in ("finished_share", "pass_given_finished"):
            if m in e:
                p = e[m]
                L.append(f"| {e['a']} | {e['b']} | {m} | {p['n_tasks']} | {100 * p['a_mean']:.1f} | {100 * p['b_mean']:.1f} | "
                         f"{pct(p['diff'])} | [{pct(p['lo'])}, {pct(p['hi'])}] |")
    (out / "finished_pairs.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schedules", nargs="+")
    ap.add_argument("--trials-root", default=str(ROOT / "runs/eval/v2"))
    ap.add_argument("--out", default="")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--include-superseded", action="store_true",
                    help="alternative view: score archived (superseded) attempts as if they had not been superseded")
    ap.add_argument("--periods", default="",
                    help="comma list of label=ISO-start for timeout-share-by-period, e.g. pre=2026-11-26T04:00:00Z,n32=...")
    ap.add_argument("--requests", default="", help="req_probe logs (JSONL) for per-trial LLM time: a comma list, one per "
                    "vLLM replica in replica-index order (drive.py --base-url order)")
    ap.add_argument("--windows", default="",
                    help="comma list of label=ISO-start/ISO-end server-state windows; a trial is in a window if its agent "
                         "run overlapped it (windows.csv, trials.csv column windows)")
    a = ap.parse_args()
    cfg = load_rows()
    items = [it for s in a.schedules for it in read_schedule(s)]
    suites = {it["suite"] for it in items}
    if len(suites) != 1:
        raise SystemExit("score one suite at a time")
    suite = suites.pop()
    out = Path(a.out or ROOT / f"runs/eval/v2/score/{suite}" / ("with_superseded" if a.include_superseded else "primary"))
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(a.trials_root) / suite / "trials"

    T = []
    for it in items:
        st = item_state(tdir, it["item"], suite, include_superseded=a.include_superseded)
        f = st["facts"] or {}
        state = st["state"] if st["state"] != "run" else "pending"
        reward = None
        if state == "done":
            reward = 0.0 if st["cls"] == "suspect_twice" else f["reward"]
        n_att = len(list(tdir.glob(it["item"] + ".a*")))
        T.append(dict(item=it["item"], suite=suite, batch=it["batch"], row=it["row"], model=it["model"], task=it["task"],
                      run=it["run"], state=state, cls=st["cls"] or "", final_attempt=st["final"].name if st["final"] else "",
                      n_attempts=n_att, n_suspect_reruns=st["n_suspect"], n_infra_reruns=st["n_infra"], reward=reward,
                      exc=f.get("exc", ""), overflow=f.get("overflow", ""), ctrf=f.get("ctrf", ""),
                      net_signature=f.get("net_signature", ""), turns=f.get("turns"), n_input_tokens=f.get("n_input_tokens"),
                      n_output_tokens=f.get("n_output_tokens"), served_model=f.get("model_name"),
                      started_at=f.get("started_at"), finished_at=f.get("finished_at")))
    # per-trial timing: agent time from result.json; LLM time from the req_probe log, matched to the trajectory's
    # per-turn (prompt_tokens, completion_tokens) within the trial's agent window; env time = agent - LLM
    # with several replicas, log i is replica i's proxy; a trial's turns are matched in its own replica's log
    reqs = defaultdict(list)
    for rep, path in enumerate(x for x in a.requests.split(",") if x):
        for line in open(path):
            r = json.loads(line)
            u = r.get("usage") or {}
            if "dur" in r and u:
                reqs[(rep, u.get("prompt_tokens"), u.get("completion_tokens"))].append((r["t"], r["dur"]))
    periods = sorted(((iso_ts(v), k) for k, v in (x.split("=", 1) for x in a.periods.split(",") if x)), reverse=True)
    windows = [(k, iso_ts(v.split("/")[0]), iso_ts(v.split("/")[1])) for k, v in (x.split("=", 1) for x in a.windows.split(",") if x)]
    for t, it in zip(T, items):
        t.update(agent_secs=None, llm_secs=None, llm_matched_turns=None, env_secs=None, period="",
                 agent_turns=None, warn_turns=None, parse_fail_turns=None, windows="", summarizations=None, summarizations_ok=None,
                 replica="", n_episodes=None, turn_capped=False)
        # finished: the agent ended on its own (no exception of any kind: overflow, timeout, TerminalLost, ...) and the
        # verifier result is usable (not suspect twice); descriptive, post-interim-look 2026-11-26
        t["finished"] = (t["reward"] is not None and not t["exc"] and t["cls"] != "suspect_twice") if t["state"] == "done" else None
        if not t["final_attempt"]:
            continue
        d = (tdir if (tdir / t["final_attempt"]).exists() else tdir.parent / "superseded") / t["final_attempt"]
        try:   # replica index from the driver's trial config (absent before the 2026-11-28 replica switch: replica 0)
            tcfg = json.loads((tdir.parent / "configs" / f"{t['final_attempt']}.json").read_text())
            t["replica"] = tcfg.get("mtu_replica", 0)
            max_turns = tcfg["agent"]["kwargs"].get("max_turns")
        except (OSError, ValueError, KeyError):
            t["replica"], max_turns = "", None
        try:
            r = json.loads((d / "result.json").read_text())
            ae = r.get("agent_execution") or {}
            a0, a1 = iso_ts(ae["started_at"]), iso_ts(ae["finished_at"])
            t["agent_secs"] = round(a1 - a0, 1)
            t["period"] = next((k for p0, k in periods if iso_ts(r["started_at"]) >= p0), "")
            t["windows"] = " ".join(k for k, w0, w1 in windows if a0 <= w1 and a1 >= w0)
            # Harbor's count includes failed attempts (e.g. a summary cut by the context limit); a completed one leaves
            # its answers file
            t["summarizations"] = ((r.get("agent_result") or {}).get("metadata") or {}).get("summarization_count")
            t["summarizations_ok"] = len(list(d.glob("agent/trajectory.summarization-*-answers.json")))
            # Terminus-2 turn cap (round p1h: max_turns 500). A trial that used every turn without an exception was
            # stopped by the cap: a forced stop like the agent clock, so it is not `finished` (decision 2026-11-29).
            t["n_episodes"] = ((r.get("agent_result") or {}).get("metadata") or {}).get("n_episodes")
            if max_turns and not t["exc"] and t["n_episodes"] is not None and t["n_episodes"] >= max_turns:
                t["turn_capped"] = True
                t["finished"] = False if t["finished"] is not None else None
        except (OSError, ValueError, KeyError, TypeError):
            continue
        # with summarization on, the main agent's turns are split over trajectory.json and trajectory.cont-N.json, and
        # each summarization adds three subagent files (trajectory.summarization-K-{summary,questions,answers}.json).
        # Copied context steps (is_copied_context) are skipped so no turn is counted twice. Subagent calls count as
        # LLM time but not as agent turns.
        def agent_steps(paths):
            out_ = []
            for pth in paths:
                out_ += [x for x in json.loads(pth.read_text())["steps"]
                         if x.get("source") == "agent" and not x.get("is_copied_context")]
            return out_
        try:
            conts = sorted(d.glob("agent/trajectory.cont-*.json"), key=lambda x: int(x.name.split("-")[1].split(".")[0]))
            steps = agent_steps([d / "agent/trajectory.json"] + conts)
            sub_steps = agent_steps(sorted(d.glob("agent/trajectory.summarization-*.json")))
        except (OSError, ValueError, KeyError):
            continue
        obs = [json.dumps(x.get("observation") or "") for x in steps]
        t.update(agent_turns=len(steps), warn_turns=sum(WARN_MARK in o for o in obs),
                 parse_fail_turns=sum(PARSE_FAIL_MARK in o for x, o in zip(steps, obs)
                                      if (x.get("message") or "") != HARNESS_PLACEHOLDER))
        if not reqs:
            continue
        llm = 0.0; m = 0
        for x in steps + sub_steps:
            mt = x.get("metrics") or {}
            for (rt, dur) in reqs.get((t["replica"] or 0, mt.get("prompt_tokens"), mt.get("completion_tokens")), []):
                if a0 - 5 <= rt <= a1 + 5:
                    llm += dur; m += 1
                    break
        t.update(llm_secs=round(llm, 1), llm_matched_turns=f"{m}/{len(steps) + len(sub_steps)}", env_secs=round(t["agent_secs"] - llm, 1))
    if periods:
        P = defaultdict(lambda: [0, 0, 0])
        for t in T:
            if t["reward"] is None or not t["period"]:
                continue
            k = P[(t["row"], t["period"])]; k[0] += 1; k[1] += t["exc"] == "AgentTimeoutError"; k[2] += t["reward"] == 1
        with open(out / "periods.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["row", "period", "trials", "timeout_share", "pass_share"])
            for (row, per), (n, to, ps) in sorted(P.items()):
                w.writerow([row, per, n, round(to / n, 3), round(ps / n, 3)])

    if windows:
        W = defaultdict(list)
        for t in T:
            if t["reward"] is None:
                continue
            for k in (t["windows"].split() or ["outside"]):
                W[(t["row"], k)].append(t); W[("ALL", k)].append(t)
        with open(out / "windows.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["row", "window", "trials", "timeout_share", "overflow_share", "env_s_per_turn"])
            for (row, k), v in sorted(W.items()):
                tv = [t for t in v if t["env_secs"] is not None and t["agent_turns"]]
                turns = sum(t["agent_turns"] for t in tv)
                w.writerow([row, k, len(v), round(sum(t["exc"] == "AgentTimeoutError" for t in v) / len(v), 3),
                            round(sum(t["exc"] == "ContextLengthExceededError" for t in v) / len(v), 3),
                            round(sum(t["env_secs"] for t in tv) / turns, 2) if turns else ""])

    # a (batch, task, run) left unresolved by infra failures in any row is excluded from every row of that batch
    # (decision 2026-11-25; keyed by batch since stage 4)
    excluded = {(t["batch"], t["task"], t["run"]) for t in T if t["state"] == "unresolved"}
    for t in T:
        if (t["batch"], t["task"], t["run"]) in excluded:
            t["excluded"] = True
            t["reward"] = None
            t["finished"] = None
        else:
            t["excluded"] = False
    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, TRIAL_FIELDS); w.writeheader(); w.writerows(T)

    # served-model check: the model Harbor recorded must be the row's model
    bad = [t["item"] for t in T if t["served_model"] and t["served_model"] != f"hosted_vllm/{t['model']}"]
    if bad:
        print(f"WARNING: {len(bad)} trials recorded a different model than their row, e.g. {bad[:3]}")

    # per (row, batch)
    S = []
    by = defaultdict(list)
    for t in T:
        by[(t["row"], t["batch"])].append(t)
    for (row, batch), ts in sorted(by.items()):
        fin = [t for t in ts if t["reward"] is not None]
        per_task = defaultdict(list)
        for t in fin:
            per_task[t["task"]].append(t["reward"])
        ex = Counter(t["exc"] for t in fin if t["exc"])
        S.append(dict(row=row, batch=batch, items=len(ts), finished=len(fin),
                      pass_rate=round(sum(t["reward"] == 1 for t in fin) / len(fin), 4) if fin else "",
                      timeout_share=round(sum(t["exc"] == "AgentTimeoutError" for t in fin) / len(fin), 4) if fin else "",
                      overflow_share=round(sum(bool(t["overflow"]) for t in fin) / len(fin), 4) if fin else "",
                      median_turns=statistics.median([t["turns"] for t in fin if t["turns"] is not None] or [0]),
                      median_out_tokens=statistics.median([t["n_output_tokens"] for t in fin if t["n_output_tokens"]] or [0]),
                      median_llm_share=(round(statistics.median([t["llm_secs"] / t["agent_secs"] for t in fin
                                                                 if t.get("llm_secs") is not None and t.get("agent_secs")]), 3)
                                        if any(t.get("llm_secs") is not None and t.get("agent_secs") for t in fin) else ""),
                      task_mean=round(statistics.mean(statistics.mean(v) for v in per_task.values()), 4) if per_task else "",
                      tasks=len(per_task), overflow=sum(bool(t["overflow"]) for t in fin),
                      agent_timeout=ex.get("AgentTimeoutError", 0), terminal_lost=ex.get("TerminalLost", 0), suspect_reruns=sum(t["n_suspect_reruns"] for t in fin),
                      suspect_twice=sum(t["cls"] == "suspect_twice" for t in fin),
                      infra_reruns=sum(t["n_infra_reruns"] for t in ts), unresolved=sum(t["state"] == "unresolved" for t in ts),
                      excluded=sum(t["excluded"] for t in ts), pending=sum(t["state"] == "pending" for t in ts),
                      other_exc=json.dumps({k: v for k, v in ex.items() if k not in ("ContextLengthExceededError", "AgentTimeoutError", "TerminalLost")})))
    with open(out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(S[0])); w.writeheader(); w.writerows(S)

    # task x row matrix, primary batch per row (first batch the row appears in, in schedule-file order)
    primary = {}
    for it in items:
        primary.setdefault(it["row"], it["batch"])
    score = defaultdict(dict)       # (row, batch) -> task -> mean
    for (row, batch), ts in by.items():
        per_task = defaultdict(list)
        for t in ts:
            if t["reward"] is not None:
                per_task[t["task"]].append(t["reward"])
        for task, v in per_task.items():
            score[(row, batch)][task] = sum(v) / len(v)
    # stage 4: when every scored batch is a rows.json round, the matrix pools each row over its rounds (600 tasks)
    if all(it["batch"] in cfg.get("rounds", {}) for it in items):
        for row in primary:
            score[(row, "rounds")] = pooled(T, row, list(cfg["rounds"]))
            primary[row] = "rounds"
    strat = strata() if suite == "heldout" else {}
    tasks = sorted({t["task"] for t in T})
    rows_order = list(primary)
    with open(out / "matrix.csv", "w", newline="") as fh:
        extra = ["subset", "domain", "set_batch", "task_round", "tercile_within_domain", "tercile_raw"] if strat else []
        w = csv.writer(fh); w.writerow(["task", *extra, *rows_order])
        for task in tasks:
            s = strat.get(task, {})
            w.writerow([task, *[s.get(x, "") for x in extra],
                        *[("" if task not in score[(r, primary[r])] else round(score[(r, primary[r])][task], 4)) for r in rows_order]])

    # bootstrap
    rng = random.Random(a.seed)
    res = {"suite": suite, "n_boot": a.boot, "pairs": [], "retention": [], "drift": [], "strata": []}
    prim = {r: score[(r, primary[r])] for r in rows_order}
    for ra, rb in cfg["headline_pairs"]:
        if ra in prim and rb in prim:
            common = sorted(set(prim[ra]) & set(prim[rb]))
            if len(common) >= 2:
                res["pairs"].append(dict(a=ra, b=rb, **boot_pair(prim[ra], prim[rb], common, a.boot, rng)))
                if strat:
                    for key in ("tercile_within_domain", "set_batch", "subset"):
                        for lvl in sorted({strat[t][key] for t in common if t in strat}):
                            sub = [t for t in common if strat.get(t, {}).get(key) == lvl]
                            if len(sub) >= 2:
                                res["strata"].append(dict(a=ra, b=rb, stratum=key, level=lvl,
                                                          **boot_pair(prim[ra], prim[rb], sub, a.boot, rng)))
    for r, o, base in cfg["retention"]:
        if all(x in prim for x in (r, o, base)):
            common = sorted(set(prim[r]) & set(prim[o]) & set(prim[base]))
            ob = next((p for p in res["pairs"] if p["a"] == o and p["b"] == base), None)
            entry = dict(row=r, o=o, base=base)
            if ob and (ob["lo"] > 0 or ob["hi"] < 0):
                entry.update(boot_retention(prim[r], prim[o], prim[base], common, a.boot, rng))
            else:
                entry["note"] = f"not reported: CI of {o} - {base} includes 0 (pre-registered condition)"
            res["retention"].append(entry)
    for row in rows_order:
        # stage 4: drift is e2 - e1 on tasks both rounds ran (non-empty only in the fallback where e2 repeats e1)
        ref = "e1" if primary[row] == "rounds" else primary[row]
        bats = sorted({b for (r, b) in score if r == row and b != "rounds"}, key=lambda b: b != ref)
        if not bats or bats[0] != ref:
            continue
        for later in bats[1:]:
            x, y = score[(row, later)], score[(row, ref)]
            common = sorted(set(x) & set(y))
            if len(common) >= 2:
                res["drift"].append(dict(row=row, later=later, primary=ref,
                                         **boot_pair(x, y, common, a.boot, rng)))
    # pre-fixed cross-batch estimators (rows.json batch_pairs): a row's task mean pooled over its runs in given batches
    res["batch_pairs"] = []
    for bp in cfg.get("batch_pairs", []):
        side = []
        for row, bats in (bp["a"], bp["b"]):
            v = defaultdict(list)
            for t in T:
                if t["row"] == row and t["batch"] in bats and t["reward"] is not None:
                    v[t["task"]].append(t["reward"])
            side.append({k: sum(x) / len(x) for k, x in v.items()})
        common = sorted(set(side[0]) & set(side[1]))
        if len(common) >= 2:
            res["batch_pairs"].append(dict(name=bp["name"], a=bp["a"], b=bp["b"],
                                           **boot_pair(side[0], side[1], common, a.boot, rng)))
    # stage 4: rows.json "pairs" (pooled over the pair's rounds), precision from round 1, conditional retention
    res["pairs_v2"], res["retention_v2"] = [], []
    for pr in cfg.get("pairs", []):
        (ra, ba), (rb, bb) = pr["a"], pr["b"]
        x, y = pooled(T, ra, ba), pooled(T, rb, bb)
        common = sorted(set(x) & set(y))
        e = dict(name=pr["name"], role=pr["role"], a=ra, b=rb, rounds=ba, planned_tasks=pr["planned_tasks"])
        if len(common) >= 2:
            e.update(boot_pair(x, y, common, a.boot, rng))
        e["precision_round1"] = precision(pooled(T, ra, ["e1"]), pooled(T, rb, ["e1"]), pr["planned_tasks"])
        res["pairs_v2"].append(e)
        for key in ("tercile_within_domain", "subset", "task_round") if strat and len(common) >= 2 else ():
            for lvl in sorted({strat[t][key] for t in common if t in strat}):
                sub = [t for t in common if strat.get(t, {}).get(key) == lvl]
                if len(sub) >= 2:
                    res["strata"].append(dict(pair=pr["name"], a=ra, b=rb, stratum=key, level=lvl,
                                              **boot_pair(x, y, sub, a.boot, rng)))
        if strat and (miss := [t for t in common if t not in strat]):
            print(f"WARNING: {len(miss)} tasks of {pr['name']} have no strata row, e.g. {miss[:2]}")
    rv = cfg.get("retention_v2")
    if rv:
        g1 = next((p for p in res["pairs_v2"] if p["name"] == rv["gate"]), None)
        o, base = pooled(T, rv["o"], rv["rounds"]), pooled(T, rv["base"], rv["rounds"])
        for row in rv["rows"]:
            entry = dict(row=row, o=rv["o"], base=rv["base"], descriptive=row in rv.get("descriptive", []))
            r_ = pooled(T, row, rv["rounds"])
            common = sorted(set(r_) & set(o) & set(base))
            if g1 and "lo" in g1 and g1["lo"] > 0 and len(common) >= 2:
                entry.update(boot_retention(r_, o, base, common, a.boot, rng))
            else:
                entry["note"] = f"not reported: G1 ({rv['gate']}) CI lower bound not above 0 (pre-registered condition)"
            res["retention_v2"].append(entry)
    (out / "bootstrap.json").write_text(json.dumps(res, indent=1))
    pct = lambda v: f"{100 * v:+.1f}"  # noqa: E731
    lines = [f"# {suite}: paired bootstrap over tasks ({a.boot} resamples, 95% CI, points)", "",
             "| a | b | tasks | a mean | b mean | a - b | 95% CI |", "|---|---|---|---|---|---|---|"]
    for p in res["pairs"]:
        lines.append(f"| {p['a']} | {p['b']} | {p['n_tasks']} | {100 * p['a_mean']:.1f} | "
                     f"{100 * p['b_mean']:.1f} | {pct(p['diff'])} | [{pct(p['lo'])}, {pct(p['hi'])}] |")
    for r in res["retention"]:
        lines.append("")
        lines.append(f"retention ({r['row']} - {r['base']}) / ({r['o']} - {r['base']}): " +
                     (f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if "ratio" in r else r["note"]))
    for p in res["batch_pairs"]:
        lines.append("")
        lines.append(f"{p['name']}: {p['a'][0]}{p['a'][1]} - {p['b'][0]}{p['b'][1]} = {pct(p['diff'])} "
                     f"[{pct(p['lo'])}, {pct(p['hi'])}] on {p['n_tasks']} tasks")
    for d in res["drift"]:
        lines.append("")
        lines.append(f"drift {d['row']} {d['later']} - {d['primary']}: {pct(d['diff'])} [{pct(d['lo'])}, {pct(d['hi'])}] on {d['n_tasks']} tasks")
    if res["pairs_v2"]:
        lines += ["", "## Stage-4 pairs (rows.json pairs)", "",
                  "| pair | role | rounds | tasks | a mean | b mean | a - b | 95% CI | SD diff (e1) | half-width / MDG at e1 n | at planned n |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in res["pairs_v2"]:
            pc = p["precision_round1"]
            prec = (f"{pc['sd_diff']:.3f} | ±{100 * pc['observed']['half_width']:.1f} / {100 * pc['observed']['min_detectable_gap']:.1f} "
                    f"(n={pc['observed']['n']}) | ±{100 * pc['planned']['half_width']:.1f} / {100 * pc['planned']['min_detectable_gap']:.1f} "
                    f"(n={pc['planned']['n']})") if pc else " | | "
            est = (f"{p['n_tasks']} | {100 * p['a_mean']:.1f} | {100 * p['b_mean']:.1f} | {pct(p['diff'])} | "
                   f"[{pct(p['lo'])}, {pct(p['hi'])}]") if "diff" in p else "0 | | | | "
            lines.append(f"| {p['name']} | {p['role']} | {'+'.join(p['rounds'])} | {est} | {prec} |")
        for r in res["retention_v2"]:
            lines.append("")
            lines.append(f"retention ({r['row']} - {r['base']}) / ({r['o']} - {r['base']})"
                         f"{' (descriptive: more training rows)' if r['descriptive'] else ''}: " +
                         (f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if "ratio" in r else r["note"]))
    (out / "bootstrap.md").write_text("\n".join(lines) + "\n")
    finished_outputs(T, by, primary, rows_order, cfg, a, out)
    diagnostics(T, out)
    print(open(out / "rows.csv").read())
    print("\n".join(lines))
    print(f"pending {sum(t['state'] == 'pending' for t in T)}, unresolved {sum(t['state'] == 'unresolved' for t in T)}, "
          f"(task, run) pairs excluded from all rows {len(excluded)} ({sum(t['excluded'] for t in T)} trials); written to {out}")
    (out / "excluded.json").write_text(json.dumps(sorted(excluded)))


if __name__ == "__main__":
    main()
