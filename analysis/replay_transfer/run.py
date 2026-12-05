"""Replay-transfer driver: replay a re-solve trial's recorded commands in a fresh container of the ORIGINAL
NVIDIA task, then grade it with that task's official tests (Harbor's normal verifier, as for O).

Fidelity analysis: reads original task dirs, so it lives in analysis/, never in pipeline/.

    vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o --seeds pilot20 -n 2
    vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o,r1v --seeds all --order-seed 20261127 -n 4 \
        --auto-max 6 --load-limit 12          # paired: O and R1v back to back per seed, fixed shuffled seed order
    vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms r1 --seeds runs/analysis/replay_transfer/r1_tranche_300.txt
    vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o --env e0 --seeds runs/analysis/replay_transfer/r1_vacc_200.txt
    vm/.venv-harbor/bin/python -I analysis/replay_transfer/run.py --arms o --status

Live control files in runs/analysis/replay_transfer/: `concurrency` (an integer, read every loop; overrides -n),
`PAUSE` (start nothing new; running trials finish), `STOP` (stop: running trials are interrupted and torn down).
--disk-min-gb N: start nothing new while free space on / is below N GB. --solo-seeds FILE: those seeds run alone
(their trials install large packages such as torch). completed env: at most one image is built or building ahead of
its trial (--ahead-max N while free disk >= --ahead-disk-gb, default 40), and builds pass the same gates as trials.

Arms (which recording is replayed; the environment is always the seed's original task):
  o    O's own trial (noise floor: replay in the environment it was recorded in)
  r1v  R1v trial (verbatim instruction, reconstructed environment)
  r1   R1 trial (TU-rewritten instruction, reconstructed environment)
Data: v2 (re-run pipeline, 2026-11-27). Seeds: data/sets/train_seeds_v2.txt (1,092).
Recordings: data/sft/<arm>_v2.jsonl `source` (the trial exported for SFT; its full raw all_messages are replayed).
Original task: data/tasks/clean/<clean_dir> of the seed (data/sets/seeds{,_reserve,_topup}.csv), the dir O re-solved.
--load1-max N: start nothing new while load1 >= N (each launch is logged with its load in launches.jsonl).

Outcome classes and re-runs follow vm/eval/README.md (vm/eval/common.classify, suite "heldout"):
ok is final; suspect is re-run once (the second result is kept); infra is re-run up to 3 times.
Every replay is one `harbor trial start` with the replay agent (analysis/replay_transfer/agent.py).
Harbor tears each trial down with `compose down --rmi local`, which removes the trial's own
`<trial>__env-main` image; any leftover is removed by exact name (label mtu=1 checked). Nothing is pruned.
Environments (--env): orig (default), and the phase-2 positive control e0 / completed (analysis/replay_transfer/envs.py);
a non-orig run is labelled <arm>_<env>, e.g. results_o_e0.jsonl.
Output: runs/analysis/replay_transfer/{trials/, configs/, logs/, results_<label>.jsonl, order_<seed>.txt}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vm.eval.common import MAX_INFRA, MAX_SUSPECT_RERUNS, classify, harbor_env, read_result  # noqa: E402
from analysis.replay_transfer import envs  # noqa: E402

HARBOR = ROOT / "vm/.venv-harbor/bin/harbor"
OUT = ROOT / "runs/analysis/replay_transfer"
TRIALS = OUT / "trials"
AGENT = "analysis.replay_transfer.agent:ReplayTerminus2"
STOP_FILE = OUT / "STOP"
PAUSE_FILE = OUT / "PAUSE"
CONC_FILE = OUT / "concurrency"


# training data of the pipeline run: the 1,092 training seeds and their exported rows; `source` is the trial
SEEDS_V2 = ROOT / "data/sets/train_seeds_v2.txt"
SEED_TABLES = ("seeds.csv", "seeds_reserve.csv", "seeds_topup.csv")   # trial_name -> clean_dir (O's task dir)


def clean_dirs() -> dict[str, str]:
    out: dict[str, str] = {}
    for t in SEED_TABLES:
        for r in csv.DictReader(open(ROOT / "data/sets" / t)):
            if out.setdefault(r["trial_name"], r["clean_dir"]) != r["clean_dir"]:
                raise ValueError(f"conflicting clean_dir for {r['trial_name']} in {t}")
    return out


def load_items(arm: str, env: str = "orig") -> list[dict]:
    clean = clean_dirs()
    pool = set(SEEDS_V2.read_text().split())
    label = arm if env == "orig" else f"{arm}_{env}"
    items = []
    for line in open(ROOT / f"data/sft/{arm}_v2.jsonl"):
        r = json.loads(line)
        seed = r["seed"]
        if seed not in pool:
            continue
        task = ROOT / "data/tasks/clean" / clean[seed] if env == "orig" else envs.TASKS / env / seed
        items.append({"seed": seed, "arm": label, "rec_arm": arm, "env": env, "clean_dir": clean[seed],
                      "task_path": str(task), "recording": str(ROOT / r["source"] / "result.json")})
    return items


def select(items: list[dict], spec: str | None) -> list[dict]:
    if spec in (None, "all"):
        return items
    if spec.startswith("pilot"):
        n = int(spec[5:] or 20)
        return sorted(random.Random(20261126).sample(items, n), key=lambda x: x["seed"])
    if spec.endswith(".json") and Path(spec).exists():   # e.g. runs/pipeline/vacc/seeds.json (verifier-accuracy seeds)
        doc = json.loads(Path(spec).read_text())
        wanted = {x["key"] if isinstance(x, dict) else x for x in (doc["seeds"] if isinstance(doc, dict) else doc)}
    elif Path(spec).exists():
        wanted = {s.strip() for s in Path(spec).read_text().split() if s.strip()}
    else:
        wanted = set(spec.split(","))
    return [x for x in items if x["seed"] in wanted]


def trial_name(it: dict, attempt: int) -> str:
    return f"rt-{it['arm']}-{it['seed']}-a{attempt}"


def attempts(it: dict) -> list[Path]:
    out = []
    for p in TRIALS.glob(f"rt-{it['arm']}-{it['seed']}-a*"):
        try:
            out.append((int(p.name.rsplit("-a", 1)[1]), p))
        except ValueError:
            pass
    return [p for _, p in sorted(out)]


def state(it: dict) -> dict:
    """done (final attempt dir) | run (next attempt index) | unresolved."""
    n_sus = n_inf = 0
    atts = attempts(it)
    for d in atts:
        if read_result(d) is None:
            n_inf += 1
            continue
        cls, facts = classify(d, "heldout")
        if cls == "ok":
            return {"state": "done", "final": d, "cls": cls, "facts": facts, "n_suspect": n_sus, "n_infra": n_inf}
        if cls == "suspect":
            if n_sus >= MAX_SUSPECT_RERUNS:
                return {"state": "done", "final": d, "cls": "suspect_twice", "facts": facts, "n_suspect": n_sus + 1,
                        "n_infra": n_inf}
            n_sus += 1
        else:
            n_inf += 1
    nxt = len(atts)
    if n_inf > MAX_INFRA:
        return {"state": "unresolved", "final": atts[-1] if atts else None, "n_suspect": n_sus, "n_infra": n_inf}
    return {"state": "run", "next": nxt, "n_suspect": n_sus, "n_infra": n_inf}


def config(it: dict, name: str, latency: str) -> dict:
    return {
        "task": {"path": it["task_path"], "source": "mtu-replay-transfer"},
        "trial_name": name,
        "trials_dir": str(TRIALS),
        "agent": {
            "name": AGENT,
            "model_name": "hosted_vllm/replay",          # never called: the agent's LLM is the recording
            "base_url": "http://127.0.0.1:9/v1",
            "model_api_key_name": "VLLM_API_KEY",
            "kwargs": {
                "recording": it["recording"],
                "latency": latency,
                "store_all_messages": True,
                "model_info": {"max_input_tokens": 10 ** 9, "max_output_tokens": 10 ** 9,
                               "input_cost_per_token": 0, "output_cost_per_token": 0},
            },
        },
    }


def remove_leftover_image(name: str) -> None:
    ref = name.lower() + "__env-main"
    p = subprocess.run(["docker", "images", "--filter", "label=mtu=1", "--format", "{{.Repository}}"],
                       capture_output=True, text=True)
    if ref in p.stdout.split():
        subprocess.run(["docker", "rmi", ref], capture_output=True)


def live_facts(recording: str) -> dict:
    r = json.loads(Path(recording).read_text())
    exc = (r.get("exception_info") or {}).get("exception_type")
    rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    return {"live_reward": rew, "live_exc": exc, "live_trial": str(Path(recording).parent.relative_to(ROOT))}


PARSE_ERR = "Previous response had parsing errors"
# a response cut at the output-length limit is rejected with this message instead (none of its commands run)
TRUNC_ERR = "ERROR!! NONE of the actions you just requested were performed"


def rejected_turns(msgs: list[dict]) -> list[int]:
    """Assistant-turn indices that Terminus-2 rejected: the next user message reports parse errors, or that the
    response hit the output-length limit. The replay cannot reproduce the latter signal (no stop reason is
    recorded), so a truncated live response whose JSON still parses is executed in the replay: a known deviation."""
    out, k = [], -1
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            k += 1
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if nxt and nxt["role"] == "user" and str(nxt["content"]).startswith((PARSE_ERR, TRUNC_ERR)):
                out.append(k)
    return out


def messages(result_json: Path) -> list[dict]:
    try:
        r = json.loads(result_json.read_text())
    except (OSError, ValueError):
        return []
    return ((r.get("agent_result") or {}).get("metadata") or {}).get("all_messages") or []


_HOST = re.compile(r"@[0-9a-f]{6,12}\b")
_LSDATE = re.compile(r"\b[A-Z][a-z]{2} [ \d]\d (?:\d\d:\d\d| \d{4})\b")
_CONT = re.compile(r"^\S{0,12}>( |$)")   # heredoc / continuation echo lines (tmux garbles them)


def obs_lines(text: str) -> Counter:
    """Observation as a multiset of lines with run-specific noise removed: hostnames, ls dates, tempfile names,
    hex ids and every digit run (timings, dates, PIDs). Continuation echo lines are dropped."""
    t = _LSDATE.sub("<DATE>", _HOST.sub("@<HOST>", text))
    t = re.sub(r"^[0-9a-f]{4,12}:/", "<HOST>:/", t, flags=re.M)
    t = re.sub(r"tmp[a-z0-9_]{6,}", "tmpX", t)
    t = re.sub(r"\b[0-9a-f]{8,}\b", "H", t)
    t = re.sub(r"\d+", "0", t)
    return Counter(l.strip() for l in t.splitlines() if l.strip() and not _CONT.match(l))


def transcript_similarity(live: list[dict], rep: list[dict]) -> float | None:
    """Multiset-Jaccard of all observation lines (user turns after the first), live vs replay.
    Robust to output shifting between turns and to the screen/incremental capture switch; O-pilot floor 0.89-1.0."""
    a = sum((obs_lines(m["content"]) for m in live[1:] if m["role"] == "user"), Counter())
    b = sum((obs_lines(m["content"]) for m in rep[1:] if m["role"] == "user"), Counter())
    u = sum((a | b).values())
    return round(sum((a & b).values()) / u, 4) if u else None


def replay_facts(d: Path, recording: str) -> dict:
    out = {}
    live_msgs, rep_msgs = messages(Path(recording)), messages(d / "result.json")
    out["transcript_similarity"] = transcript_similarity(live_msgs, rep_msgs) if live_msgs and rep_msgs else None
    live_rej = rejected_turns(live_msgs)
    rep_rej = rejected_turns(rep_msgs)
    out.update(live_rejected_turns=live_rej, replay_rejected_turns=rep_rej, rejected_match=live_rej == rep_rej)
    log = d / "agent/replay_log.json"
    if log.exists():
        lg = json.loads(log.read_text())
        sims = [t["obs_similarity"] for t in lg["turns"] if t["obs_similarity"] is not None]
        out.update(n_recorded=lg["n_recorded"], n_replayed=lg["n_replayed"], exhausted=lg["exhausted"],
                   obs_exact=sum(t["obs_exact"] for t in lg["turns"]), obs_compared=len(sims),
                   obs_sim_min=min(sims) if sims else None,
                   obs_sim_mean=round(sum(sims) / len(sims), 4) if sims else None,
                   # first turn whose observation differs from live after hostname/ls-date normalization
                   # (None = never). Noisy: benign timing shifts trip it; prefer transcript_similarity.
                   first_divergence_turn=next((t["turn"] for t in lg["turns"] if t["obs_similarity"] is not None
                                               and not t["obs_exact"]), None))
    tj = d / "agent/trajectory.json"
    if tj.exists():
        steps = json.loads(tj.read_text()).get("steps", [])
        out["commands_sent"] = sum(len(s.get("tool_calls") or []) for s in steps if s.get("source") == "agent")
    r = read_result(d) or {}
    ei = r.get("exception_info") or {}
    out["replay_error"] = (ei.get("exception_message") or "")[:500] or None
    out.update(grade_facts(d))
    return out


_COLLECT = re.compile(r"ERROR collecting|errors? during collection|Interrupted: \d+ errors? during collection")
_EXC = re.compile(r"\b(ModuleNotFoundError|ImportError|FileNotFoundError|NameError|SyntaxError)\b")


def grade_facts(d: Path) -> dict:
    """How the official grader ended, to separate test-harness failures from solution failures:
    tests_ran (pytest collected and ran the tests; pass/fail is the solution's), collection_error (test_outputs.py
    could not even be collected, e.g. it imports a module or reads a path missing from the environment), or
    no_pytest_run (the grader never reached pytest: dependency install failed, no python)."""
    out = d / "verifier/test-stdout.txt"
    text = out.read_text(errors="replace") if out.exists() else ""
    boot = d / "verifier/bootstrap.txt"
    res = {"grader_bootstrap": boot.read_text().strip() if boot.exists() else None}
    if "Running pytest..." not in text and not (d / "verifier/ctrf.json").exists():
        res["grade_kind"] = "no_pytest_run"
    elif _COLLECT.search(text):
        res["grade_kind"] = "collection_error"
        res["collection_exceptions"] = sorted(set(_EXC.findall(text.split("Running pytest...")[-1])))
    else:
        res["grade_kind"] = "tests_ran"
    return res


def record(it: dict, st: dict) -> dict:
    rec = {"seed": it["seed"], "arm": it["arm"], "rec_arm": it["rec_arm"], "env": it["env"], "clean_dir": it["clean_dir"],
           **live_facts(it["recording"]),
           "state": st["state"], "cls": st.get("cls"), "n_suspect": st["n_suspect"], "n_infra": st["n_infra"]}
    d = st.get("final")
    if d is not None:
        f = st.get("facts") or {}
        rec.update(replay_trial=str(d.relative_to(ROOT)), replay_reward=f.get("reward"), replay_exc=f.get("exc") or None,
                   started_at=f.get("started_at"), finished_at=f.get("finished_at"), **replay_facts(d, it["recording"]))
    return rec


def write_results(arm: str, env: str = "orig") -> Path:
    label = arm if env == "orig" else f"{arm}_{env}"
    path = OUT / f"results_{label}.jsonl"
    rows = []
    for it in load_items(arm, env):
        st = state(it)
        if st["state"] in ("done", "unresolved") and attempts(it):
            rows.append(record(it, st))
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def paired_order(per_arm: dict[str, list[dict]], order_seed: int | None) -> list[dict]:
    """Seed order shuffled with a fixed RNG seed; for each seed, its items of every arm back to back."""
    by_seed: dict[str, list[dict]] = {}
    for arm, items in per_arm.items():
        for it in items:
            by_seed.setdefault(it["seed"], []).append(it)
    seeds = sorted(by_seed)
    if order_seed is not None:
        random.Random(order_seed).shuffle(seeds)
    return [it for s in seeds for it in by_seed[s]]


def load15() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[2])
    except (OSError, ValueError, IndexError):
        return 99.0


def load1() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 99.0


def free_gb() -> float:
    st = os.statvfs("/")
    return st.f_bavail * st.f_frsize / 2 ** 30


def target_concurrency(base: int, auto_max: int | None, load_limit: float) -> int:
    try:
        n = int(CONC_FILE.read_text().strip())
    except (OSError, ValueError):
        n = base
    if auto_max is not None and auto_max > n and load15() < load_limit:
        n = auto_max
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="comma list of o, r1v, r1 (several = paired per seed)")
    ap.add_argument("--env", default="orig", choices=["orig", "e0", "completed"])
    ap.add_argument("--seeds", default=None, help="all | pilotN | comma list | file of seed names | vacc seeds.json")
    ap.add_argument("--order-seed", type=int, default=None, help="shuffle the seed order with this RNG seed")
    ap.add_argument("-n", "--concurrency", type=int, default=2)
    ap.add_argument("--auto-max", type=int, default=None, help="raise concurrency to this while load15 < --load-limit")
    ap.add_argument("--load-limit", type=float, default=12.0)
    ap.add_argument("--load1-max", type=float, default=None,
                    help="start nothing new while load1 >= this (running trials continue)")
    ap.add_argument("--disk-min-gb", type=float, default=None,
                    help="start nothing new while free space on / is below this (running trials continue)")
    ap.add_argument("--ahead-max", type=int, default=1,
                    help="completed env: images built or building ahead of their trial, while free disk >= --ahead-disk-gb")
    ap.add_argument("--ahead-disk-gb", type=float, default=40.0)
    ap.add_argument("--solo-seeds", default=None,
                    help="file of seeds whose trials run alone (heavy installs): started only when nothing else runs, "
                         "and nothing else starts while one runs")
    ap.add_argument("--latency", default="recorded", choices=["recorded", "none"])
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if any(x not in ("o", "r1v", "r1") for x in arms):
        ap.error("arms must be from o, r1v, r1")

    for sub in ("trials", "configs", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    per_arm = {arm: select(load_items(arm, a.env), a.seeds) for arm in arms}
    if a.status:
        for arm in arms:
            print(arm, a.env, Counter(state(it)["state"] for it in per_arm[arm]), "->", write_results(arm, a.env))
        return 0
    queue = paired_order(per_arm, a.order_seed)
    if a.order_seed is not None:
        (OUT / f"order_{a.order_seed}.txt").write_text("\n".join(dict.fromkeys(it["seed"] for it in queue)) + "\n")
    if a.env != "orig":
        for it in queue:
            envs.prepare(it["seed"], it["clean_dir"], a.env)

    env = harbor_env()
    solo = set(Path(a.solo_seeds).read_text().split()) if a.solo_seeds else set()
    built_waiting: set[str] = set()   # completed env: image built, trial not started yet
    running: dict[str, tuple[subprocess.Popen, dict]] = {}
    building: dict[str, tuple] = {}     # seed -> (future, item) for completed-env image builds
    launch_failures: dict[str, int] = {}
    finished: set[int] = set()          # items already done/unresolved (state() globs the trials dir)
    stopping = False
    from concurrent.futures import ThreadPoolExecutor
    builder = ThreadPoolExecutor(max_workers=2)

    def on_term(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, on_term)

    def busy(it):
        return any(it is x for _, x in running.values()) or any(it is x for _, x in building.values())

    while True:
        # reap finished trials
        for name, (p, it) in list(running.items()):
            if p.poll() is not None:
                del running[name]
                remove_leftover_image(name)
                if not (TRIALS / name).exists():
                    # Harbor refused the config before creating a trial dir: never retry blindly
                    launch_failures[name] = launch_failures.get(name, 0) + 1
                    print(f"launch failure {name} (exit {p.returncode}); see logs/{name}.log", flush=True)
                    if launch_failures[name] >= 2:
                        print("aborting: repeated launch failure", flush=True)
                        stopping = True
                st = state(it)
                if it["env"] == "completed" and st["state"] != "run":
                    envs.remove_completed(it["seed"])
                print(f"{time.strftime('%H:%M:%S')} done {name} -> {st['state']} {st.get('cls')} "
                      f"reward={(st.get('facts') or {}).get('reward')}", flush=True)
        if stopping or STOP_FILE.exists():
            for name, (p, it) in running.items():
                os.killpg(p.pid, signal.SIGINT)   # Harbor tears down its containers on SIGINT
            for p, _ in running.values():
                p.wait()
            builder.shutdown(wait=True)
            break
        n_target = target_concurrency(a.concurrency, a.auto_max, a.load_limit)
        todo = []
        for it in queue:
            if id(it) in finished or busy(it):
                continue
            st = state(it)
            if st["state"] == "run":
                todo.append((it, st))
            else:
                finished.add(id(it))
        if not todo and not running and not building:
            break
        paused = PAUSE_FILE.exists()
        held = (a.load1_max is not None and load1() >= a.load1_max) or \
            (a.disk_min_gb is not None and free_gb() < a.disk_min_gb)
        solo_busy = any(x["seed"] in solo for _, x in list(running.values()) + list(building.values()))
        # completed env: build the image first (in a thread), launch when ready
        for seed, (fut, it) in list(building.items()):
            if fut.done():
                del building[seed]
                try:
                    fut.result()
                except Exception as e:  # build failure: record a launch failure, do not loop on it
                    print(f"image build failed {seed}: {str(e)[:200]}", flush=True)
                    (OUT / "build_failures.jsonl").open("a").write(json.dumps({"seed": seed, "error": str(e)[:500]}) + "\n")
                    queue = [x for x in queue if x is not it]
                    continue
                built_waiting.add(seed)
                todo.insert(0, (it, state(it)))
        while not paused and not held and not solo_busy and todo and len(running) + len(building) < n_target:
            it, st = todo.pop(0)
            if busy(it):
                continue
            if it["seed"] in solo:
                if running or building:
                    continue   # a solo seed waits until nothing else runs
                solo_busy = True
            if it["env"] == "completed" and not envs.image_exists(envs.recon_image_tag(it["seed"])):
                ahead = a.ahead_max if free_gb() >= a.ahead_disk_gb else 1
                if len(building) + len(built_waiting) >= ahead:
                    continue   # builds pass the same gates as trials and never pile up behind them
                building[it["seed"]] = (builder.submit(envs.build_completed, it["seed"]), it)
                print(f"{time.strftime('%H:%M:%S')} build {it['seed']}", flush=True)
                continue
            name = trial_name(it, st["next"])
            cfg = OUT / "configs" / f"{name}.json"
            cfg.write_text(json.dumps(config(it, name, a.latency), indent=1))
            logf = open(OUT / "logs" / f"{name}.log", "w")
            p = subprocess.Popen([str(HARBOR), "trial", "start", "-c", str(cfg)], cwd=ROOT, env=env, stdout=logf,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            running[name] = (p, it)
            built_waiting.discard(it["seed"])
            l1 = load1()
            with (OUT / "launches.jsonl").open("a") as lf:   # load at launch: replay timing depends on VM load
                lf.write(json.dumps({"trial": name, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "load1": l1, "load15": load15(), "running": len(running)}) + "\n")
            print(f"{time.strftime('%H:%M:%S')} start {name} (target {n_target}, load1 {l1:.1f}, load15 {load15():.1f})",
                  flush=True)
            if a.load1_max is not None or solo_busy:
                break   # one launch per loop when load-gated, so load1 can react
        time.sleep(5)
    for arm in arms:
        print("results:", write_results(arm, a.env), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
