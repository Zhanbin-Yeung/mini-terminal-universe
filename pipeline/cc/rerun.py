"""Pipeline driver: every model stage of the TU single-workspace pipeline in Claude Code, then the re-solves
(decision 2026-11-26: run the data-synthesis pipeline the TU way). Outputs under runs/pipeline/rerun_cc/.

    python3 -m pipeline.cc.rerun pool                                         # writes runs/pipeline/rerun_cc/full_seeds.txt
    python3 -m pipeline.cc.rerun seeds --n 40 --rng 20261130 --name pilot      # draws runs/pipeline/rerun_cc/pilot_seeds.txt
    uv run --with pyarrow python -m pipeline.cc.rerun run --seeds runs/pipeline/rerun_cc/pilot_seeds.txt \
        --budget 12 [--keys K ...] [--no-resolve]
    uv run --with pyarrow python -m pipeline.cc.rerun dryrun                  # no API: wiring + 402 handling
The Claude Code proxy (pipeline/cc/proxy.py) must be up before `run`; see docs/run_config.md.

Per seed (all model stages in Claude Code, pipeline/cc/stages.py), with outputs in runs/pipeline/rerun_cc/seeds/<key>/:
  intent -> completion (verbatim request) -> judge (verbatim request) -> if sufficient:
     R1 (core_objective) and R1v (verbatim request) re-solves, no verification;
     Single-WS (5 candidates, one valid picked at random) -> verifier -> if verified: R1+ re-solve with its tests.
  Re-solves: vm/harbor_run.sh teacher-nothink (Harbor Terminus-2, V4.1-Flash thinking off, store_all_messages), one
  trial per task, each as its own job under runs/pipeline/rerun_cc/resolve/<arm>/{datasets,jobs}/t-<key>/.
Every stage is resumable from its output file. HTTP 402 pauses the seed until the balance is positive again (never a
failure). No filter beyond TU's: judge label, Single-WS validity, verifier contract.
Images (label mtu=1): mtu-rcc:<key> (completed env), mtu-rcc-r1p:<key> (+ pytest), and Harbor's
<trial>__env-main; all deleted by exact name once the seed's re-solves are finished.
Throttle: seeds in flight start at 16, +8 per 10 min while load1 < 30 (free disk >= 40 GB, <= 2 errors) up to 40,
-8 when load1 > 45; a stage starts only while load1 < 45; no new seed below 28 GB
free disk or 6 GB available memory; no new stage once spend (proxy + teacher) reaches --budget.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import threading
import time
import traceback
from pathlib import Path

from pipeline.cc import stages
from pipeline.cc.executor import BASE, PROXY_LOG, BudgetStop, Paused
from pipeline.harbor_jobs import BALANCE_RE, ensure_job, job_incomplete
from pipeline.harbor_tasks import make_task
from pipeline.m3_subset import u_of
from pipeline.sandbox import Sandbox
from pipeline.suite_check import ENSURE_PYTEST

ROOT = Path(__file__).resolve().parents[2]
SEEDS_DIR = BASE / "seeds"
RES = BASE / "resolve"
MIN_FREE_GB, MIN_MEM_GB = 28.0, 6.0
TEACHER_MODE = "teacher-nothink"
M3_U = 0.5
START_N, MAX_N, RAMP_S = 16, 40, 600


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%SZ', time.gmtime())} rcc] {msg}", flush=True)


def safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:120].lower()


def img_tag(key: str) -> str:
    return f"mtu-rcc:{safe(key)}"


def r1p_tag(key: str) -> str:
    return f"mtu-rcc-r1p:{safe(key)}"


def job_name(key: str) -> str:
    return "t-" + key.replace("__", "-")  # Harbor splits its group key on '__'


def image_ok(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def free_gb() -> float:
    st = os.statvfs("/")
    return st.f_bavail * st.f_frsize / 2 ** 30


def mem_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2 ** 20
    return 0.0


def spend() -> dict:
    out = {"proxy": 0.0, "teacher": 0.0}
    if PROXY_LOG.exists():
        out["proxy"] = sum(json.loads(l).get("est_usd", 0) for l in PROXY_LOG.open() if l.strip())
    for f in RES.glob("*/jobs/*/*/result.json"):
        try:
            out["teacher"] += (json.loads(f.read_text()).get("agent_result") or {}).get("cost_usd") or 0.0
        except json.JSONDecodeError:
            pass
    out["total"] = out["proxy"] + out["teacher"]
    return {k: round(v, 4) for k, v in out.items()}


def balance_positive() -> bool:
    from pipeline.llm import Client
    try:
        return Client(os.devnull).balance_cny() > 0
    except Exception:  # noqa: BLE001 - network hiccup: treat as not yet
        return False


# ------------------------------------------------------------------------------------------------------ seeds
def stage_a_keys() -> list[str]:
    keys = []
    for f in sorted((ROOT / "runs/pipeline").glob("main_c*/stage_a.jsonl")):
        keys += [json.loads(l)["key"] for l in f.open() if l.strip()]
    return sorted(set(keys))


def content_only_pool() -> Path:
    """The run's seeds (decision 2026-11-26): the 1,100 sampled seeds that pass TU's seed rule (>= 5 files, >= 100
    lines in the final workspace) counting only files whose content was seen in the trajectory (replay
    final_workspace.files[].content_known, lines of those files)."""
    keys = set(stage_a_keys())
    out = []
    for line in open(ROOT / "data/seed_rows/replay.jsonl"):
        r = json.loads(line)
        if r["trial_name"] in keys:
            fs = [f for f in r["final_workspace"]["files"] if f.get("content_known")]
            if len(fs) >= 5 and sum(f["lines"] or 0 for f in fs) >= 100:
                out.append(r["trial_name"])
    p = BASE / "full_seeds.txt"
    p.write_text("\n".join(sorted(out)) + "\n")
    log(f"content-only pool: {len(out)} of {len(keys)} seeds, {sum(u_of(k) < M3_U for k in out)} with u < {M3_U} -> {p}")
    return p


def draw(n: int, rng: int, name: str, exclude: Path | None = None) -> Path:
    """Pool: every first-run seed (runs/pipeline/main_c*: all 1,100 went through its stage A) with u < 0.5
    (pipeline/m3_subset.py)."""
    pool = [k for k in stage_a_keys() if u_of(k) < 0.5]
    ex = set(exclude.read_text().split()) if exclude and exclude.exists() else set()
    pool = [k for k in pool if k not in ex]
    pick = random.Random(rng).sample(pool, n)
    p = BASE / f"{name}_seeds.txt"
    BASE.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(pick) + "\n")
    log(f"drew {n} of {len(pool)} (u < 0.5) with rng {rng} -> {p}")
    return p


def load_inputs(keys: list[str]) -> dict:
    import pyarrow.parquet as pq
    need = set(keys)
    out = {k: {} for k in keys}
    sr = ROOT / "data/seed_rows"  # the 1,100 + 600 reserve, plus the top-up's replayed seeds (pipeline/select_topup.py)
    for f in (sr / "trajectories.parquet", sr / "trajectories_topup.parquet"):
        if f.exists():
            for r in pq.read_table(f, columns=["trial_name", "conversations"]).to_pylist():
                if r["trial_name"] in need:
                    out[r["trial_name"]]["conversations"] = r["conversations"]
    for f in (sr / "replay.jsonl", sr / "replay_topup.jsonl"):
        if f.exists():
            for line in open(f):
                r = json.loads(line)
                if r["trial_name"] in need:
                    out[r["trial_name"]]["record"] = r
    return out


# ------------------------------------------------------------------------------------------------------ re-solves
def bake(key: str, image: str) -> str:
    """R1+ env = the completed image + the ENSURE_PYTEST step (pipeline/suite_check.py), committed (no docker build,
    so no build cache pins the image)."""
    tag = r1p_tag(key)
    if image_ok(tag):
        return tag
    with Sandbox(image, "rcc-bake", network=True, cpus=1, memory="2g") as sb:
        r = sb.exec(ENSURE_PYTEST, timeout=900)
        if r.exit_code != 0:
            raise RuntimeError(f"pytest bake failed: {r.output[-300:]}")
        c = subprocess.run(["docker", "commit", "--change", "LABEL mtu=1", "--change", "LABEL mtu.r1p=1",
                            "--change", "WORKDIR /app", sb.name, tag], capture_output=True, timeout=900)
        if c.returncode != 0:
            raise RuntimeError(f"commit failed: {c.stderr.decode()[:300]}")
    return tag


def resolve_done(arm: str, key: str) -> bool:
    ds, jd = RES / arm / "datasets" / job_name(key), RES / arm / "jobs" / job_name(key)
    return ds.exists() and jd.exists() and not job_incomplete(ds, jd)


def resolve(arm: str, key: str, instruction: str, image: str, test_src: str | None = None) -> dict:
    """One teacher trial on one task, as its own Harbor job (task built by pipeline.harbor_tasks.make_task)."""
    base, job = RES / arm, job_name(key)
    ds = base / "datasets" / job
    d = ds / key
    if not d.exists():
        if test_src is None:
            make_task(d, instruction, image, arm)
        else:
            make_task(d, instruction, image, arm, test_outputs_py=test_src)
            pre = bake(key, image)
            toml = (d / "task.toml").read_text()
            (d / "task.toml").write_text(toml.replace("[environment]\n", f'[environment]\ndocker_image = "{pre}"\n', 1))
            (d / "environment" / "Dockerfile").write_text(f"FROM {pre}\nWORKDIR /app\n")
    elif test_src is not None:
        bake(key, image)
    rc = 0
    if not resolve_done(arm, key):
        rc = ensure_job(TEACHER_MODE, ds, job, base / "jobs", 1, verify=test_src is not None)
    trials = []
    for f in sorted((base / "jobs" / job).glob("*/result.json")):
        r = json.loads(f.read_text())
        exc = r.get("exception_info") or {}
        if BALANCE_RE.search(exc.get("exception_message") or ""):
            raise Paused(f"{arm} {key}: teacher out of balance")
        trials.append({"trial": f.parent.name, "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                       "exception": exc.get("exception_type"), "cost_usd": (r.get("agent_result") or {}).get("cost_usd"),
                       "n_input_tokens": (r.get("agent_result") or {}).get("n_input_tokens")})
    if not resolve_done(arm, key):
        raise RuntimeError(f"{arm} {key}: re-solve job incomplete (rc {rc})")
    return {"rc": rc, "trials": trials, "reward": trials[0]["reward"] if trials else None}


def remove_images(key: str) -> None:
    """Exact names only: the seed's two tags and Harbor's `<trial dir lowercased>__env-main` images of its jobs."""
    for t in (img_tag(key), r1p_tag(key)):
        subprocess.run(["docker", "rmi", "-f", t], capture_output=True)
    own = {t.name.lower() + "__env-main" for arm in ("r1", "r1v", "r1plus")
           for t in (RES / arm / "jobs" / job_name(key)).glob("*") if t.is_dir()}
    refs = subprocess.run(["docker", "images", "--filter", "label=mtu=1", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout.split()
    for ref in refs:
        if ref.split(":")[0] in own:
            subprocess.run(["docker", "rmi", "-f", ref], capture_output=True)


# ------------------------------------------------------------------------------------------------------ per seed
class DynGate:
    """Counting gate whose limit is re-read on every acquire (live-adjustable semaphore)."""

    def __init__(self, limit_fn):
        self.limit_fn, self.n, self.cond = limit_fn, 0, threading.Condition()

    def __enter__(self):
        with self.cond:
            while self.n >= self.limit_fn():
                self.cond.wait(5)
            self.n += 1

    def __exit__(self, *exc):
        with self.cond:
            self.n -= 1
            self.cond.notify_all()


class Gate:
    """A stage starts only while load1 < 45 and spend < budget."""

    def __init__(self, budget: float):
        self.budget = budget

    def wait(self) -> None:
        while os.getloadavg()[0] >= 45:
            time.sleep(15)
        sp = spend()
        if sp["total"] >= self.budget:
            raise BudgetStop(f"spend {sp}")


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def run_seed(key: str, inp: dict, gate: Gate, do_resolve: bool = True) -> dict:
    d = SEEDS_DIR / key
    d.mkdir(parents=True, exist_ok=True)
    rec, sec = {"key": key, "u": round(u_of(key), 4)}, {}

    def timed(name, fn):
        if not (name in ("r1", "r1v", "r1plus") and resolve_done(name, key)):
            gate.wait()  # finished re-solves are only read back
        t0 = time.time()
        v = fn()
        sec[name] = round(time.time() - t0, 1)
        return v

    ir = _load(d / "intent.json") or timed("intent", lambda: stages.intent(inp["conversations"], inp["record"], key, d))
    rec["intent"] = {k: ir.get(k) for k in ("status", "trace_clipped", "prompt_chars", "turns", "stop_reason", "reemit")}
    r1v = ir["instruction_r1v"]
    tag = img_tag(key)
    comp = _load(d / "completion.json")
    if comp is None or not (d / "app.tar").exists():
        comp = timed("completion", lambda: stages.completion(inp["record"], r1v, key, d, tag))
    elif not image_ok(tag):
        raise RuntimeError("completed image missing (rebuild not implemented for the pilot)")
    rec["completion"] = {k: comp.get(k) for k in ("stop_reason", "turns", "tool_calls", "installs", "n_new_files",
                                                  "compactions", "created_path_collisions", "max_similarity",
                                                  "modified_full_files", "web_fetches", "cc_absent_in_image",
                                                  "cc_leftover_in_container", "cc_paths_in_app_tar")}
    j = _load(d / "judge.json") or timed("judge", lambda: stages.judge(tag, r1v, key, d))
    rec["judge"] = {k: j.get(k) for k in ("label", "stop_reason", "turns")}
    if j["label"] != "sufficient":
        rec["status"] = "insufficient" if j["label"] == "insufficient" else "judge_unparsed"
        rec["seconds"] = sec
        return rec
    rec["status"] = "sufficient"
    if do_resolve:
        if ir.get("instruction_r1"):
            rec["r1"] = timed("r1", lambda: resolve("r1", key, ir["instruction_r1"], tag))
        rec["r1v"] = timed("r1v", lambda: resolve("r1v", key, r1v, tag))
    if u_of(key) >= M3_U:  # Single-WS / verifier / R1+ on the u < 0.5 half only (decision 2026-11-26)
        rec["m3"] = "not_in_subset"
        rec["seconds"] = sec
        return rec
    s = _load(d / "single_ws.json") or timed("single_ws", lambda: stages.single_ws(tag, key, d))
    rec["single_ws"] = {k: s.get(k) for k in ("n_candidates", "dup_key_format", "stop_reason", "turns")}
    if not s["chosen"]:
        rec["m3"] = "no_candidate"
    else:
        rec["query"] = s["chosen"]
        v = _load(d / "verifier.json") or timed("verifier", lambda: stages.verifier(tag, s["chosen"], key, d))
        rec["verifier"] = {k: v.get(k) for k in ("status", "stop_reason", "turns", "reemit")}
        rec["verifier"]["check_reasons"] = (v.get("check") or {}).get("reasons")
        rec["verifier"]["n_tests"] = (v.get("check") or {}).get("n_tests")
        rec["m3"] = "verified" if v["status"] == "ok" else "verifier_" + v["status"]
        if v["status"] == "ok" and do_resolve:
            src = (d / "test_outputs.py").read_text()
            rec["r1plus"] = timed("r1plus", lambda: resolve("r1plus", key, s["chosen"], tag, src))
    rec["seconds"] = sec
    return rec


def run(seeds_file: Path, budget: float, keys: list[str] | None, do_resolve: bool) -> None:
    allk = [l.strip() for l in seeds_file.read_text().splitlines() if l.strip()]
    todo = [k for k in allk if not keys or k in keys]
    res_path = BASE / f"{seeds_file.stem.removesuffix('_seeds')}_results.jsonl"
    done = {json.loads(l)["key"] for l in res_path.open() if l.strip() and json.loads(l).get("status") != "error"} \
        if res_path.exists() else set()
    todo = [k for k in todo if k not in done]
    random.Random(20261130).shuffle(todo)  # run order: random, so the first seeds watched are representative
    inputs = load_inputs(todo)
    gate = Gate(budget)
    ctl = {"n": START_N}

    def ramp():
        """Live concurrency: start at 16; +8 every RAMP_S while load1 < 30, free disk >= 40 GB and
        errors stay low, up to 40; -8 (floor 8) when load1 > 45. control.json "seeds" overrides when present."""
        while not stop.is_set():
            time.sleep(RAMP_S)
            try:
                forced = json.loads((BASE / "control.json").read_text()).get("seeds")
            except (OSError, ValueError):
                forced = None
            l1, n0 = os.getloadavg()[0], ctl["n"]
            n_err = sum(1 for l in res_path.open() if '"status": "error"' in l) if res_path.exists() else 0
            if forced:
                ctl["n"] = int(forced)
            elif l1 > 45:
                ctl["n"] = max(8, n0 - 8)
            elif l1 < 30 and free_gb() >= 40 and n_err <= 2 and n0 < MAX_N:
                ctl["n"] = min(MAX_N, n0 + 8)
            if ctl["n"] != n0:
                log(f"concurrency {n0} -> {ctl['n']} (load1 {l1:.0f}, free {free_gb():.0f} GB, errors {n_err})")
    seeds_gate = DynGate(lambda: ctl["n"])
    lock, stop = threading.Lock(), threading.Event()
    log(f"start: {len(todo)} seeds, budget ${budget}, spend so far {spend()}")

    def one(key):
        with seeds_gate:
            if stop.is_set():
                return
            while free_gb() < MIN_FREE_GB or mem_gb() < MIN_MEM_GB:
                time.sleep(60)
            log(f"start {key}")
            t0 = time.time()
            while True:
                try:
                    rec = run_seed(key, inputs[key], gate, do_resolve)
                    break
                except Paused as e:
                    log(f"PAUSED {key}: {e}; waiting for a positive balance")
                    while not balance_positive():
                        time.sleep(300)
                    log(f"resume {key}")
                except BudgetStop as e:
                    stop.set()
                    log(f"STOP budget: {e}")
                    return
                except Exception as e:  # noqa: BLE001 - record and continue
                    rec = {"key": key, "status": "error", "error": f"{type(e).__name__}: {e}",
                           "trace": traceback.format_exc()[-3000:]}
                    break
            rec["wall_s"] = round(time.time() - t0, 1)
            pending = any((RES / a / "datasets" / job_name(key)).exists() and not resolve_done(a, key)
                          for a in ("r1", "r1v", "r1plus"))
            if not pending and rec.get("status") != "error":
                remove_images(key)
            with lock, res_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"done {key}: {rec.get('status')} m3={rec.get('m3')} {rec['wall_s']}s spend ${spend()['total']:.2f}")

    threading.Thread(target=ramp, daemon=True).start()
    th = [threading.Thread(target=one, args=(k,)) for k in todo]
    for t in th:
        t.start()
        time.sleep(1)
    for t in th:
        t.join()
    log(f"finished; spend {spend()}")


def dryrun(n_prompt_seeds: int = 3) -> None:
    """No API spend. (1) Every stage prompt for a few pilot seeds, written for inspection. (2) Container plumbing:
    network, the proxy from inside a container, Claude Code install/removal and commit. (3) One real Claude Code call
    through the proxy: with the balance empty it must raise Paused (402), not record an outcome."""
    from pipeline.cc.executor import CCSandbox, cc_absent, run_cc
    out = BASE / "dryrun"
    out.mkdir(parents=True, exist_ok=True)
    keys = [l.strip() for l in (BASE / "pilot_seeds.txt").read_text().splitlines() if l.strip()][:n_prompt_seeds]
    inputs = load_inputs(keys)
    report = {"prompts": {}}
    for k in keys:
        d = out / k
        d.mkdir(exist_ok=True)
        p, meta = stages.intent_prompt(inputs[k]["conversations"], inputs[k]["record"])
        (d / "intent.prompt.txt").write_text(p)
        import tempfile
        from pipeline.cc.workspace import layout_listing
        from pipeline.replay.materialize import materialize
        with tempfile.TemporaryDirectory() as tmp:
            inv = materialize(inputs[k]["record"], f"{tmp}/app")
        cp = stages.fill(stages.BOX["completion"], **{"<ORIGINAL_INSTRUCTION>": meta["instruction_r1v"],
                                                      "<DOCKER_LAYOUT_FILES>": layout_listing(inv, inputs[k]["record"].get("e0_dirs", []))})
        (d / "completion.prompt.txt").write_text(cp)
        (d / "judge.prompt.txt").write_text(stages.fill(stages.BOX["judge"], **{"<TASK_INSTRUCTION>": meta["instruction_r1v"]}))
        (d / "single_ws.prompt.txt").write_text(stages.fill(stages.BOX["single_ws"], **{"<WORKSPACE_FILE_INVENTORY>": "(inventory of the completed image)"}))
        (d / "verifier.prompt.txt").write_text(stages.verifier_prompt("(the chosen Single-WS task)"))
        report["prompts"][k] = {"intent_chars": meta["prompt_chars"], "trace_clipped": meta["trace_clipped"],
                                "completion_chars": len(cp)}
    # (2) plumbing
    with CCSandbox("ubuntu:24.04", "dry", mount=False) as sb:
        sb.install_cc()
        report["cc_version"] = sb.exec("/opt/mtu-cc/claude --version", timeout=60).output.strip()
        report["pypi_reachable"] = sb.exec("apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq curl >/dev/null 2>&1; "
                                           "curl -s -o /dev/null -w '%{http_code}' https://pypi.org/simple/pip/", timeout=600).output.strip()
        report["proxy_from_container"] = sb.exec("curl -s -o /dev/null -w '%{http_code}' -X POST http://172.17.0.1:18765/v1/messages "
                                                 "-H 'x-api-key: wrong' -d '{}'", timeout=60).output.strip()
        report["key_env_in_container"] = sb.exec("env | grep -ci deepseek; true", timeout=30).output.strip()
        report["cc_leftover"] = sb.remove_cc()
        sb.commit("mtu-rcc-dry:plumbing")
    report["cc_absent_in_image"] = cc_absent("mtu-rcc-dry:plumbing")
    subprocess.run(["docker", "rmi", "-f", "mtu-rcc-dry:plumbing"], capture_output=True)
    # (3) one Claude Code call; empty balance -> Paused
    with CCSandbox("ubuntu:24.04", "dry", cpus=1, memory="2g") as sb:
        try:
            r = run_cc("Reply with the word ok.", sb, "rcc|dryrun|probe", out / "probe_transcript.jsonl", max_turns=1,
                       wall_s=300)
            report["probe"] = {"paused": False, "stop_reason": r.stop_reason, "final": r.final_text[:200]}
        except Paused as e:
            report["probe"] = {"paused": True, "msg": str(e)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seeds")
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--rng", type=int, default=20261130)
    s.add_argument("--name", default="pilot")
    s.add_argument("--exclude", type=Path)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=Path, required=True)
    r.add_argument("--budget", type=float, required=True)
    r.add_argument("--keys", nargs="*")
    r.add_argument("--no-resolve", action="store_true")
    sub.add_parser("dryrun")
    sub.add_parser("pool")
    a = ap.parse_args()
    if a.cmd == "pool":
        content_only_pool()
    elif a.cmd == "dryrun":
        dryrun()
    elif a.cmd == "seeds":
        draw(a.n, a.rng, a.name, a.exclude)
    else:
        run(a.seeds, a.budget, a.keys, not a.no_resolve)


if __name__ == "__main__":
    main()
