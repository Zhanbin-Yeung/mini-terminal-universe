"""Run, resume and check Harbor re-solve jobs (vm/harbor_run.sh).

ensure_job() is the one entry point every re-solve goes through (O, R1, R1v, R1+, the teacher reference): it launches
the job, or resumes it if a previous run was interrupted, and resumes trials that failed before the agent ever ran.
  job_incomplete     dataset tasks with no finished trial in the job (cancelled and out-of-balance trials do not
                     count as finished; other agent exceptions, such as timeouts, are legitimate outcomes);
  env_start_failures trials that never started their agent (infrastructure, not an outcome), set aside under
                     <base>/envfail/ and resumed at most MAX_ENV_RESUMES times per task;
  BALANCE_RE         the API's out-of-balance error (HTTP 402): never an outcome, the trial is re-run.
Standard library only.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BALANCE_RE = re.compile(r"insufficient[_ ]balance|\b402\b|payment required", re.I)
MAX_ENV_RESUMES = 2  # per task; a task whose environment still fails to start after this is kept as is


def balance_exc_types(jobdir: Path) -> set[str]:
    out = set()
    for f in jobdir.glob("*/result.json"):
        try:
            exc = json.loads(f.read_text()).get("exception_info") or {}
        except json.JSONDecodeError:
            continue
        if BALANCE_RE.search(exc.get("exception_message") or ""):
            out.add(exc.get("exception_type") or "")
    return out - {""}


def env_log(jobdir: Path) -> Path:
    return jobdir.parent.parent / "envfail_resumes.log"


def image_gone(jobdir: Path, task: str) -> bool:
    """The task names a prebuilt image that no longer exists (it needs a rebuild before any re-run)."""
    toml = jobdir.parent.parent / "datasets" / jobdir.name / task / "task.toml"
    m = re.search(r'^docker_image = "([^"]+)"', toml.read_text(), re.M) if toml.exists() else None
    return bool(m) and subprocess.run(["docker", "image", "inspect", m.group(1)], capture_output=True).returncode != 0


def env_start_failures(jobdir: Path) -> dict[str, Path]:
    """Trials to resume because they failed before the agent ever ran (e.g. the tmux setup), by task name.

    Infrastructure, not an outcome. A task already resumed MAX_ENV_RESUMES times is no longer listed, nor are
    the re-solve arms of a chunk marked DONE (no driver revisits it) nor tasks whose image is gone.
    """
    if jobdir.name in ("r1", "r1v", "o") and (jobdir.parent.parent / "DONE").exists():
        return {}
    log = env_log(jobdir).read_text() if env_log(jobdir).exists() else ""
    out = {}
    for f in jobdir.glob("*/result.json"):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        exc = r.get("exception_info") or {}
        if not exc or r.get("agent_execution") or exc.get("exception_type") == "CancelledError" \
                or BALANCE_RE.search(exc.get("exception_message") or ""):
            continue
        task = r.get("task_name") or f.parent.name
        if log.count(f" resume {jobdir.name} {task} ") < MAX_ENV_RESUMES and not image_gone(jobdir, task):
            out[task] = f.parent
    return out


def job_incomplete(dataset: Path, jobdir: Path) -> list[str]:
    """Tasks in `dataset` with no finished trial in `jobdir`.

    A trial is finished if it wrote result.json and was not cancelled. Other agent exceptions,
    such as timeouts, are legitimate outcomes. Environment-start failures are not (see env_start_failures).
    """
    expected = {p.name for p in dataset.iterdir()}
    finished = set()
    retry = set(env_start_failures(jobdir).values())
    for f in jobdir.glob("*/result.json"):
        if f.parent in retry:
            continue
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        exc = r.get("exception_info") or {}
        if exc.get("exception_type") == "CancelledError" or BALANCE_RE.search(exc.get("exception_message") or ""):
            continue  # interrupted, or the API ran out of balance: not a real outcome, so re-run it
        # Trial dir names are truncated by Harbor, so use the recorded task path: its basename is the dataset
        # entry name. Not task_name: for O the entry is a symlink named by seed key, while task_name is the
        # original task's name.
        finished.add(Path((r.get("task_id") or {}).get("path", "")).name or r.get("task_name"))
    return sorted(expected - finished)


def ensure_job(mode: str, dataset: Path, job: str, jobs_dir: Path, n: int, verify: bool) -> int:
    """Run the job, or resume it if a previous run was interrupted (e.g. SIGTERM from another process).

    Trials that failed to start their environment are set aside (under <base>/envfail/) and resumed too.
    """
    jobdir = jobs_dir / job
    rc = 0
    if not jobdir.exists():
        rc = harbor(mode, dataset, job, jobs_dir, n, verify)
    elif job_incomplete(dataset, jobdir):
        rc = resume(dataset, jobdir)
    while env_start_failures(jobdir):
        rc = resume(dataset, jobdir)
    return rc


def resume(dataset: Path, jobdir: Path) -> int:
    for task, trial in env_start_failures(jobdir).items():
        aside = jobdir.parent.parent / "envfail" / jobdir.name
        aside.mkdir(parents=True, exist_ok=True)
        trial.rename(aside / trial.name)
        with env_log(jobdir).open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} resume {jobdir.name} {task} "
                    f"(environment-start failure, set aside {trial.name})\n")
        print(f"[harbor] env-start failure, resuming: {jobdir.name} {task}", flush=True)
    print(f"[harbor] resuming {jobdir.name}: {len(job_incomplete(dataset, jobdir))} unfinished tasks", flush=True)
    extra = []
    for t in sorted(balance_exc_types(jobdir)):
        extra += ["-f", t]
    return subprocess.run([str(ROOT / "vm/harbor_run.sh"), "resume-teacher", "-p", str(jobdir)] + extra,
                          cwd=ROOT).returncode


def harbor(mode: str, dataset: Path, job: str, jobs_dir: Path, n: int, verify: bool) -> int:
    """First launch of a job. ensure_job() looks this name up at call time, so a driver may replace it
    (pipeline/teacher_ref.py does, to add agent kwargs)."""
    args = [str(ROOT / "vm/harbor_run.sh"), mode, "-p", str(dataset), "-o", str(jobs_dir), "--job-name", job,
            "-n", str(n), "-k", "1", "-q", "-y"]
    if not verify:
        args.append("--disable-verification")
    if mode.startswith("teacher"):
        args += ["--artifact", "/app"]  # keep each re-solve's final workspace (verifier-accuracy and replay analyses)
    print(f"[harbor] {job}: {len(list(dataset.iterdir()))} tasks", flush=True)
    return subprocess.run(args, cwd=ROOT).returncode
