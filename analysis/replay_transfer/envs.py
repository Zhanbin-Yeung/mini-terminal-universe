"""Phase-2 environments for replay transfer (positive control, TU Table 5: replay-only vs completed).

The ORIGINAL task's recorded O commands are replayed into a degraded copy of its environment and graded with the
ORIGINAL task's official tests:
  e0         plain ubuntu:24.04 + the stage-1 replay workspace E0 in /app, materialized exactly as the completion stage
             started from it (pipeline.replay.materialize, default policy; record from data/seed_rows/replay.jsonl
             or replay_topup.jsonl, the same files pipeline.cc.rerun reads)
  completed  the completed reconstructed environment (runs/pipeline/rerun_cc/seeds/<seed>/), rebuilt with the
             pipeline's own builder pipeline.cc.rebuild_image (exact from app.tar when the completion agent installed
             nothing, else an install replay, as in the verifier-accuracy study), under our own tag
             `mtu-rtrecon:<seed>`; removed by exact name after its trial. The builder runs in a
             `uv run --with pandas --with pyarrow` subprocess (this file's CLI), outside the Harbor venv.
Expected: e0 < completed < original.

Grader: tests/ is the original task's tests/, with the official script renamed test_official.sh and a thin
test.sh in front that installs python3 + pip ONLY when they are missing (plain ubuntu has neither, and the
official script runs `pip install` under `set -e`, which would end the grade before pytest). It is a no-op on
environments that have them, and it records what it did in /logs/verifier/bootstrap.txt.

Fidelity analysis: reads original task dirs, so it lives in analysis/, never in pipeline/.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "runs/analysis/replay_transfer/tasks"

BOOTSTRAP = """#!/bin/bash
# mtu replay-transfer phase 2: make the official grader runnable where python3/pip are missing.
mkdir -p /logs/verifier
if ! command -v python3 >/dev/null 2>&1 || ! python3 -m pip --version >/dev/null 2>&1; then
  echo "installed python3+pip for the grader" > /logs/verifier/bootstrap.txt
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 python3-pip) \\
    > /logs/verifier/bootstrap.log 2>&1 || echo "bootstrap install failed" >> /logs/verifier/bootstrap.txt
else
  echo "no-op" > /logs/verifier/bootstrap.txt
fi
cd /app 2>/dev/null || true
exec bash /tests/test_official.sh
"""


def recon_image_tag(seed: str) -> str:
    return "mtu-rtrecon:" + re.sub(r"[^A-Za-z0-9_.-]", "_", seed)[:120].lower()


@lru_cache(maxsize=1)
def _replay_records() -> dict:
    out = {}
    for name in ("replay.jsonl", "replay_topup.jsonl"):   # same sources and precedence as pipeline.cc.rerun
        with open(ROOT / "data/seed_rows" / name) as f:
            for line in f:
                r = json.loads(line)
                out[r["trial_name"]] = r
    return out


def recon_dir(seed: str) -> Path:
    """The pipeline run's reconstructed environment (app.tar + completion transcript) of a seed."""
    d = ROOT / "runs/pipeline/rerun_cc/seeds" / seed
    if not (d / "app.tar").is_file():
        raise FileNotFoundError(f"no v2 recon dir for {seed}")
    return d


def _copy_tests(orig: Path, dst: Path) -> None:
    t = dst / "tests"
    if t.exists():
        shutil.rmtree(t)
    shutil.copytree(orig / "tests", t, symlinks=False)
    (t / "test.sh").rename(t / "test_official.sh")
    (t / "test.sh").write_text(BOOTSTRAP)
    (t / "test.sh").chmod(0o755)


def _task_toml(orig: Path, docker_image: str | None) -> str:
    txt = (orig / "task.toml").read_text()
    txt = re.sub(r'(?m)^docker_image\s*=.*\n', "", txt)
    if docker_image:
        txt = re.sub(r"(?m)^\[environment\]\n", f'[environment]\ndocker_image = "{docker_image}"\n', txt)
    return txt


def prepare(seed: str, clean_dir: str, env: str) -> Path:
    """Write the Harbor task dir for (seed, env). Idempotent. For `completed` the image must be built separately."""
    from pipeline.replay.materialize import materialize
    orig = ROOT / "data/tasks/clean" / clean_dir
    d = TASKS / env / seed
    (d / "environment").mkdir(parents=True, exist_ok=True)
    shutil.copy(orig / "instruction.md", d / "instruction.md")
    _copy_tests(orig, d)
    if env == "e0":
        app = d / "environment/app"
        if app.exists():
            shutil.rmtree(app)
        inv = materialize(_replay_records()[seed], str(app))
        (d / "environment/e0_inventory.json").write_text(json.dumps(inv))
        (d / "environment/Dockerfile").write_text("FROM ubuntu:24.04\nCOPY app/ /app/\nWORKDIR /app\n")
        (d / "task.toml").write_text(_task_toml(orig, None))
    elif env == "completed":
        tag = recon_image_tag(seed)
        (d / "environment/Dockerfile").write_text(f"FROM {tag}\nWORKDIR /app\n")
        (d / "task.toml").write_text(_task_toml(orig, tag))
    else:
        raise ValueError(env)
    return d


def image_exists(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def build_completed(seed: str) -> dict:
    """Rebuild the completed reconstructed environment under our own tag (skips if present)."""
    tag = recon_image_tag(seed)
    if image_exists(tag):
        return {"image": tag, "skipped": True}
    recon_dir(seed)   # fail early if the seed has no v2 recon dir
    p = subprocess.run(["uv", "run", "--with", "pandas", "--with", "pyarrow", "python", "-I", __file__, "build", seed],
                       cwd=ROOT, capture_output=True, text=True)
    lines = p.stdout.strip().splitlines()
    if p.returncode != 0 or not lines:
        raise RuntimeError(f"rebuild of {seed} failed (rc {p.returncode}): {p.stderr.strip()[-500:]}")
    return json.loads(lines[-1])


def remove_completed(seed: str) -> None:
    """Remove our rebuilt image by exact name, only if it carries label mtu=1."""
    tag = recon_image_tag(seed)
    p = subprocess.run(["docker", "image", "inspect", "--format", "{{index .Config.Labels \"mtu\"}}", tag],
                       capture_output=True, text=True)
    if p.returncode == 0 and p.stdout.strip() == "1":
        subprocess.run(["docker", "rmi", tag], capture_output=True)


if __name__ == "__main__":   # python -I analysis/replay_transfer/envs.py build SEED  (run by build_completed)
    import sys
    sys.path.insert(0, str(ROOT))
    from pipeline.cc.rebuild_image import rebuild
    assert sys.argv[1] == "build", sys.argv
    print(json.dumps(rebuild(sys.argv[2], tag=recon_image_tag(sys.argv[2]), allow_replay=True)), flush=True)
