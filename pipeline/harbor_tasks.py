"""Package reconstructed environments as Harbor tasks for re-solving (R1, R1v, R1+).

The environment is the committed completion image (`mtu-recon:<tag>`). R1/R1v tasks name it as
`docker_image`, so Harbor runs it as is: a `FROM <image>` build would leave build cache that pins the
image layers after `docker rmi`. R1+ tasks are built, because they add a pytest layer.
Fields mirror the original NVIDIA tasks (1 CPU, 2G, 900 s), so O and R runs get the same budgets.
"""
from __future__ import annotations

from pathlib import Path

TASK_TOML = """version = "1.0"

[metadata]
tags = ["mtu", "{arm}"]

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 900.0

[environment]
{docker_image}build_timeout_sec = 600.0
cpus = 1
memory = "2G"
"""

NO_TEST_SH = """#!/bin/bash
# R1 / R1v tasks are not verifier-filtered (TU Appendix D). Jobs run with --disable-verification.
mkdir -p /logs/verifier && echo 0 > /logs/verifier/reward.txt
"""


def make_task(dest: str | Path, instruction: str, image: str, arm: str, test_outputs_py: str | None = None) -> Path:
    d = Path(dest)
    (d / "environment").mkdir(parents=True, exist_ok=True)
    (d / "tests").mkdir(parents=True, exist_ok=True)
    (d / "instruction.md").write_text(instruction.strip() + "\n")
    prebuilt = f'docker_image = "{image}"\n' if test_outputs_py is None else ""
    (d / "task.toml").write_text(TASK_TOML.format(arm=arm, docker_image=prebuilt))
    if test_outputs_py is None:
        (d / "environment" / "Dockerfile").write_text(f"FROM {image}\nWORKDIR /app\n")
    else:
        from pipeline.suite_check import ENSURE_PYTEST  # same pytest version as the original tasks' base images
        (d / "environment" / "Dockerfile").write_text(
            f"FROM {image}\nRUN bash -c {ENSURE_PYTEST!r}\nWORKDIR /app\n")
    if test_outputs_py is None:
        (d / "tests" / "test.sh").write_text(NO_TEST_SH)
    else:
        # R1+ new tasks: verifier suite, run the same way as the original tasks' test.sh
        # (pytest is installed in the image by the verifier stage).
        (d / "tests" / "test_outputs.py").write_text(test_outputs_py)
        (d / "tests" / "test.sh").write_text(
            "#!/bin/bash\nmkdir -p /logs/verifier\ncd /app\n"
            "python3 -m pytest /tests/test_outputs.py -rA -p no:cacheprovider\n"
            "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n")
    (d / "tests" / "test.sh").chmod(0o755)
    return d
