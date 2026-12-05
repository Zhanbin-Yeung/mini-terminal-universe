"""The verifier contract (TU §3.3 and Appendix D), enforced in code on a delivered test suite.

The verifier agent's own report is not trusted. check_suite() re-runs the delivered test_outputs.py in a FRESH
container of the completed image and checks:
  static : 1..18 tests; no skip/skipif/importorskip/xfail; no __file__
  dynamic: 0 collection/infrastructure errors; >=1 failing test (the gap is real); every non-failing test passes;
           the failing set equals the agent's reported red_tests; /app is byte-identical before and after the run
           (tests never write into /app); junit testcases match pytest's own summary line.
ENSURE_PYTEST installs the pinned pytest the same way in every image that runs a suite (the check, the R1+ task
images, the analysis re-runs).
"""
from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET

from pipeline.sandbox import Sandbox

PYTEST_VERSION = "9.2.0"
ENSURE_PYTEST = (
    "command -v python3 >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
    "python3 python3-pip >/dev/null); python3 -c 'import pytest' 2>/dev/null || python3 -m pip install -q "
    f"--break-system-packages pytest=={PYTEST_VERSION} 2>/dev/null || (apt-get update -qq && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip >/dev/null && python3 -m pip install -q "
    f"--break-system-packages pytest=={PYTEST_VERSION}); python3 -c 'import pytest; print(pytest.__version__)'"
)
FORBIDDEN = re.compile(r"pytest\.skip|skipif|importorskip|xfail|__file__|mark\.skip")
APP_HASH = ("cd /app && find . \\( -path ./.git -o -name __pycache__ -o -name .pytest_cache \\) -prune -o "
            "-type f ! -name '*.pyc' -print0 | sort -z | xargs -0 -r md5sum | md5sum")


def count_tests(src: str) -> int:
    tree = ast.parse(src)
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            n += 1
    return n


def check_suite(image: str, test_src: str, reported_red: list[str]) -> dict:
    res = {"ok": False, "reasons": []}
    try:
        n = count_tests(test_src)
    except SyntaxError as e:
        res["reasons"].append(f"syntax: {e}")
        return res
    res["n_tests"] = n
    if not 1 <= n <= 18:
        res["reasons"].append(f"n_tests={n}")
    if FORBIDDEN.search(test_src):
        res["reasons"].append("forbidden construct (skip/xfail/__file__)")
    with Sandbox(image, "vcheck", network=True, cpus=1, memory="2g") as sb:
        ens = sb.exec(ENSURE_PYTEST, timeout=600)
        if ens.exit_code != 0:
            res["reasons"].append("pytest unavailable: " + ens.output[-300:])
            return res
        before = sb.exec(APP_HASH, timeout=120).output.strip()
        sb.write_file("/tmp/mtu_tests/test_outputs.py", test_src)
        # cwd /app mirrors the grading harness (tests/test.sh: `cd /app; python3 -m pytest /tests/test_outputs.py`),
        # where `python -m` puts /app on sys.path. Writes into /app are still caught below.
        run = sb.exec("cd /app && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /tmp/mtu_tests/test_outputs.py -rA -p no:cacheprovider "
                      "--junitxml=/tmp/mtu_junit.xml -q", timeout=900)
        after = sb.exec(APP_HASH, timeout=120).output.strip()
        # Read the junit report in full: exec() truncates long output in the middle, which silently drops testcases
        # yet can leave well-formed XML (a 17.6 kB report once lost 1 of 9 testcases).
        xml = sb.exec("cat /tmp/mtu_junit.xml", timeout=60, max_chars=10 ** 9).output
    res["pytest_exit"] = run.exit_code
    res["pytest_tail"] = run.output[-1500:]
    if before != after:
        res["reasons"].append("tests modified /app")
    try:
        root = ET.fromstring(xml[xml.find("<"):])
    except ET.ParseError:
        res["reasons"].append("no junit xml (collection/infrastructure failure)")
        return res
    passed, failed, errored = [], [], []
    for tc in root.iter("testcase"):
        name = tc.get("name")
        if tc.find("error") is not None:
            errored.append(name)
        elif tc.find("failure") is not None:
            failed.append(name)
        elif tc.find("skipped") is not None:
            errored.append(name)
        else:
            passed.append(name)
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is not None and int(suite.get("errors", 0)) > len(errored):
        errored.append("<collection>")
    res.update(passed=passed, failed=failed, errored=errored)
    # cross-check: junit testcases must match pytest's own summary line (e.g. "8 failed, 1 passed in 0.49s")
    summary = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|errors)\b", run.output.splitlines()[-1] if run.output.strip() else "")}
    n_summary = summary.get("passed", 0) + summary.get("failed", 0)
    if summary and n_summary != len(passed) + len(failed):
        res["reasons"].append(f"junit incomplete: {len(passed)}+{len(failed)} testcases vs pytest summary {summary}")
    if errored:
        res["reasons"].append(f"errors: {errored[:5]}")
    if not failed:
        res["reasons"].append("no failing test on the initial workspace (gap not real)")
    rep = {r.split("::")[-1] for r in reported_red}
    if rep and set(failed) != rep:
        res["reasons"].append(f"failing set {sorted(failed)} != reported red {sorted(rep)}")
    res["ok"] = not res["reasons"]
    return res
