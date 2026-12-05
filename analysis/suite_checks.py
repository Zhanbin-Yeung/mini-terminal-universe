"""Record-only checks of the verified Single-WS suites (runs/pipeline/rerun_cc). They never filter.

    python -m analysis.suite_checks [--workers 8] [--only static|stub] [--keys K ...]

Population: every seed whose final record (rerun_cc/final_results.jsonl) has m3 == "verified" (456).
  1. static: answer-literal coverage of the Single-WS query (analysis/anchors.py answer_literals / num_in; no model,
     no container). answer_cov = matched / answer literals (None when the suite has none). Flags at the thresholds
     0.5 / 0.7 / 0.9 (min 3 literals), and the exploratory flag_v2 = flag_0.5 AND the suite builds no inputs of its own
     (no tempfile / tmp_path / TemporaryDirectory / mkdtemp / tmpdir / "/tmp/" in the source), i.e. it only grades the
     shipped data against literals the instruction already states.
  2. stub: the outputs the query names (every /app/... path in the query that does not exist in the initial
     workspace) get placeholder content (*.py / *.sh / no extension -> executable that prints "placeholder" and exits
     0; *.json -> {}; anything else -> "placeholder\n"), then the suite runs; a strict suite fails (>= 1 failing test).
     Records the suite fail rate and the share of tests that pass under the stub.
     The completed image was removed after each seed's re-solves, so it is rebuilt with pipeline.cc.workspace.rebuild
     (ubuntu:24.04, /app from app.tar, the completion agent's install commands replayed whole, /app restored
     byte-for-byte, LABEL mtu=1 + mtu.rebuilt=1) under the tag mtu-rcc-diag:<key>, and removed right after the probe
     (rmi_rebuilt: exact tag, label checked). Install commands come from the Claude Code stream transcript via
     pipeline.cc.executor.parse_stream and the INSTALL_RE filter stages.completion used for setup.sh; they are passed
     in a staging dir as one {"tool": "bash", "args": {"command": ...}} line each, the format workspace.rebuild reads.
     Seeds with installs are a replay, not the exact committed image (n_install and failed_lines are recorded).
Sealing: reads only the reconstructed environments and the verifier's outputs. No API calls.
Outputs next to final_results.jsonl: m3_static_check.{json,csv}, m3_stub_probe.{json,jsonl}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import tarfile
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analysis.anchors import answer_literals, num_in
from pipeline.cc.executor import parse_stream
from pipeline.cc.workspace import INSTALL_RE, rebuild, rmi_rebuilt
from pipeline.sandbox import Sandbox
from pipeline.suite_check import ENSURE_PYTEST

ROOT = Path(__file__).resolve().parents[1]
RCC = ROOT / "runs/pipeline/rerun_cc"
SEEDS = RCC / "seeds"
THRESHOLDS = (0.5, 0.7, 0.9)
MIN_LITERALS = 3
FIXTURE_RE = re.compile(r"tempfile|tmp_path|TemporaryDirectory|mkdtemp|tmpdir|/tmp/")
PATH_RE = re.compile(r"/app/[A-Za-z0-9_./{}-]*[A-Za-z0-9_]")


def stub_commands(query: str, existing: set[str]) -> list[str]:
    cmds = []
    for p in sorted(set(PATH_RE.findall(query))):
        if "{" in p or p.rstrip("/") == "/app" or p.lstrip("/") in existing:
            continue
        q = shlex.quote(p)
        cmds.append(f"mkdir -p $(dirname {q})")
        suffix = Path(p).suffix
        if suffix in (".py", ".sh", ""):
            shebang = "#!/usr/bin/env python3" if suffix == ".py" else "#!/bin/bash"
            body = 'print("placeholder")' if suffix == ".py" else "echo placeholder"
            cmds.append(f"printf '%s\\n%s\\n' {shlex.quote(shebang)} {shlex.quote(body)} > {q} && chmod +x {q}")
        elif suffix == ".json":
            cmds.append(f"echo '{{}}' > {q}")
        else:
            cmds.append(f"echo placeholder > {q}")
    return cmds


def probe(base: Path, key: str, image: str, query: str) -> dict:
    out = base / "recon" / key
    existing = {m.name.lstrip("./") for m in tarfile.open(out / "app.tar").getmembers()}
    cmds = stub_commands(query, existing)
    src = (out / "test_outputs.py").read_text()
    with Sandbox(image, "stub", network=True, cpus=1, memory="2g") as sb:
        sb.exec(ENSURE_PYTEST, timeout=600)
        for c in cmds:
            sb.exec(c, timeout=60)
        sb.write_file("/tmp/mtu_tests/test_outputs.py", src)
        run = sb.exec("cd /tmp && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /tmp/mtu_tests/test_outputs.py -q "
                      "-p no:cacheprovider", timeout=900)
    last = run.output.strip().splitlines()[-1] if run.output.strip() else ""
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|errors)\b", last)}
    total = sum(counts.values())
    return {"chunk": base.name, "key": key, "stub_files": sum(1 for c in cmds if not c.startswith("mkdir")),
            "summary": last, "suite_fails": counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0) > 0,
            "pass_share_under_stub": round(counts.get("passed", 0) / total, 3) if total else None}


def population() -> list[tuple[str, str]]:
    out = []
    for l in (RCC / "final_results.jsonl").open():
        r = json.loads(l)
        if r.get("m3") == "verified":
            out.append((r["key"], r["query"]))
    return out


def static(pop) -> None:
    rows = []
    for key, query in pop:
        src = (SEEDS / key / "test_outputs.py").read_text()
        try:
            strs, nums = answer_literals(src)
        except SyntaxError:
            rows.append({"key": key, "parse_error": True})
            continue
        hit = sum(s in query for s in strs) + sum(num_in(v, query) for v in nums)
        n = len(strs) + len(nums)
        rows.append({"key": key, "parse_error": False, "n_str": len(strs), "n_num": len(nums), "n_answer": n,
                     "matched": hit, "answer_cov": round(hit / n, 4) if n else None,
                     "own_fixtures": bool(FIXTURE_RE.search(src))})
    for r in rows:
        for t in THRESHOLDS:
            r[f"flag_{t}"] = bool(r.get("n_answer", 0) >= MIN_LITERALS and r["answer_cov"] >= t)
        r["flag_v2"] = bool(r.get("flag_0.5") and not r.get("own_fixtures", True))
    ok = [r for r in rows if r.get("answer_cov") is not None]
    res = {"n": len(rows), "parse_errors": sum(r.get("parse_error", False) for r in rows),
           "no_answer_literals": sum(r.get("n_answer", 0) == 0 for r in rows if not r.get("parse_error")),
           "min_literals": MIN_LITERALS,
           "flagged": {str(t): sum(r[f"flag_{t}"] for r in rows) for t in THRESHOLDS + ("v2",)},
           "answer_cov_mean": round(sum(r["answer_cov"] for r in ok) / len(ok), 4) if ok else None}
    (RCC / "m3_static_check.json").write_text(json.dumps(res, indent=1))
    with open(RCC / "m3_static_check.csv", "w", newline="") as f:
        cols = ["key", "parse_error", "n_str", "n_num", "n_answer", "matched", "answer_cov", "own_fixtures"] + \
            [f"flag_{t}" for t in THRESHOLDS + ("v2",)]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("static:", json.dumps(res), flush=True)


def stage(key: str, tmp: Path) -> Path:
    """Staging layout of workspace.rebuild and probe: <base>/recon/<key>/{app.tar, test_outputs.py, transcript.jsonl}."""
    d = tmp / "recon" / key
    d.mkdir(parents=True)
    for f in ("app.tar", "test_outputs.py"):  # real files: docker cp copies a symlink as a link
        try:
            os.link(SEEDS / key / f, d / f)
        except OSError:
            shutil.copy(SEEDS / key / f, d / f)
    cmds = [c["args"]["command"] for c in parse_stream((SEEDS / key / "transcript.jsonl").read_text())["commands"]
            if c["tool"] == "bash" and c["args"] and INSTALL_RE.search(c["args"].get("command") or "")]
    with open(d / "transcript.jsonl", "w") as f:
        for c in cmds:
            f.write(json.dumps({"tool": "bash", "args": {"command": c}}) + "\n")
    return tmp


def stub_one(key: str, query: str) -> dict:
    tag = "mtu-rcc-diag:" + key.lower()[:120]
    with tempfile.TemporaryDirectory(prefix="mtu-rcc-diag-") as t:
        base = stage(key, Path(t))
        try:
            rb = rebuild(base / "recon" / key, tag=tag)
            r = probe(base, key, tag, query)
            r.pop("chunk", None)
            r.update(n_install=rb["setup_lines"], failed_lines=rb["failed_lines"], exact_image=rb["setup_lines"] == 0)
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            r = {"key": key, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            rmi_rebuilt(tag)
    return r


def stub(pop, workers: int) -> None:
    out = RCC / "m3_stub_probe.jsonl"
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    lock = threading.Lock()

    def one(kq):
        r = stub_one(*kq)
        with lock, out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps({k: r.get(k) for k in ("key", "suite_fails", "pass_share_under_stub", "error")}), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [kq for kq in pop if kq[0] not in done]))
    res = [json.loads(l) for l in out.open()]
    ok = [r for r in res if "error" not in r]
    shares = [r["pass_share_under_stub"] for r in ok if r["pass_share_under_stub"] is not None]
    summ = {"n": len(res), "errors": len(res) - len(ok),
            "suite_fail_rate": round(sum(r["suite_fails"] for r in ok) / len(ok), 3) if ok else None,
            "mean_pass_share_under_stub": round(sum(shares) / len(shares), 3) if shares else None,
            "exact_image": sum(r["exact_image"] for r in ok),
            "suite_fail_rate_exact_image": (round(sum(r["suite_fails"] for r in ok if r["exact_image"])
                                                  / max(1, sum(r["exact_image"] for r in ok)), 3)),
            "with_failed_install_lines": sum(r["failed_lines"] > 0 for r in ok)}
    (RCC / "m3_stub_probe.json").write_text(json.dumps(summ, indent=1))
    print("stub:", json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["static", "stub"])
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    pop = [kq for kq in population() if not a.keys or kq[0] in a.keys]
    print(f"population: {len(pop)} verified", flush=True)
    if a.only in (None, "static"):
        static(pop)
    if a.only in (None, "stub"):
        stub(pop, a.workers)


if __name__ == "__main__":
    main()
