"""Rebuild a seed's completed image from its saved app.tar, after the run removed it.

    python3 -m pipeline.cc.rebuild_image KEY [KEY ...]          (exact rebuilds as mtu-rcc:<key>)

Two paths, chosen per seed by whether the completion agent ran install commands:
  - exact (no installs): the same code path as stages.completion minus the agent run.
    CCSandbox("ubuntu:24.04", "comp", cpus=2, memory="4g", mount=False) gives the same base, working dir, command and
    labels (mtu=1, mtu.rcc=1, mtu.stage=comp). The completed /app is restored from app.tar (docker cp of a tar stream
    keeps owners and modes), the same cache cleanup runs, and Sandbox.commit tags the image. Checked: the rebuilt /app
    equals app.tar (path, type, size, mode, owner), and cc_absent.
  - replay (installs; the verifier-accuracy study): pipeline.cc.workspace.rebuild. It starts ubuntu:24.04, puts /app in
    place, replays the install commands whole, restores /app byte-for-byte, and commits with LABEL mtu=1 +
    mtu.rebuilt=1. The install commands come from the Claude Code stream transcript (parse_stream + INSTALL_RE, the
    filter stages.completion used for setup.sh). They are passed to workspace.rebuild in a staging dir as one
    {"tool": "bash", "args": {"command": ...}} line each, the transcript format workspace.install_commands reads. The
    result is a replay, not the committed image.
rebuild() returns a record with "path" ("exact" or "replay"); remove() deletes an image by its exact tag, and only if
it carries LABEL mtu=1.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from pipeline.cc.executor import CCSandbox, cc_absent, parse_stream
from pipeline.cc.rerun import SEEDS_DIR, img_tag, image_ok
from pipeline.cc.workspace import INSTALL_RE


def _listing(tar_bytes: bytes) -> dict[str, tuple]:
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        return {m.name.rstrip("/"): (m.type, m.size if m.isfile() else 0, m.mode, m.uid, m.gid) for m in tf}


def install_commands(key: str) -> list[str]:
    """The completion agent's install commands, each whole, in order (what setup.sh lists, joined by newlines)."""
    ev = parse_stream((SEEDS_DIR / key / "transcript.jsonl").read_text())
    return [c["args"]["command"] for c in ev["commands"]
            if c["tool"] == "bash" and c["args"] and INSTALL_RE.search(c["args"].get("command") or "")]


def _exact(key: str, tag: str) -> dict:
    d = SEEDS_DIR / key
    app_tar = (d / "app.tar").read_bytes()
    with CCSandbox("ubuntu:24.04", "comp", cpus=2, memory="4g", mount=False) as sb:
        sb.exec("rmdir /app", timeout=30)  # CCSandbox creates an empty /app; the tar brings the original one
        r = subprocess.run(["docker", "cp", "-", f"{sb.name}:/"], input=app_tar, capture_output=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"restore failed: {r.stderr.decode()[:300]}")
        sb.exec("rm -rf /root/.cache/pip /var/lib/apt/lists/* 2>/dev/null; true", timeout=120)  # as in completion
        back = subprocess.run(["docker", "cp", f"{sb.name}:/app", "-"], capture_output=True, timeout=900).stdout
        sb.commit(tag)
    want, got = _listing(app_tar), _listing(back)
    diff = sorted(p for p in set(want) | set(got) if want.get(p) != got.get(p))
    return {"path": "exact", "n_paths": len(want), "app_diff": diff[:20], "cc_absent": cc_absent(tag)}


def _replay(key: str, tag: str, cmds: list[str]) -> dict:
    from pipeline.cc.workspace import rebuild as workspace_rebuild
    with tempfile.TemporaryDirectory(prefix="mtu-rcc-rebuild-") as t:
        d = Path(t) / key
        d.mkdir()
        try:  # a real file: docker cp copies a symlink as a link
            os.link(SEEDS_DIR / key / "app.tar", d / "app.tar")
        except OSError:
            shutil.copy(SEEDS_DIR / key / "app.tar", d / "app.tar")
        with open(d / "transcript.jsonl", "w") as f:
            for c in cmds:
                f.write(json.dumps({"tool": "bash", "args": {"command": c}}) + "\n")
        rb = workspace_rebuild(d, tag=tag)
    return {"path": "replay", "n_install": rb["setup_lines"], "failed_lines": rb["failed_lines"],
            "rebuild_seconds": rb["seconds"], "cc_absent": cc_absent(tag)}


def rebuild(key: str, tag: str | None = None, allow_replay: bool = False) -> dict:
    tag = tag or img_tag(key)
    if image_ok(tag):
        return {"key": key, "tag": tag, "status": "exists"}
    cmds = install_commands(key)
    if cmds and not allow_replay:
        raise RuntimeError(f"{key}: the completion agent ran installs; a rebuild from app.tar would not be exact")
    rec = {"key": key, "tag": tag, "status": "rebuilt", **(_replay(key, tag, cmds) if cmds else _exact(key, tag))}
    return rec


def remove(tag: str) -> None:
    """Exact tag only, and only an image labelled mtu=1."""
    r = subprocess.run(["docker", "image", "inspect", "--format", '{{index .Config.Labels "mtu"}}', tag],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip() == "1":
        subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        rec = rebuild(k)
        if rec["status"] == "rebuilt":
            (SEEDS_DIR / k / "rebuild.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)
