"""Workspace helpers for the completion stage and for rebuilding a completed image.

Completion side (pipeline/cc/stages.py):
  layout_listing         the <DOCKER_LAYOUT_FILES> listing of the replayed workspace (path + completeness tag);
  source_agent_outputs   paths the source agent created, with their final known content (leak diagnostics);
  read_tar               the completed /app from app.tar, as text where it decodes;
  INSTALL_RE / FETCH_RE  the install and download commands the completion agent ran (setup.sh, web_fetches);
  image_size             size of a committed image.

Rebuild side (pipeline/cc/rebuild_image.py, analysis/suite_checks.py): rebuild() recreates a completed image from its
saved artifacts after the run removed it. From <recon_dir>/app.tar (the completed /app) and the completion agent's
install commands:
  1. start plain ubuntu:24.04 (as completion does) with network, and put the final /app in place;
  2. run `apt-get update`, then every install command (each whole, from transcript.jsonl; setup.sh lines only as a
     fallback) in its own login shell from /app, in order, continuing on failure: these are a provenance log, not a
     script (commands may `exit`, and `apt-get update` can be missing);
  3. clear pip/apt caches as completion does, then restore /app byte-for-byte from app.tar, so installs that wrote
     into /app (egg-info, build dirs) cannot change it;
  4. commit the container as the tag, with the same config as completion (`sleep infinity`, workdir /app,
     LABEL mtu=1) plus LABEL mtu.rebuilt=1.
rmi_rebuilt() deletes such an image by its exact tag, and only if it carries LABEL mtu.rebuilt=1.

Sealing: reads only the reconstructed environment's own artifacts.
"""
from __future__ import annotations

import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

from pipeline.sandbox import Sandbox

PACKAGE_HOSTS = ("pypi.org", "files.pythonhosted.org", "archive.ubuntu.com", "security.ubuntu.com", "ports.ubuntu.com",
                 "registry.npmjs.org", "deb.nodesource.com", "bootstrap.pypa.io", "astral.sh")
FETCH_RE = re.compile(r"\b(curl|wget|git\s+clone|git\s+fetch|svn\s+(co|checkout))\b[^\n]*?(https?://[^\s'\"|;)]+)")
INSTALL_RE = re.compile(r"\b(apt-get|apt|pip3?|python3?(\.\d+)? -m pip|uv pip|uv tool|npm|yarn|gem|cargo|conda|mamba)\b[^\n;&|]*\binstall\b")
BASE_IMAGE = "ubuntu:24.04"


# ------------------------------------------------------------------------------------------------------ completion
def layout_listing(inventory: list[dict], dirs: list[str]) -> str:
    lines = []
    for it in sorted(inventory, key=lambda x: x["path"]):
        c = it["completeness"]
        if c == "full":
            tag = "complete content present"
        elif c == "partial":
            tag = f"PARTIAL content present ({it.get('partial_kind') or 'incomplete'}); complete it"
        else:
            tag = "path known, content NOT present; file is missing"
        if it.get("whitespace_sensitive"):
            tag += "; tabs may have been converted to spaces, check tab-sensitive syntax"
        lines.append(f"{it['path']}  [{tag}]")
    known = {it["path"].rsplit("/", 1)[0] for it in inventory}
    extra_dirs = sorted(d for d in dirs if d not in known and d != "/app")
    if extra_dirs:
        lines.append("Directories observed: " + ", ".join(extra_dirs[:80]))
    return "\n".join(lines) if lines else "(no files observed)"


def source_agent_outputs(record: dict) -> dict[str, str | None]:
    """Paths the source agent created, mapped to their final known content (None if unknown)."""
    out: dict[str, str | None] = {}
    for f in record.get("final_workspace", {}).get("files", []):
        if f.get("origin") == "created":
            out[f["path"]] = None
    for ch in record.get("changes", []):
        p = ch.get("path")
        if p and ch.get("op") in ("create", "write", "append") and p in out:
            if ch.get("content_known") and ch.get("content") is not None:
                out[p] = ch["content"] if ch.get("op") != "append" else (out[p] or "") + ch["content"]
    return out


def read_tar(path: str, max_bytes: int = 2_000_000) -> dict[str, str | None]:
    files = {}
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = "/" + m.name.lstrip("./")
            name = name if name.startswith("/app") else "/app/" + name.split("/", 2)[-1]
            if m.size > max_bytes:
                files[name] = None
                continue
            data = tf.extractfile(m).read()
            try:
                files[name] = data.decode()
            except UnicodeDecodeError:
                files[name] = None
    return files


def image_size(tag: str) -> int:
    r = subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}", tag], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


# ------------------------------------------------------------------------------------------------------ rebuild
def recon_tag(key: str) -> str:
    """Default tag of a rebuilt image."""
    return "mtu-recon:" + re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:120]


def setup_lines(setup_sh: str) -> list[str]:
    return [l for l in setup_sh.splitlines() if l.strip() and not l.lstrip().startswith("#")]


def install_commands(recon_dir: Path) -> tuple[list[str], str]:
    """The completion agent's install commands, each WHOLE, in order (the INSTALL_RE filter completion uses).

    setup.sh joins them with newlines, so a multi-line command (heredoc, `set -e` block, `tmp=$(mktemp -d)` ...) cannot be
    split back apart; running it line by line loses shell state (empty variables) and can damage the image. The
    transcript holds each command as one unit, so it is used when present: its LAST completion session, which
    produced app.tar. setup.sh is the fallback.
    """
    t = recon_dir / "transcript.jsonl"
    if t.exists():
        lines = [json.loads(l) for l in t.open()]
        starts = [i for i, r in enumerate(lines) if "system" in r]
        cmds = [r["args"]["command"] for r in lines[starts[-1] if starts else 0:]
                if r.get("tool") == "bash" and isinstance(r.get("args"), dict)
                and INSTALL_RE.search(r["args"].get("command", "") or "")]
        return cmds, "transcript"
    return setup_lines((recon_dir / "setup.sh").read_text()), "setup.sh"


def image_exists(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def rebuild(recon_dir: str | Path, tag: str | None = None, base_image: str = BASE_IMAGE,
            line_timeout: float = 900) -> dict:
    d = Path(recon_dir)
    key = d.name
    tag = tag or recon_tag(key)
    lines, cmd_source = install_commands(d)
    t0 = time.time()
    steps = []
    with Sandbox(base_image, "rebuild", network=True, cpus=2, memory="4g") as sb:
        r = subprocess.run(["docker", "cp", str(d / "app.tar"), f"{sb.name}:/tmp/mtu_app.tar"], capture_output=True,
                           timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"copy app.tar failed: {r.stderr.decode()[:300]}")
        x = sb.exec("rm -rf /app && tar -xpf /tmp/mtu_app.tar -C / && test -d /app", timeout=600)
        if x.exit_code != 0:
            raise RuntimeError(f"extract app.tar failed: {x.output[-500:]}")
        pre = "export DEBIAN_FRONTEND=noninteractive; cd /app; "
        u = sb.exec(pre + "apt-get update -qq", timeout=line_timeout)
        steps.append({"cmd": "apt-get update -qq", "exit": u.exit_code})
        for line in lines:
            res = sb.exec(pre + line, timeout=line_timeout)
            steps.append({"cmd": line[:300], "exit": res.exit_code, "timed_out": res.timed_out,
                          "tail": res.output[-400:] if res.exit_code else ""})
        sb.exec("rm -rf /root/.cache/pip /var/lib/apt/lists/* 2>/dev/null; true", timeout=120)
        x = sb.exec("rm -rf /app && tar -xpf /tmp/mtu_app.tar -C / && rm -f /tmp/mtu_app.tar", timeout=600)
        if x.exit_code != 0:
            raise RuntimeError(f"restore /app failed: {x.output[-500:]}")
        r = subprocess.run(["docker", "commit", "--change", "LABEL mtu=1", "--change", "LABEL mtu.rebuilt=1",
                            "--change", "LABEL mtu.stage=comp", sb.name, tag], capture_output=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"commit failed: {r.stderr.decode()[:300]}")
    return {"key": key, "image": tag, "setup_lines": len(lines), "commands_from": cmd_source,
            "failed_lines": sum(s["exit"] != 0 for s in steps),
            "steps": steps, "seconds": round(time.time() - t0, 1)}


def is_rebuilt(image: str) -> bool:
    r = subprocess.run(["docker", "image", "inspect", "-f", '{{index .Config.Labels "mtu.rebuilt"}}', image],
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "1"


def rmi_rebuilt(image: str) -> None:
    """Delete only an image rebuild() made (exact tag, LABEL mtu.rebuilt=1)."""
    if is_rebuilt(image):
        subprocess.run(["docker", "rmi", "-f", image], capture_output=True)
