"""Docker sandbox for agentic pipeline stages (completion, judge, Single-WS, verifier).

Every container is labelled `mtu=1` and named `mtu-<stage>-<id>`. Network is either Docker's
default bridge (no new network gets created, so Docker's address pool stays free for other workloads) or `none`.
"""
from __future__ import annotations

import io
import subprocess
import tarfile
import uuid
from dataclasses import dataclass


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool


def _run(args: list[str], timeout: float | None = None, input: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, timeout=timeout, input=input)


class Sandbox:
    def __init__(self, image: str, stage: str, network: bool, cpus: float = 2.0, memory: str = "4g",
                 workdir: str = "/app"):
        self.name = f"mtu-{stage}-{uuid.uuid4().hex[:10]}"
        self.workdir = workdir
        args = ["docker", "run", "-d", "--name", self.name, "--label", "mtu=1", "--label", f"mtu.stage={stage}",
                f"--cpus={cpus}", f"--memory={memory}", "-w", workdir]
        if not network:
            args += ["--network", "none"]
        args += [image, "sleep", "infinity"]
        r = _run(args, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed: {r.stderr.decode()[:500]}")
        self.exec(f"mkdir -p {workdir}", timeout=30)

    def exec(self, command: str, timeout: float = 180, max_chars: int = 16000) -> ExecResult:
        # `timeout` runs inside the container so runaway processes get killed there too.
        args = ["docker", "exec", "-w", self.workdir, self.name, "timeout", "-k", "5", str(int(timeout)),
                "bash", "-lc", command]
        try:
            r = _run(args, timeout=timeout + 30)
            out = (r.stdout + r.stderr).decode(errors="replace")
            code, timed_out = r.returncode, r.returncode == 124
        except subprocess.TimeoutExpired:
            out, code, timed_out = "", 124, True
        if len(out) > max_chars:
            half = max_chars // 2
            out = out[:half] + f"\n\n[... {len(out) - max_chars} characters omitted ...]\n\n" + out[-half:]
        if timed_out:
            out += f"\n[command timed out after {int(timeout)}s]"
        return ExecResult(code, out, timed_out)

    def write_file(self, path: str, content: str) -> None:
        buf = io.BytesIO()
        data = content.encode()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo(name=path.lstrip("/"))
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
        r = _run(["docker", "cp", "-", f"{self.name}:/"], timeout=120, input=buf.getvalue())
        if r.returncode != 0:
            raise RuntimeError(f"write_file failed: {r.stderr.decode()[:300]}")

    def copy_in(self, host_dir: str, container_dir: str) -> None:
        self.exec(f"mkdir -p {container_dir}", timeout=30)
        r = _run(["docker", "cp", f"{host_dir}/.", f"{self.name}:{container_dir}"], timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"copy_in failed: {r.stderr.decode()[:300]}")

    def export_tar(self, container_path: str, host_tar: str) -> None:
        with open(host_tar, "wb") as f:
            r = subprocess.run(["docker", "cp", f"{self.name}:{container_path}", "-"], stdout=f,
                               stderr=subprocess.PIPE, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"export failed: {r.stderr.decode()[:300]}")

    def commit(self, tag: str) -> None:
        r = _run(["docker", "commit", "--change", "LABEL mtu=1", self.name, tag], timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"commit failed: {r.stderr.decode()[:300]}")

    def close(self) -> None:
        _run(["docker", "rm", "-f", self.name], timeout=120)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
