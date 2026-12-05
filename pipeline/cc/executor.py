"""Claude Code as the executor of every model-driven stage of the pipeline (pipeline/cc/stages.py), set up as TU
describes it (TU l.414/l.484):

  - Claude Code 2.1.126 (the version TU names), native binary from npm @anthropic-ai/claude-code@2.1.126, kept in
    runs/pipeline/rerun_cc/_cc/mtu-cc. Bind-mounted read-only at /opt/mtu-cc, or copied in and removed before commit
    for completion. Never on the agent's PATH.
  - Every model variable is deepseek-flash (DeepSeek's documented Claude Code settings, [1m] suffix kept so Claude
    Code does not cap the window at 200k). Effort CLAUDE_CODE_EFFORT_LEVEL=max (decision 2026-11-26: DeepSeek maps TU's xhigh
    to high and max to max; its Claude Code guide uses max).
  - Limits: --max-turns 500, a 4 h wall clock, CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536, a 256k window with
    auto-compaction at 176,000 tokens (CLAUDE_CODE_AUTO_COMPACT_WINDOW=256000 and CLAUDE_AUTOCOMPACT_PCT_OVERRIDE
    =74.5763; Claude Code compacts at min(pct * (window - 20000), window - 33000) = 176,000).
  - Tools: only WebFetch, WebSearch, AskUserQuestion, EnterPlanMode and ExitPlanMode are disabled, in every stage.
  - No system prompt of ours: the TU prompt box is the whole user message (stdin), placeholders filled.
  - Network on in every container (Docker's default bridge: no new networks). The API key never enters a container:
    ANTHROPIC_BASE_URL is the host proxy (pipeline/cc/proxy.py) at 172.17.0.1, with a dummy token.
  - Sampling: Claude Code's defaults (it sends no temperature/top_p; the proxy log records what is sent).
Plumbing: a stage whose final JSON does not parse gets ONE format re-emit in the same session (`--resume`), counted.
HTTP 402 (balance empty) raises Paused: the stage is not recorded and is retried after a top-up.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from pipeline.sandbox import Sandbox

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/pipeline/rerun_cc"
CC_DIR = BASE / "_cc"
BUNDLE = CC_DIR / "mtu-cc"
PROXY_LOG = BASE / "proxy_usage.jsonl"
CC_VERSION = "2.1.126"
PORT = 18765
RUN = "/tmp/mtu-cc-run"
MAX_TURNS = 500
WALL_S = 4 * 3600
DISALLOWED = ["WebFetch", "WebSearch", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode"]  # TU l.484
REEMIT_PROMPT = ("Your final answer could not be parsed as JSON ({err}). Re-emit your final answer now: exactly the "
                 "required JSON from the OUTPUT CONTRACT, with no other text, no code fences and no tool calls. "
                 "Do not change your work; only fix the format.")


class Paused(Exception):
    """The API returned 402 (balance empty). Not an outcome: retry the stage after a top-up."""


class BudgetStop(Exception):
    """The proxy's spend cap was reached (HTTP 429 from the proxy)."""


def token() -> str:
    return (CC_DIR / "token").read_text().strip()


def cc_env(tag: str) -> dict:
    return {
        "ANTHROPIC_BASE_URL": f"http://172.17.0.1:{PORT}", "ANTHROPIC_AUTH_TOKEN": token(),
        "ANTHROPIC_MODEL": "deepseek-flash[1m]", "ANTHROPIC_DEFAULT_OPUS_MODEL": "deepseek-flash[1m]",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "deepseek-flash[1m]", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "deepseek-flash",
        "CLAUDE_CODE_SUBAGENT_MODEL": "deepseek-flash", "CLAUDE_CODE_EFFORT_LEVEL": "max",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "65536",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "256000", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "74.5763",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1", "DISABLE_AUTOUPDATER": "1",
        "IS_SANDBOX": "1", "CLAUDE_CONFIG_DIR": f"{RUN}/cfg", "ANTHROPIC_CUSTOM_HEADERS": f"x-mtu-tag: {tag}",
    }


def _robust_rm(name: str) -> None:
    for _ in range(2):
        try:
            if subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=600).returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
    with (BASE / "rm_failures.log").open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {name}\n")


class CCSandbox(Sandbox):
    """pipeline.sandbox.Sandbox with network on (default bridge), label mtu.rcc=1 and Claude Code available.
    mount=True bind-mounts the binary read-only; mount=False (completion, whose container is committed) leaves no
    mount point in the image and the binary is copied in with install_cc() and removed with remove_cc()."""

    def __init__(self, image: str, stage: str, cpus: float = 2.0, memory: str = "4g", workdir: str = "/app",
                 mount: bool = True):
        self.name = f"mtu-rcc-{stage}-{uuid.uuid4().hex[:10]}"
        self.workdir, self.mounted = workdir, mount
        extra = ["-v", f"{BUNDLE}:/opt/mtu-cc:ro"] if mount else []
        args = ["docker", "run", "-d", "--name", self.name, "--label", "mtu=1", "--label", f"mtu.stage={stage}",
                "--label", "mtu.rcc=1", f"--cpus={cpus}", f"--memory={memory}", "-w", workdir] + extra
        r = subprocess.run(args + [image, "sleep", "infinity"], capture_output=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed: {r.stderr.decode()[:500]}")
        self.exec(f"mkdir -p {workdir}", timeout=30)

    def close(self) -> None:
        _robust_rm(self.name)

    def install_cc(self) -> None:
        self.exec(f"mkdir -p /opt/mtu-cc {RUN}", timeout=30)
        r = subprocess.run(["docker", "cp", str(BUNDLE / "claude"), f"{self.name}:/opt/mtu-cc/claude"],
                           capture_output=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"cc install failed: {r.stderr.decode()[:300]}")

    def remove_cc(self) -> str:
        """Delete everything Claude Code brought or wrote; return suspicious `docker diff` lines ('' = clean)."""
        self.exec(f"rm -rf /opt/mtu-cc {RUN} /root/.claude /root/.claude.json /tmp/claude-* /root/.cache/claude* "
                  "2>/dev/null; true", timeout=120)
        r = subprocess.run(["docker", "diff", self.name], capture_output=True, text=True, timeout=600)
        return "\n".join(l for l in r.stdout.splitlines()
                         if re.search(r"mtu-cc|/\.claude|/claude[-_.]|anthropic", l, re.I))


def cc_absent(image: str) -> bool:
    """One check per committed image: nothing Claude Code brought or wrote is left."""
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--label", "mtu=1", "--entrypoint", "sh", image,
                        "-c", "test ! -e /opt/mtu-cc && test ! -e /tmp/mtu-cc-run && test ! -e /root/.claude && "
                              "test ! -e /root/.claude.json && ! ls /tmp/claude-* >/dev/null 2>&1 && echo CLEAN"],
                       capture_output=True, text=True, timeout=300)
    return r.stdout.strip() == "CLEAN"


def parse_stream(text: str) -> dict:
    """Final result, turns, tool calls (in order) and API errors from Claude Code's stream-json output."""
    out = {"result": None, "commands": [], "n_tool": 0, "session_id": None, "compactions": 0}
    for line in text.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            out["session_id"] = ev.get("session_id")
        if ev.get("type") == "system" and ev.get("subtype") == "compact_boundary":
            out["compactions"] += 1
        if ev.get("type") == "assistant" and not ev.get("parent_tool_use_id"):
            for b in (ev.get("message") or {}).get("content") or []:
                if b.get("type") == "tool_use":
                    out["n_tool"] += 1
                    inp = b.get("input") or {}
                    if b.get("name") == "Bash":
                        out["commands"].append({"tool": "bash", "args": {"command": inp.get("command", "")}})
                    elif b.get("name") in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                        out["commands"].append({"tool": "write_file", "args": {"path": inp.get("file_path")}})
                    else:
                        out["commands"].append({"tool": b.get("name"), "args": None})
        if ev.get("type") == "result":
            out["result"] = ev
    return out


FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def parse_json_answer(text: str):
    """The final answer's JSON object: the span from the first "{" to the last "}" (a bare or fenced answer), else
    the last fenced block that decodes. The fallback (added 2026-11-27) covers prose with braces before a fenced
    answer, e.g. "B in {2.5.0,3.0.0} ... ```json {...} ```"; on the run's 1,096 judges that parsed it changes nothing."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        return json.loads(t[t.find("{"): t.rfind("}") + 1]), None
    except json.JSONDecodeError as e:
        err = str(e)[:120]
    for m in reversed(list(FENCED_JSON.finditer(text or ""))):
        try:
            return json.loads(m.group(1)), None
        except json.JSONDecodeError:
            pass
    return None, err


def _proxy_statuses(tag: str, since: float) -> list[int]:
    out = []
    if PROXY_LOG.exists():
        for line in PROXY_LOG.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("tag") == tag and r.get("ts", 0) >= since:
                out.append(r.get("status"))
    return out


@dataclass
class CCResult:
    final_text: str
    stop_reason: str
    turns: int
    tool_calls: int
    commands: list = field(default_factory=list)
    seconds: float = 0.0
    session_id: str | None = None
    compactions: int = 0
    reemit: str | None = None  # None (not needed) | "parsed" | "unparsed" | "tool_call"


def _invoke(sb: CCSandbox, tag: str, prompt: str, out_name: str, max_turns: int, wall: float,
            resume: str | None = None, cwd: str = "/app") -> tuple[int, str]:
    if not sb.mounted and sb.exec("test -x /opt/mtu-cc/claude", timeout=30).exit_code != 0:
        raise RuntimeError("claude binary missing in container")
    sb.exec(f"mkdir -p {RUN}/cfg", timeout=30)
    sb.write_file(f"{RUN}/{out_name}.prompt", prompt)
    env = " ".join(f"{k}='{v}'" for k, v in cc_env(tag).items())
    flags = (f"-p --output-format stream-json --verbose --dangerously-skip-permissions --max-turns {max_turns} "
             f"--disallowedTools {','.join(DISALLOWED)} ")
    if resume:
        flags += f"--resume {resume} "
    cmd = (f"cd {cwd} && env {env} timeout -k 10 {int(wall)} /opt/mtu-cc/claude {flags} < {RUN}/{out_name}.prompt "
           f"> {RUN}/{out_name} 2> {RUN}/{out_name}.err; echo \"rc=$?\"")
    r = sb.exec(cmd, timeout=wall + 120)
    m = re.search(r"rc=(\d+)", r.output)
    rc = int(m.group(1)) if m else r.exit_code
    txt = sb.exec(f"cat {RUN}/{out_name}", timeout=300, max_chars=10 ** 10).output
    err = sb.exec(f"tail -c 4000 {RUN}/{out_name}.err", timeout=60).output
    return rc, txt + ("\n" + json.dumps({"mtu_stderr_tail": err, "mtu_rc": rc}) if err.strip() or rc else "")


def _check_api(tag: str, t0: float, final: str) -> None:
    st = _proxy_statuses(tag, t0)
    if 402 in st or re.search(r"API Error: 402", final or ""):
        raise Paused(f"{tag}: HTTP 402 (balance)")
    if re.search(r"mtu budget stop", final or "") or (st and st[-1] == 429 and "budget" in (final or "")):
        raise BudgetStop(tag)


def run_cc(prompt: str, sb: CCSandbox, tag: str, transcript_path: Path, *, json_reemit: bool = False,
           cwd: str = "/app", max_turns: int = MAX_TURNS, wall_s: float = WALL_S) -> CCResult:
    """Run Claude Code once on `prompt` (the whole user message) in `sb`. With json_reemit, a final answer that does
    not parse as a JSON object gets one re-emit turn in the same session."""
    t0 = time.time()
    transcript_path = Path(transcript_path)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    rc, txt = _invoke(sb, tag, prompt, "out.jsonl", max_turns, wall_s, cwd=cwd)
    with transcript_path.open("w") as f:
        f.write(json.dumps({"user": prompt, "harness": f"claude-code {CC_VERSION}", "disallowed": DISALLOWED,
                            "max_turns": max_turns, "wall_s": wall_s, "env": {k: v for k, v in cc_env(tag).items()
                                                                               if k != "ANTHROPIC_AUTH_TOKEN"}},
                           ensure_ascii=False) + "\n")
        f.write(txt if txt.endswith("\n") else txt + "\n")
    p = parse_stream(txt)
    res = p["result"] or {}
    final = res.get("result") or ""
    _check_api(tag, t0, final)
    if rc == 124:
        stop = "wall_clock"
    elif res.get("subtype") == "success" and not res.get("is_error"):
        stop = "final"
    elif res.get("subtype") == "error_max_turns":
        stop = "max_turns"
    else:
        stop = res.get("subtype") or f"rc{rc}"
    out = CCResult(final, stop, res.get("num_turns") or 0, p["n_tool"], p["commands"], 0.0, p["session_id"],
                   p["compactions"])
    if json_reemit and stop == "final" and p["session_id"] and parse_json_answer(final)[0] is None:
        err = parse_json_answer(final)[1]
        t1 = time.time()
        _, txt2 = _invoke(sb, tag + "|reemit", REEMIT_PROMPT.format(err=err or "empty answer"), "reemit.jsonl",
                          1, 1800, resume=p["session_id"], cwd=cwd)
        with transcript_path.open("a") as f:
            f.write(json.dumps({"reemit": True, "user": REEMIT_PROMPT.format(err=err or "empty answer")}) + "\n")
            f.write(txt2 if txt2.endswith("\n") else txt2 + "\n")
        p2 = parse_stream(txt2)
        f2 = (p2["result"] or {}).get("result") or ""
        _check_api(tag + "|reemit", t1, f2)
        if p2["n_tool"]:
            out.reemit = "tool_call"
            out.final_text = ""
        else:
            out.final_text = f2
            out.reemit = "parsed" if parse_json_answer(f2)[0] is not None else "unparsed"
    out.seconds = round(time.time() - t0, 1)
    return out
