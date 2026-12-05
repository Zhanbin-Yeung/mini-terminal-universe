"""Shared definitions for the stage-3 eval driver (vm/eval/drive.py) and scorer (vm/eval/score.py).

Trial outcome classes (identical for every row; analysis plan amendment 2026-11-25):
- ok       finished, scored as is. Includes the agent failures that score 0 and are never re-run:
           AgentTimeoutError, ContextLengthExceededError (40,960 overflow), OutputLengthExceededError, and
           TerminalLost (a RuntimeError where the agent's own commands killed its tmux shell; see SEND_FAIL).
- suspect  verifier infrastructure failure, decided WITHOUT looking at the reward: a verifier exception, or no agent
           exception and (no verifier/ctrf.json, or a network-error signature in verifier/test-stdout.txt). Re-run
           once, whole; the second result is kept, and if it is suspect again it scores 0.
- infra    the trial never got a fair run for a reason outside the model: environment build/start failure, agent
           setup timeout, vLLM unreachable or erroring, cancelled (driver stopped), or any exception type not listed
           above. Re-run up to MAX_INFRA times; after that the item is "unresolved". The scorer then excludes that
           (task, run) from EVERY row (decision 2026-11-25), so no row is scored on a run another row lost.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "vm/eval/rows.json"
NATIVE_TEMPLATE = ROOT / "gpu/templates/qwen3.5-4b.orig.jinja"

AGENT_FAIL = {"AgentTimeoutError", "ContextLengthExceededError", "OutputLengthExceededError", "TerminalLost"}
VERIFIER_EXC = {"VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError", "VerifierOutputParseError",
                "AddTestsDirError", "DownloadVerifierDirError"}
# TerminalLost: the agent's own commands destroyed its tmux shell, after which Harbor fails to send the next keys.
# Counted as an agent failure (score 0, no re-run) ONLY with positive evidence that the agent did it:
#   (a) the tmux socket directory is gone ("error connecting to /tmp/tmux-0/default (No such file or directory)");
#       only a process inside the container can delete it (pilot: `cd /tmp && rm -rf *`), or
#   (b) the recorded pane ends with the shell's "logout" (the agent ran `exit` in the interactive shell; dry run:
#       a broken heredoc ran the script's `exit` in the shell).
# A tmux send failure without (a) or (b) could be a killed process (OOM, docker) and stays infra. A failure at session
# start ("Failed to start tmux session") is infra.
SEND_FAIL = re.compile(r"failed to send (non-)?blocking keys")
SOCKET_GONE = re.compile(r"error connecting to /tmp/tmux-\d+/default \(No such file or directory\)")
MAX_SUSPECT_RERUNS = 1
MAX_INFRA = 3
# held-out: the network-error signatures of the original tasks' tests (only the part before "Running pytest...");
# TB2.1: whole output.
NET_HELDOUT = re.compile(
    r"Temporary failure|Name or service not known|Could not resolve|NewConnectionError|Failed to establish a new connection|"
    r"Connection (refused|reset|timed out)|ConnectTimeout|ReadTimeout|Read timed out|ProxyError|HTTP error 5\d\d|"
    r"50[0234] Server Error|Network is unreachable")
NET_TB21 = re.compile(r"Failed to fetch|Connection failed|Temporary failure|Could not resolve|No matching distribution|"
                      r"error sending request")

SCHEDULE_FIELDS = ["order", "item", "suite", "batch", "block", "row", "model", "task", "task_path", "run"]


def load_rows() -> dict:
    return json.loads(ROWS.read_text())


def read_schedule(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def superseded_dir(trials_dir: Path) -> Path:
    """Archive of attempts superseded by a server-state decision (sibling of trials/). Their (row, task, run) is re-run;
    they never count toward an item's state, but their names are never reused."""
    return trials_dir.parent / "superseded"


def attempt_dirs(trials_dir: Path, item: str, include_superseded: bool = False) -> list[Path]:
    """Attempt dirs of an item, in attempt order: <item>.a0, <item>.a1, ...
    include_superseded=True also returns archived attempts (scorer's "with superseded" view)."""
    out = []
    dirs = [trials_dir] + ([superseded_dir(trials_dir)] if include_superseded else [])
    for base in dirs:
        for p in base.glob(item + ".a*"):
            m = re.fullmatch(re.escape(item) + r"\.a(\d+)", p.name)
            if m and p.is_dir():
                out.append((int(m.group(1)), p))
    return [p for _, p in sorted(out)]


def max_attempt_index(trials_dir: Path, item: str) -> int:
    """Highest attempt index used by an item in trials/ OR superseded/ (-1 if none)."""
    idx = [int(p.name.rsplit(".a", 1)[1]) for p in attempt_dirs(trials_dir, item, include_superseded=True)]
    return max(idx, default=-1)


def read_result(d: Path) -> dict | None:
    """result.json of a FINISHED attempt, else None (missing, unreadable, or not finished)."""
    try:
        r = json.loads((d / "result.json").read_text())
    except (OSError, ValueError):
        return None
    return r if r.get("finished_at") else None


def classify(d: Path, suite: str) -> tuple[str, dict]:
    """Outcome class of one finished attempt dir and its facts. Call only when read_result(d) is not None."""
    r = read_result(d)
    exc = (r.get("exception_info") or {}).get("exception_type")
    msg = (r.get("exception_info") or {}).get("exception_message") or ""
    if exc == "RuntimeError" and SEND_FAIL.search(msg):
        pane = d / "agent/terminus_2.pane"
        tail = pane.read_text(errors="replace")[-400:] if pane.exists() else ""
        if SOCKET_GONE.search(msg) or re.search(r"(^|\n)\S*logout\s*$", tail.rstrip() + "\n"):
            exc = "TerminalLost"     # relabelled; see SEND_FAIL above
    reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    reward = float(reward or 0.0)
    out = d / "verifier/test-stdout.txt"
    text = out.read_text(errors="replace") if out.exists() else ""
    if suite == "heldout":
        net = bool(NET_HELDOUT.search(text.split("Running pytest...")[0]))
    else:
        net = bool(NET_TB21.search(text))
    facts = dict(exc=exc or "", reward=reward, overflow=exc == "ContextLengthExceededError",
                 ctrf=(d / "verifier/ctrf.json").exists(), net_signature=net, started_at=r.get("started_at"),
                 finished_at=r.get("finished_at"))
    a = r.get("agent_result") or {}
    mi = (r.get("agent_info") or {}).get("model_info") or {}
    facts.update(n_input_tokens=a.get("n_input_tokens"), n_output_tokens=a.get("n_output_tokens"),
                 turns=(a.get("metadata") or {}).get("n_episodes"),
                 model_name="/".join(filter(None, (mi.get("provider"), mi.get("name")))))
    if exc in VERIFIER_EXC:
        return "suspect", facts
    if exc is None:
        # outcome-blind: decided from verifier artifacts only, never from the reward (decision 2026-11-25)
        if not facts["ctrf"] or net:
            return "suspect", facts
        return "ok", facts
    if exc in AGENT_FAIL:
        return "ok", facts
    return "infra", facts


def item_state(trials_dir: Path, item: str, suite: str, include_superseded: bool = False) -> dict:
    """Decide an item's state from its attempt dirs.
    Returns {state: done|run|unresolved, final: Path|None, cls, facts, next_attempt, n_suspect, n_infra, incomplete}.
    Unfinished attempt dirs (driver or harbor killed) count as infra and are never reused. Superseded (archived)
    attempts are ignored unless include_superseded (the scorer's alternative view); their names are never reused."""
    atts = attempt_dirs(trials_dir, item, include_superseded)
    n_sus = n_inf = incomplete = 0
    for d in atts:
        if read_result(d) is None:
            n_inf += 1; incomplete += 1
            continue
        cls, facts = classify(d, suite)
        if cls == "ok":
            return dict(state="done", final=d, cls=cls, facts=facts, n_suspect=n_sus, n_infra=n_inf, incomplete=incomplete)
        if cls == "suspect":
            if n_sus >= MAX_SUSPECT_RERUNS:   # suspect again after its one re-run: scores 0
                return dict(state="done", final=d, cls="suspect_twice", facts=facts, n_suspect=n_sus + 1, n_infra=n_inf,
                            incomplete=incomplete)
            n_sus += 1
        else:
            n_inf += 1
    nxt = max_attempt_index(trials_dir, item) + 1
    if n_inf > MAX_INFRA:
        return dict(state="unresolved", final=atts[-1] if atts else None, cls="unresolved", facts=None, n_suspect=n_sus,
                    n_infra=n_inf, incomplete=incomplete)
    return dict(state="run", final=None, cls=None, facts=None, next_attempt=nxt, n_suspect=n_sus, n_infra=n_inf,
                incomplete=incomplete)


def trial_config(rows: dict, row: str, task_path: str, trial_name: str, trials_dir: Path, base_url: str,
                 suite: str, batch: str = "") -> dict:
    """Harbor TrialConfig for one attempt. Mirrors vm/harbor_run.sh student/base-native plus explicit sampling and the
    eval agent settings of rows.json `agent_settings` (summarization, token counting, per-suite agent timeout). A
    stage-4 round in rows.json `rounds` may override the agent timeout and set Terminus-2 max_turns (p1h: 4 h, 500)."""
    spec = rows["rows"][row]
    ag = rows["agent_settings"]
    samp = json.loads(json.dumps(rows["sampling"][spec["sampling"]]))
    if spec["agent"] == "native":
        agent = "pipeline.harbor_agents.mtu_terminus2:MtuTeacherTerminus2"
        samp["extra_body"]["chat_template"] = NATIVE_TEMPLATE.read_text()
    elif spec["agent"] == "student":
        agent = "pipeline.harbor_agents.mtu_terminus2:MtuStudentTerminus2"
    else:
        raise ValueError(f"unknown agent kind {spec['agent']!r} for row {row}")
    model = spec["model"]
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,63}", model):
        raise ValueError(f"bad model name {model!r}")
    rnd = rows.get("rounds", {}).get(batch) if batch else None
    rnd = rnd if isinstance(rnd, dict) else {}
    timeout = rnd.get("agent_timeout_sec") or ag["agent_timeout_sec"].get(suite)
    cfg = {
        "task": {"path": task_path, "source": "mtu-eval"},
        "trial_name": trial_name,
        "trials_dir": str(trials_dir),
        "agent": {
            "name": agent,
            "model_name": f"hosted_vllm/{model}",
            "base_url": base_url,
            "model_api_key_name": "VLLM_API_KEY",
            "kwargs": {
                "model_info": {"max_input_tokens": ag["max_input_tokens"], "max_output_tokens": ag["max_input_tokens"],
                               "input_cost_per_token": 0, "output_cost_per_token": 0},
                "store_all_messages": True,
                "enable_summarize": ag["enable_summarize"],
                "proactive_summarization_threshold": ag["proactive_summarization_threshold"],
                "qwen_token_count": ag["qwen_token_count"],
                "llm_call_kwargs": samp,
            },
        },
    }
    if timeout:
        cfg["agent"]["override_timeout_sec"] = float(timeout)
    if rnd.get("max_turns"):
        cfg["agent"]["kwargs"]["max_turns"] = int(rnd["max_turns"])
    return cfg


def harbor_env() -> dict:
    """Minimal environment, as vm/harbor_run.sh (env -i): no provider keys or base URLs from .env leak in."""
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ["HOME"], "USER": os.environ.get("USER", ""),
            "LANG": os.environ.get("LANG", "C.UTF-8"), "PYTHONPATH": str(ROOT),
            "DOCKER_HOST": os.environ.get("DOCKER_HOST", ""), "TERM": "dumb", "VLLM_API_KEY": "dummy"}
