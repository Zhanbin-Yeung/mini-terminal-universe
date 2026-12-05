"""Stage inputs built from a source trajectory, its replay record and a completed workspace.

  extract_instruction   the verbatim task (the R1v instruction) from the Terminus-2 first user message;
  build_trace           chronological trace of agent actions and observations, think removed, long fields clipped
                        (<CONVERSATION_TRACE> fallback when the unclipped intent prompt is too long);
  build_file_evidence   pre-existing workspace files seen in the trajectory, and the files the agent created
                        (<FILE_EVIDENCE>);
  REQUIRED              the keys TU's intent-recovery JSON must have;
  inventory             the file listing of a completed workspace (<WORKSPACE_FILE_INVENTORY> of Single-WS).

Sealing: reads trajectories, replay records and reconstructed environments only.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pipeline.replay.trajectory import parse_action, turns

if TYPE_CHECKING:
    from pipeline.sandbox import Sandbox

_TASK_RE = re.compile(r"Task Description:\n(.*?)\n+Current terminal state:", re.S)
REQUIRED = ("core_objective", "success_criteria", "specified_output_format", "has_examples",
            "mandatory_constraints", "prohibitions")


def extract_instruction(first_user_message: str) -> str:
    """The cleaned task: the instruction without the Terminus-2 framework text around it."""
    m = _TASK_RE.search(first_user_message)
    if not m:
        raise ValueError("Task Description block not found in first user message")
    return m.group(1).strip()


def _clip(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n // 2] + f"\n[... {len(text) - n} chars omitted ...]\n" + text[-n // 2:]


def build_trace(conversations: list[dict], max_chars: int = 30000, obs_chars: int = 1200) -> str:
    """Chronological trace of agent actions and observations, without the think."""
    assistant_msgs = [m["content"] for m in conversations if m["role"] == "assistant"]
    blocks = []
    for t in turns(conversations):
        act = parse_action(assistant_msgs[t.turn]) if t.turn < len(assistant_msgs) else None
        lines = [f"[Turn {t.turn + 1}]"]
        if act:
            if act.get("analysis"):
                lines.append("Agent analysis: " + _clip(str(act["analysis"]), 600))
            if act.get("plan"):
                lines.append("Agent plan: " + _clip(str(act["plan"]), 600))
        if t.keystrokes:
            lines.append("Commands:\n" + "\n".join("$ " + k.rstrip("\n") for k in t.keystrokes))
        if not t.executed:
            lines.append("(not executed: parse error)")
        elif t.obs_text:
            lines.append("Observation:\n" + _clip(t.obs_text, obs_chars))
        blocks.append("\n".join(lines))
    text = "\n\n".join(blocks)
    if len(text) > max_chars and len(blocks) > 8:
        head, tail = blocks[:6], blocks[-3:]
        text = "\n\n".join(head + [f"[... {len(blocks) - 9} turns omitted ...]"] + tail)
        text = _clip(text, max_chars)
    return text


def build_file_evidence(record: dict, max_chars: int = 10000, head_lines: int = 12) -> str:
    out = ["Pre-existing workspace files observed in the trajectory (path, completeness):"]
    for e in record.get("e0", []):
        if e.get("scope") != "workspace" or e.get("origin") != "pre":
            continue
        out.append(f"- {e['path']} ({e['completeness']})")
        if e.get("content"):
            snippet = "\n".join(e["content"].splitlines()[:head_lines])
            out.append("  " + snippet.replace("\n", "\n  "))
    created = [f["path"] for f in record.get("final_workspace", {}).get("files", []) if f.get("origin") == "created"]
    if created:
        out.append("Files created by the agent during the trajectory:")
        out.extend(f"- {p}" for p in created[:60])
    return _clip("\n".join(out), max_chars)


def inventory(sb: Sandbox, max_files: int = 400) -> str:
    r = sb.exec("cd /app && find . -path ./.git -prune -o -type f -printf '%P\\t%s\\n' | sort | head -n "
                + str(max_files), timeout=60)
    return r.output.strip() or "(empty)"
