"""Split a Terminus-2 conversation into executed turns.

Each assistant message carries a JSON action; the next user message carries
the terminal observation (or a parse-error notice, in which case Harbor ran
nothing). The JSON extraction mirrors Harbor's terminus_json_plain_parser:
brace matching over the text after </think>, then its two auto-fixes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .terminal import observation_text

TMUX_SPECIAL = {
    "C-c", "C-d", "C-z", "C-l", "C-a", "C-e", "C-u", "C-k", "C-w", "C-r", "C-x", "C-o",
    "Escape", "Enter", "Tab", "Up", "Down", "Left", "Right", "BSpace", "q", "Q",
}
_MIXED_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.S)


@dataclass
class Turn:
    turn: int                      # 0-based assistant turn index
    keystrokes: list[str] = field(default_factory=list)
    executed: bool = True
    obs_text: str | None = None
    obs_kind: str = "none"         # incremental, screen, parse_error, other, none
    json_ok: bool = True


_DECODER = json.JSONDecoder()


def _extract_json(text: str) -> str:
    # Fast path: when the first object is valid JSON, raw_decode finds the same span as
    # Harbor's brace matcher.
    k = text.find("{")
    if k < 0:
        return ""
    try:
        _, end = _DECODER.raw_decode(text, k)
        return text[k:end]
    except json.JSONDecodeError:
        pass
    return _extract_json_slow(text)


def _extract_json_slow(text: str) -> str:
    start = end = -1
    depth = 0
    in_str = esc = False
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start != -1:
                    end = i + 1
                    break
    if start == -1 or end == -1:
        return ""
    return text[start:end]


def _try(text: str) -> dict | None:
    js = _extract_json(text)
    if not js:
        return None
    try:
        d = json.loads(js)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not all(k in d for k in ("analysis", "plan", "commands")):
        return None
    if not isinstance(d.get("commands"), list):
        return None
    return d


def parse_action(content: str) -> dict | None:
    """Parse an assistant message the way Harbor's Terminus-2 JSON parser would."""
    k = content.rfind("</think>")
    body = content[k + len("</think>"):] if k >= 0 else content
    d = _try(body)
    if d is None:
        extra = body.count("{") - body.count("}")
        if extra > 0:
            d = _try(body + "}" * extra)
    if d is None:
        for m in _MIXED_RE.findall(body):
            try:
                cand = json.loads(m)
            except json.JSONDecodeError:
                continue
            if isinstance(cand, dict) and all(k in cand for k in ("analysis", "plan", "commands")):
                d = cand
                break
    return d


def turns(conversations: list[dict]) -> list[Turn]:
    out: list[Turn] = []
    ti = 0
    for i, msg in enumerate(conversations):
        if msg.get("role") != "assistant":
            continue
        action = parse_action(msg.get("content") or "")
        t = Turn(turn=ti)
        ti += 1
        nxt = conversations[i + 1] if i + 1 < len(conversations) else None
        if nxt is not None and nxt.get("role") == "user":
            t.obs_text, t.obs_kind = observation_text(nxt.get("content") or "")
        if action is None:
            t.json_ok = False
            t.executed = False
        else:
            cmds = action.get("commands") or []
            ks = []
            for c in cmds:
                if not isinstance(c, dict) or not isinstance(c.get("keystrokes"), str):
                    ks = []
                    t.executed = False
                    break
                ks.append(c["keystrokes"])
            t.keystrokes = ks
        if t.obs_kind == "parse_error":
            t.executed = False
        out.append(t)
    return out
