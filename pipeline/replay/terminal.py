"""Terminus-2 observation parsing: tmux screen text -> per-command output segments.

The observation is a tmux capture: lines are hard-wrapped at the pane width,
trailing spaces are trimmed, tabs are rendered as spaces, and Terminus-2 cuts
anything over 10 kB out of the middle with an "interior bytes omitted" marker.
Commands are echoed after a shell prompt such as ``root@host:/app# ``; the
output of a command runs from its echo to the next prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

PANE_WIDTH = 160
TRUNC_RE = re.compile(r"\[\.\.\. output limited to \d+ bytes; \d+ interior bytes omitted \.\.\.\]")
INITIAL_SCREEN_RE = re.compile(r"Current Terminal Screen:\n(.*)\Z", re.S)
PROMPT_TAIL_RE = re.compile(r"([\w.-]+)@([\w.-]+):([~/][^\n#$]*)[#$]\s*\Z")
COMPLETE_CONFIRM = "\n\nAre you sure you want to mark the task as complete?"


@dataclass
class Prompt:
    user: str
    host: str

    def regex(self) -> re.Pattern:
        return _prompt_regex(self.user, self.host)


@lru_cache(maxsize=256)
def _prompt_regex(user: str, host: str) -> re.Pattern:
    return re.compile(re.escape(f"{user}@{host}:") + r"([~/][^\n#$]*?)[#$] ?")


def initial_prompt(first_user_message: str) -> tuple[Prompt | None, str | None]:
    """Find the shell prompt and starting directory from the Terminus-2 system prompt."""
    m = INITIAL_SCREEN_RE.search(first_user_message)
    screen = m.group(1) if m else first_user_message[-400:]
    for line in reversed(screen.strip().split("\n")):
        pm = PROMPT_TAIL_RE.search(line.strip())
        if pm:
            return Prompt(pm.group(1), pm.group(2)), pm.group(3).strip()
    return None, None


def observation_text(user_message: str) -> tuple[str | None, str]:
    """Return (terminal text, kind) from a Terminus-2 user turn.

    kind is one of: incremental, screen, parse_error, other.
    """
    if user_message.startswith("Previous response had parsing errors:"):
        return None, "parse_error"
    for marker, kind in (("New Terminal Output:\n", "incremental"), ("Current Terminal Screen:\n", "screen")):
        k = user_message.find(marker)
        if k >= 0:
            text = user_message[k + len(marker):]
            c = text.find(COMPLETE_CONFIRM)
            if c >= 0:
                text = text[:c]
            return text, kind
    return None, "other"


@dataclass
class Line:
    text: str
    wrapped: bool = False      # joined from several physical rows
    prompt_cwd: str | None = None  # set if this line starts with a prompt
    rest: str = ""             # text after the prompt
    no_newline_before: bool = False  # prompt was glued to previous output (no trailing newline)
    alt_text: str | None = None  # the other reading of an ambiguous wrap (break <-> join)
    newline_ambiguous: bool = False  # prompt line right after a full-width row


def logical_lines(text: str, prompt: Prompt | None, width: int = PANE_WIDTH) -> list[Line]:
    """Undo tmux hard-wrapping and split out prompts glued to output.

    A row of exactly `width` columns continues on the next row. tmux trims
    trailing spaces, so a row of width-1 usually means the wrapped row ended
    in a space; it is joined with a space and the line keeps an alternative
    reading (`alt_text`) with a line break instead.
    """
    rows = text.split("\n")
    out: list[Line] = []
    preg = prompt.regex() if prompt else None
    marker = f"{prompt.user}@{prompt.host}:" if prompt else ""
    i = 0
    pending_ambig = False
    while i < len(rows):
        buf = rows[i]
        alt = rows[i]
        wrapped = soft = False
        ambig_next = False
        while i + 1 < len(rows):
            row, nxt = rows[i], rows[i + 1]
            is_prompt = bool(preg and preg.match(nxt))
            if len(row) == width and not is_prompt and len(nxt) >= 6 and nxt[:6] == buf[:6]:
                # the next row starts the way this line did: maybe a new record that was exactly
                # `width` columns. Best reading keeps the break; the joined reading is the alternative.
                alt += nxt
                buf += "\n" + nxt
                wrapped = soft = True
                i += 1
                continue
            if len(row) == width and not is_prompt:
                buf += nxt
                alt += nxt
                wrapped = True
            elif len(row) == width - 1 and nxt and not is_prompt:
                buf += " " + nxt
                alt += "\n" + nxt
                wrapped = soft = True
            else:
                if len(row) == width and is_prompt:
                    ambig_next = True
                break
            i += 1
        i += 1
        if preg is None:
            out.append(Line(buf, wrapped, alt_text=alt if soft else None))
            continue
        # A prompt in the middle of a row means the previous output had no trailing newline.
        cuts = [m.start() for m in preg.finditer(buf) if m.start() > 0] if marker in buf else []
        bounds = [0] + cuts + [len(buf)]
        for k in range(len(bounds) - 1):
            piece = _mk(buf[bounds[k]:bounds[k + 1]], wrapped, preg)
            piece.no_newline_before = k > 0
            if soft and not cuts:
                piece.alt_text = alt
            elif soft:
                piece.alt_text = piece.text  # cannot map soft joins across glued prompts
                piece.newline_ambiguous = True
            if k == 0 and pending_ambig:
                piece.newline_ambiguous = True
            out.append(piece)
        pending_ambig = ambig_next
    return out


def _mk(text: str, wrapped: bool, preg: re.Pattern) -> Line:
    m = preg.match(text)
    if m:
        return Line(text, wrapped, m.group(1).strip(), text[m.end():])
    return Line(text, wrapped)


@dataclass
class Segment:
    """Output of one statement."""
    lines: list[Line] = field(default_factory=list)
    closed: bool = False         # a following prompt was seen, so output is complete
    no_trailing_newline: bool = False
    end_ambiguous: bool = False  # full-width last row: trailing newline unknown
    truncated: bool = False      # interior bytes omitted inside the segment
    cwd: str | None = None       # cwd shown by the echo prompt

    @property
    def texts(self) -> list[str]:
        return [l.text for l in self.lines]

    @property
    def wrapped(self) -> bool:
        return any(l.wrapped for l in self.lines)

    @property
    def ambiguous(self) -> bool:
        return self.end_ambiguous or any(l.alt_text is not None or l.newline_ambiguous for l in self.lines)

    def as_text(self, soft_as_newline: bool = False, toggle_end: bool = False) -> str:
        if not self.lines:
            return ""
        body = "\n".join((l.alt_text if soft_as_newline and l.alt_text is not None else l.text)
                         for l in self.lines)
        no_nl = self.no_trailing_newline
        if toggle_end:
            no_nl = not no_nl
        return body if no_nl else body + "\n"

    def variants(self) -> list[str]:
        """Best reading first, then the other readings of ambiguous wraps."""
        best = self.as_text()
        if not self.ambiguous:
            return [best]
        soft = any(l.alt_text is not None for l in self.lines)
        end = self.end_ambiguous
        out = [best]
        combos = []
        if soft:
            combos.append((True, False))
        if end:
            combos.append((False, True))
        if soft and end:
            combos.append((True, True))
        for s, e in combos:
            v = self.as_text(s, e)
            if v not in out:
                out.append(v)
        if any(l.newline_ambiguous for l in self.lines) and len(out) == 1:
            out.append("\x00" + best)  # unresolvable reading: only metadata can confirm `best`
        return out


def _norm(s: str) -> str:
    return " ".join(s.split())


def align(lines: list[Line], first_lines: list[str]) -> list[Segment | None]:
    """Map each statement (by its echoed first line) to its output segment.

    Matching is greedy and in order; a statement whose echo cannot be found
    gets None (its output is not attributable).
    """
    prompt_idx = [i for i, l in enumerate(lines) if l.prompt_cwd is not None]
    result: list[Segment | None] = []
    p = 0
    for fl in first_lines:
        target = _norm(fl)
        found = None
        for q in range(p, len(prompt_idx)):
            if _norm(lines[prompt_idx[q]].rest) == target and target:
                found = q
                break
        if found is None:
            result.append(None)
            continue
        start = prompt_idx[found]
        end = prompt_idx[found + 1] if found + 1 < len(prompt_idx) else len(lines)
        seg = Segment(cwd=lines[start].prompt_cwd)
        seg.lines = lines[start + 1:end]
        seg.closed = found + 1 < len(prompt_idx)
        if seg.closed and lines[end].no_newline_before:
            seg.no_trailing_newline = True
        if seg.closed and lines[end].newline_ambiguous and seg.lines:
            # a full-width row then the prompt: either a 160-column last line or no trailing newline;
            # the latter is far more common in this corpus, so it is the best reading
            seg.end_ambiguous = True
            seg.no_trailing_newline = True
        if any(TRUNC_RE.search(l.text) for l in seg.lines):
            seg.truncated = True
        result.append(seg)
        p = found + 1
    return result
