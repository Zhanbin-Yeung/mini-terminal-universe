"""A small bash-subset parser for agent keystrokes.

It understands what replay needs and nothing more: quoting, escapes,
command substitution boundaries, comments, pipelines, and-or lists,
redirections, heredocs and here-strings. Anything it cannot resolve
statically (variables, command substitution, globs, brace expansion) is
flagged on the word so callers can refuse to guess.

Each top-level statement keeps the source text of its first line, which is
what bash echoes after the prompt; the terminal module uses it to align
output with commands.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HOME = "/root"

RESERVED = {
    "for", "while", "until", "if", "then", "elif", "else", "fi", "do", "done",
    "case", "esac", "select", "function", "{", "}", "!", "in", "[[", "]]",
}
COMPOUND_START = {"for", "while", "until", "if", "case", "select", "function", "{"}

_ANSI_C = {
    "n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v",
    "\\": "\\", "'": "'", '"': '"', "?": "?", "e": "\x1b", "E": "\x1b",
}


@dataclass
class Word:
    text: str          # value after quote removal (best effort when expand is set)
    raw: str           # source text
    expand: bool = False  # contains an unquoted or double-quoted $ / backtick
    glob: bool = False    # contains unquoted glob or brace-expansion syntax

    @property
    def literal(self) -> bool:
        return not self.expand and not self.glob


@dataclass
class Heredoc:
    delim: str
    quoted: bool
    strip_tabs: bool
    body: str | None = None  # None while pending or if never terminated

    @property
    def exact(self) -> bool:
        """True when the body reaches the command byte-for-byte."""
        if self.body is None:
            return False
        if self.quoted:
            return True
        return not any(c in self.body for c in "$`\\")


@dataclass
class Redirect:
    op: str                 # >, >>, <, <<, <<<, >&, <&, &>, &>>, <>
    fd: int | None
    target: Word | None = None
    heredoc: Heredoc | None = None

    @property
    def writes_file(self) -> bool:
        if self.op in (">", ">>", ">|", "&>", "&>>", "<>"):
            return self.target is not None
        if self.op == ">&" and self.target is not None:
            t = self.target.text
            return not (t.isdigit() or t == "-")
        return False

    @property
    def append(self) -> bool:
        return self.op in (">>", "&>>")

    @property
    def is_stdout(self) -> bool:
        if self.op in ("&>", "&>>"):
            return True
        if self.op in (">", ">>", ">|", ">&"):
            return self.fd in (None, 1)
        return False


@dataclass
class SimpleCommand:
    words: list[Word] = field(default_factory=list)
    redirects: list[Redirect] = field(default_factory=list)
    assigns: list[str] = field(default_factory=list)

    @property
    def argv(self) -> list[str]:
        return [w.text for w in self.words]

    @property
    def name(self) -> str:
        if not self.words:
            return ""
        n = self.words[0].text
        return n.rsplit("/", 1)[-1] if "/" in n and not n.startswith("./") else n

    def stdin_heredoc(self) -> Heredoc | None:
        for r in self.redirects:
            if r.op in ("<<", "<<-") and r.heredoc is not None:
                return r.heredoc
        return None

    def stdin_herestring(self) -> Word | None:
        for r in self.redirects:
            if r.op == "<<<":
                return r.target
        return None

    def stdout_redirect(self) -> Redirect | None:
        out = None
        for r in self.redirects:
            if r.is_stdout:
                out = r
        return out


@dataclass
class Pipeline:
    commands: list[SimpleCommand] = field(default_factory=list)


@dataclass
class Statement:
    """One top-level command line, as bash would echo it after the prompt."""
    items: list[tuple[str, Pipeline]] = field(default_factory=list)  # (connector before, pipeline)
    first_line: str = ""
    source: str = ""
    compound: bool = False   # contains loops, conditionals, subshells or groups
    background: bool = False
    complete: bool = True    # False if a heredoc/quote was left open

    def pipelines(self) -> list[Pipeline]:
        return [p for _, p in self.items]

    def simple_commands(self) -> list[SimpleCommand]:
        return [c for p in self.pipelines() for c in p.commands]


class _Lexer:
    """Character-level lexer producing words and operators, handling heredocs."""

    def __init__(self, src: str):
        self.s = src
        self.i = 0
        self.n = len(src)
        self.pending: list[Heredoc] = []
        self.unterminated = False

    # -- helpers -----------------------------------------------------------
    def _skip_subst(self, j: int, close: str) -> int:
        """Skip a $( ... ), ${ ... } or backtick region starting after its opener."""
        depth = 1
        opener = {")": "(", "}": "{"}.get(close)
        while j < self.n:
            c = self.s[j]
            if c == "\\":
                j += 2
                continue
            if close == "`":
                if c == "`":
                    return j + 1
                j += 1
                continue
            if c == "'":
                k = self.s.find("'", j + 1)
                j = self.n if k < 0 else k + 1
                continue
            if c == '"':
                j = self._skip_dquote(j + 1)[0]
                continue
            if c == opener:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        self.unterminated = True
        return j

    def _skip_dquote(self, j: int) -> tuple[int, str, bool]:
        """Parse a double-quoted string body starting at j (after the quote)."""
        out = []
        expand = False
        while j < self.n:
            c = self.s[j]
            if c == '"':
                return j + 1, "".join(out), expand
            if c == "\\" and j + 1 < self.n:
                nxt = self.s[j + 1]
                if nxt in '$`"\\':
                    out.append(nxt)
                    j += 2
                    continue
                if nxt == "\n":
                    j += 2
                    continue
                out.append(c)
                j += 1
                continue
            if c == "$" and j + 1 < self.n and self.s[j + 1] in "({":
                k = self._skip_subst(j + 2, ")" if self.s[j + 1] == "(" else "}")
                out.append(self.s[j:k])
                expand = True
                j = k
                continue
            if c == "$" and j + 1 < self.n and (self.s[j + 1].isalnum() or self.s[j + 1] in "_@*#?$!-"):
                expand = True
            if c == "`":
                k = self._skip_subst(j + 1, "`")
                out.append(self.s[j:k])
                expand = True
                j = k
                continue
            out.append(c)
            j += 1
        self.unterminated = True
        return j, "".join(out), expand

    # -- main --------------------------------------------------------------
    def read_word(self) -> Word:
        start = self.i
        out: list[str] = []
        expand = glob = False
        s, n = self.s, self.n
        while self.i < n:
            c = s[self.i]
            if c in " \t\n;&|<>()":
                break
            if c == "\\":
                if self.i + 1 < n:
                    if s[self.i + 1] != "\n":
                        out.append(s[self.i + 1])
                    self.i += 2
                else:
                    self.i += 1
                continue
            if c == "'":
                k = s.find("'", self.i + 1)
                if k < 0:
                    self.unterminated = True
                    out.append(s[self.i + 1:])
                    self.i = n
                    break
                out.append(s[self.i + 1:k])
                self.i = k + 1
                continue
            if c == '"':
                j, txt, e = self._skip_dquote(self.i + 1)
                out.append(txt)
                expand |= e
                self.i = j
                continue
            if c == "$":
                nxt = s[self.i + 1] if self.i + 1 < n else ""
                if nxt == "'":
                    j = self.i + 2
                    buf = []
                    while j < n and s[j] != "'":
                        if s[j] == "\\" and j + 1 < n:
                            e = s[j + 1]
                            if e in _ANSI_C:
                                buf.append(_ANSI_C[e])
                                j += 2
                                continue
                            buf.append("\\")
                            j += 1
                            continue
                        buf.append(s[j])
                        j += 1
                    out.append("".join(buf))
                    self.i = j + 1
                    continue
                if nxt in "({":
                    k = self._skip_subst(self.i + 2, ")" if nxt == "(" else "}")
                    out.append(s[self.i:k])
                    expand = True
                    self.i = k
                    continue
                if nxt and (nxt.isalnum() or nxt in "_@*#?$!-"):
                    expand = True
                out.append(c)
                self.i += 1
                continue
            if c == "`":
                k = self._skip_subst(self.i + 1, "`")
                out.append(s[self.i:k])
                expand = True
                self.i = k
                continue
            if c in "*?[":
                glob = True
            elif c == "{" and ("," in s[self.i:self.i + 200].split("}", 1)[0] or ".." in s[self.i:self.i + 200].split("}", 1)[0]):
                glob = True
            elif c == "~" and self.i == start:
                # tilde expansion for ~ and ~/...
                nxt = s[self.i + 1] if self.i + 1 < n else ""
                if nxt in ("", "/") or nxt in " \t\n;&|<>()":
                    out.append(HOME)
                    self.i += 1
                    continue
            out.append(c)
            self.i += 1
        return Word("".join(out), s[start:self.i], expand, glob)

    def read_heredoc_bodies(self) -> None:
        """Called right after a newline was consumed; reads pending heredoc bodies."""
        for hd in self.pending:
            lines = []
            terminated = False
            while self.i < self.n:
                k = self.s.find("\n", self.i)
                line = self.s[self.i:] if k < 0 else self.s[self.i:k]
                self.i = self.n if k < 0 else k + 1
                cmp_line = line.lstrip("\t") if hd.strip_tabs else line
                if cmp_line == hd.delim:
                    terminated = True
                    break
                lines.append(cmp_line)
            if terminated:
                hd.body = "".join(l + "\n" for l in lines)
            else:
                hd.body = None
                self.unterminated = True
        self.pending = []

    def tokens(self):
        """Yield (kind, value, pos) with kind in WORD, OP, NL, EOF."""
        s, n = self.s, self.n
        while True:
            while self.i < n and s[self.i] in " \t":
                self.i += 1
            if self.i >= n:
                if self.pending:
                    for hd in self.pending:
                        hd.body = None
                    self.unterminated = True
                    self.pending = []
                yield ("EOF", None, self.i)
                return
            c = s[self.i]
            pos = self.i
            if c == "\\" and self.i + 1 < n and s[self.i + 1] == "\n":
                self.i += 2
                continue
            if c == "#":
                k = s.find("\n", self.i)
                self.i = n if k < 0 else k
                continue
            if c == "\n":
                self.i += 1
                if self.pending:
                    self.read_heredoc_bodies()
                yield ("NL", "\n", pos)
                continue
            three, two = s[self.i:self.i + 3], s[self.i:self.i + 2]
            if three in ("<<-", "&>>", "<<<"):
                self.i += 3
                yield ("OP", three, pos)
                continue
            if two in ("&&", "||", ";;", ">>", "<<", ">&", "<&", "&>", ">|", "|&", "<>"):
                self.i += 2
                yield ("OP", two, pos)
                continue
            if c in ";&|<>()":
                self.i += 1
                yield ("OP", c, pos)
                continue
            # fd prefix such as 2> or 1>>
            if c.isdigit():
                j = self.i
                while j < n and s[j].isdigit():
                    j += 1
                if j < n and s[j] in "<>":
                    fd = int(s[self.i:j])
                    self.i = j
                    yield ("FD", fd, pos)
                    continue
            yield ("WORD", self.read_word(), pos)


def parse(src: str) -> list[Statement]:
    """Parse keystrokes into top-level statements."""
    lx = _Lexer(src)
    stmts: list[Statement] = []
    cur = Statement()
    pipe = Pipeline()
    cmd = SimpleCommand()
    connector = ""
    stmt_start = None
    depth = 0  # parentheses depth
    pending_fd: int | None = None
    expect_redir: Redirect | None = None
    cmd_pos = True  # next word is in command position
    loop_depth = 0  # for/while/if/case nesting, newlines inside do not end a statement

    def end_cmd():
        nonlocal cmd, cmd_pos
        if cmd.words or cmd.redirects or cmd.assigns:
            pipe.commands.append(cmd)
        cmd = SimpleCommand()
        cmd_pos = True

    def end_pipe(conn_next: str):
        nonlocal pipe, connector
        end_cmd()
        if pipe.commands:
            cur.items.append((connector, pipe))
        pipe = Pipeline()
        connector = conn_next

    def end_stmt(end_pos: int):
        nonlocal cur, stmt_start, connector
        end_pipe("")
        if cur.items or cur.compound:
            src_text = src[stmt_start:end_pos] if stmt_start is not None else ""
            cur.source = src_text
            cur.first_line = src_text.split("\n", 1)[0].rstrip()
            stmts.append(cur)
        cur = Statement()
        stmt_start = None
        connector = ""

    for kind, val, pos in lx.tokens():
        if kind != "EOF" and kind != "NL" and stmt_start is None:
            stmt_start = pos
        if expect_redir is not None:
            r = expect_redir
            expect_redir = None
            if kind == "WORD":
                if r.op in ("<<", "<<-"):
                    quoted = any(q in val.raw for q in "'\"\\")
                    hd = Heredoc(val.text, quoted, r.op == "<<-")
                    r.heredoc = hd
                    lx.pending.append(hd)
                    r.target = val
                else:
                    r.target = val
                cmd.redirects.append(r)
                continue
            cmd.redirects.append(r)  # dangling redirect, keep for warnings
        if kind == "EOF":
            end_stmt(pos)
            break
        if kind == "NL":
            if depth > 0 or loop_depth > 0 or connector in ("&&", "||", "|") and not pipe.commands and not cmd.words:
                # newline inside a group or right after an operator continues the statement
                end_cmd() if (cmd.words or cmd.redirects) else None
                if depth > 0 or loop_depth > 0:
                    end_pipe(";")
                continue
            end_stmt(pos)
            continue
        if kind == "FD":
            pending_fd = val
            continue
        if kind == "OP":
            if val in ("<", ">", ">>", "<<", "<<-", "<<<", ">&", "<&", "&>", "&>>", ">|", "<>"):
                expect_redir = Redirect(val, pending_fd)
                pending_fd = None
                continue
            pending_fd = None
            if val == "|" or val == "|&":
                end_cmd()
                continue
            if val in ("&&", "||"):
                end_pipe(val)
                continue
            if val in (";", ";;"):
                # bash echoes the whole input line once, so `a; b` stays one statement
                end_pipe(";")
                continue
            if val == "&":
                cur.background = True
                end_pipe(";")
                continue
            if val == "(":
                depth += 1
                cur.compound = True
                end_cmd()
                continue
            if val == ")":
                depth = max(0, depth - 1)
                end_pipe(";")
                continue
            continue
        # WORD
        w: Word = val
        if cmd_pos and not cmd.words and "=" in w.raw and not w.raw.startswith("=") and w.raw.split("=", 1)[0].isidentifier():
            cmd.assigns.append(w.raw)
            continue
        if cmd_pos and not cmd.words and w.raw in RESERVED:
            cur.compound = True
            if w.raw in ("for", "while", "until", "if", "case", "select"):
                loop_depth += 1
            elif w.raw in ("done", "fi", "esac"):
                loop_depth = max(0, loop_depth - 1)
            if w.raw == "for" or w.raw == "select" or w.raw == "case":
                # swallow the loop header up to 'do' / 'in' so it is not mistaken for a command
                cmd.words.append(Word("__" + w.raw + "__", w.raw))
            continue
        cmd.words.append(w)
        cmd_pos = False
    for st in stmts:
        st.complete = not lx.unterminated
    if lx.unterminated and stmts:
        stmts[-1].complete = False
    return stmts


def interpret_echo(args: list[str]) -> str | None:
    """Return what `echo args...` prints, or None if it cannot be determined."""
    newline = True
    escapes = False
    i = 0
    while i < len(args) and args[i].startswith("-") and len(args[i]) > 1 and set(args[i][1:]) <= set("neE"):
        if "n" in args[i]:
            newline = False
        if "e" in args[i]:
            escapes = True
        if "E" in args[i]:
            escapes = False
        i += 1
    text = " ".join(args[i:])
    if escapes:
        text = _c_escapes(text)
        if text is None:
            return None
    return text + ("\n" if newline else "")


def _c_escapes(text: str) -> str | None:
    out = []
    j = 0
    while j < len(text):
        c = text[j]
        if c == "\\" and j + 1 < len(text):
            e = text[j + 1]
            if e in _ANSI_C and e not in ("'", '"', "?"):
                out.append(_ANSI_C[e])
                j += 2
                continue
            if e == "c":
                return "".join(out)
            if e in "0x":
                return None  # octal/hex escapes: not worth emulating
        out.append(c)
        j += 1
    return "".join(out)


def interpret_printf(args: list[str]) -> str | None:
    """Return printf output for simple formats (%s, %d with literal args, escapes)."""
    if not args:
        return None
    if args[0] == "--":
        args = args[1:]
    if not args or args[0].startswith("-"):
        return None
    fmt, rest = args[0], args[1:]
    if "%" not in fmt:
        if rest:
            return None
        return _c_escapes(fmt)
    out = []
    idx = 0
    for _ in range(64):
        j = 0
        lit: list[str] = []
        while j < len(fmt):
            c = fmt[j]
            if c == "%" and j + 1 < len(fmt):
                spec = fmt[j + 1]
                if spec == "%":
                    lit.append("%")
                    j += 2
                    continue
                if spec not in "sd":
                    return None
                p = _c_escapes("".join(lit))
                if p is None:
                    return None
                out.append(p)
                lit = []
                arg = rest[idx] if idx < len(rest) else ""
                idx += 1
                if spec == "d":
                    if arg and not arg.lstrip("-").isdigit():
                        return None
                    arg = arg or "0"
                out.append(arg)
                j += 2
                continue
            lit.append(c)
            j += 1
        p = _c_escapes("".join(lit))
        if p is None:
            return None
        out.append(p)
        if idx >= len(rest):
            break
    return "".join(out)
