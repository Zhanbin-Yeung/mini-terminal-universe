"""Turn command output into file observations.

`split_output` decides which part of a statement's terminal output belongs
to which pipeline (refusing when that is ambiguous); `observe_pipeline`
interprets one pipeline's output: file contents for cat/head/tail/sed -n/nl,
paths for ls/find/tree, and size/line/hash metadata for ls -l/wc/md5sum/stat.
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .paths import norm
from .shell import Pipeline, SimpleCommand, Statement, Word, interpret_echo, interpret_printf
from .terminal import TRUNC_RE, Segment

if TYPE_CHECKING:
    from .replay import Replayer

SILENT = {"cd", "mkdir", "touch", "rm", "cp", "mv", "chmod", "chown", "export", "true", ":", "unset",
          "alias", "ln", "rmdir", "sleep", "pushd", "popd", "set", "source", "."}
LISTING_FILTERS = {"head", "sort", "grep", "egrep", "cat", "less", "more", "tail"}
LS_LONG_RE = re.compile(
    r"^([bcdlps-])[rwxsStT-]{9}[.+@]?\s+\d+\s+\S+\s+\S+\s+(\d+|\d+,\s*\d+|[\d.]+[KMGTPE]?)\s+\S+\s+\S+\s+\S+\s(.+)$")
CAT_ERR_RE = re.compile(r"^(?:cat|head|tail|nl|sed|wc|md5sum|sha\d+sum|file|stat|grep|less|more): "
                        r"(?:cannot open )?['‘`]?(.+?)['’]?(?: for reading)?: No such file or directory$")
LS_ERR_RE = re.compile(r"^ls: cannot access ['‘]?(.+?)['’]?: No such file or directory$")
FIND_ERR_RE = re.compile(r"^find: ['‘](.+?)['’]: No such file or directory$")
DIR_ERR_RE = re.compile(r"^(?:cat|head|tail|nl|sed|wc|md5sum|sha\d+sum|grep): (.+?): Is a directory$")
SED_PRINT_RE = re.compile(r"^(\d+)(?:,(\d+|\$))?p$")
WC_RE = re.compile(r"^\s*(\d+)(?:\s+(\d+))?(?:\s+(\d+))?(?:\s+(\d+))?\s+(.+)$")
HASH_RE = re.compile(r"^\\?([0-9a-f]{32}|[0-9a-f]{40}|[0-9a-f]{64}|[0-9a-f]{128})\s[ *](.+)$")
HASH_ALG = {"md5sum": "md5", "sha1sum": "sha1", "sha256sum": "sha256", "sha512sum": "sha512"}
TREE_RE = re.compile(r"^((?:[│|]   |    )*)(?:├── |└── |\|-- |`-- )(.+)$")


@dataclass
class OutSlice:
    text: str
    closed: bool          # the output is known to end here
    truncated: bool
    wrapped: bool
    alts: tuple = ()      # other readings of ambiguous line wraps

    @property
    def lines(self) -> list[str]:
        if not self.text:
            return []
        t = self.text[:-1] if self.text.endswith("\n") else self.text
        return t.split("\n")

    @property
    def n_lines(self) -> int:
        if not self.text:
            return 0
        return self.text.count("\n") + (0 if self.text.endswith("\n") else 1)


# --------------------------------------------------------------------- splitting
def _literal_output(pipe: Pipeline) -> str | None:
    if len(pipe.commands) != 1:
        return None
    c = pipe.commands[0]
    if c.stdout_redirect() is not None or not c.words:
        return None
    args = c.words[1:]
    if any(a.expand for a in args):
        return None
    if c.name == "echo":
        return interpret_echo([a.text for a in args])
    if c.name == "printf":
        return interpret_printf([a.text for a in args])
    return None


def _is_silent(pipe: Pipeline) -> bool:
    for c in pipe.commands:
        r = c.stdout_redirect()
        if r is not None and r.writes_file:
            continue
        if not c.words:
            continue
        if c.name in SILENT:
            if c.name in ("cp", "mv", "rm") and any(w.text.startswith("-") and "v" in w.text for w in c.words[1:]):
                return False
            continue
        if c.name == "mkdir" and not any("v" in w.text for w in c.words[1:] if w.text.startswith("-")):
            continue
        return False
    return True


def split_output(r: "Replayer", st: Statement, seg: Segment | None) -> list[OutSlice | None] | None:
    if seg is None:
        return None
    variants = seg.variants()
    best = _split_text(st, variants[0], seg)
    if best is None or len(variants) == 1:
        return best
    others = [_split_text(st, v, seg) for v in variants[1:]]
    out: list[OutSlice | None] = []
    for k, s in enumerate(best):
        if s is None:
            out.append(None)
            continue
        alts = []
        for o in others:
            if o is not None and o[k] is not None and o[k].text != s.text:
                alts.append(o[k].text)
        if not alts:
            alts = ["\x00ambiguous"]  # same text under every reading we could split: still unverified
        out.append(OutSlice(s.text, s.closed, s.truncated, s.wrapped, tuple(alts)))
    return out


def _split_text(st: Statement, text: str, seg: Segment) -> list[OutSlice | None] | None:
    items = st.items
    kinds = []
    for conn, pipe in items:
        lit = _literal_output(pipe)
        if lit is not None:
            kinds.append(("lit", lit))
        elif _is_silent(pipe):
            kinds.append(("silent", None))
        else:
            kinds.append(("out", None))
    conns = [c for c, _ in items]
    if "||" in conns:
        # cmd || echo fallback: the fallback text tells us the first command failed
        if len(items) == 2 and kinds[0][0] == "out" and kinds[1][0] == "lit":
            if text == kinds[1][1]:
                return [None, None]
            return [OutSlice(text, seg.closed, seg.truncated, seg.wrapped), None]
        return None
    # silent commands that failed print errors; then attribution is unsafe
    first_line = text.split("\n", 1)[0]
    for (kind, _), (_, pipe) in zip(kinds, items):
        if kind == "silent":
            for c in pipe.commands:
                if c.words and (first_line.startswith(c.name + ":") or first_line.startswith("bash: " + c.name)):
                    return None
    outs = [i for i, k in enumerate(kinds) if k[0] == "out"]
    if not outs:
        return [None] * len(items)
    result: list[OutSlice | None] = [None] * len(items)
    pos = 0
    pending: int | None = None
    for i, (kind, lit) in enumerate(kinds):
        if kind == "silent":
            continue
        if kind == "lit":
            if pending is None:
                if not text.startswith(lit, pos):
                    return result if any(result) else None
                pos += len(lit)
            else:
                k = text.find(lit, pos)
                if k < 0:
                    return result if any(result) else None
                result[pending] = OutSlice(text[pos:k], True, bool(TRUNC_RE.search(text[pos:k])), seg.wrapped)
                pending = None
                pos = k + len(lit)
            continue
        if pending is not None:
            # two unknown outputs back to back: no boundary
            return result if any(result) else None
        pending = i
    if pending is not None:
        rest = text[pos:]
        result[pending] = OutSlice(rest, seg.closed, bool(TRUNC_RE.search(rest)), seg.wrapped)
    return result


# ---------------------------------------------------------------- observations
def _opts(words: list[Word]) -> tuple[list[str], list[Word]]:
    flags, ops = [], []
    end = False
    for w in words:
        if not end and w.text == "--":
            end = True
            continue
        if not end and w.text.startswith("-") and len(w.text) > 1:
            flags.append(w.text)
        else:
            ops.append(w)
    return flags, ops


def _binary(text: str) -> bool:
    return "�" in text or any((ord(c) < 32 and c not in "\n") or ord(c) == 127 for c in text)


def observe_pipeline(r: "Replayer", pipe: Pipeline, out: OutSlice, seg: Segment | None) -> None:
    cmds = pipe.commands
    if not cmds or not cmds[0].words:
        return
    first = cmds[0]
    if first.stdout_redirect() is not None and first.stdout_redirect().writes_file:
        _errors_only(r, out)
        return
    name = first.name
    filters = cmds[1:]
    # cat FILE | head/tail ...  ->  treat as head/tail on FILE
    if name == "cat" and len(cmds) == 2 and cmds[1].name in ("head", "tail") and _plain_cat(first):
        files = [w for w in first.words[1:]]
        if len(files) == 1 and not _has_file_operand(cmds[1]):
            _head_tail(r, cmds[1], out, files[0])
            return
    listing = name in ("ls", "find", "tree")
    if filters:
        if listing and all(c.name in LISTING_FILTERS for c in filters):
            complete = all(c.name in ("sort", "cat") for c in filters)
            _listing(r, first, out, complete)
            return
        _errors_only(r, out)
        return
    if any(rd.op == ">&" and rd.fd == 1 for rd in first.redirects):
        return  # stdout sent to stderr; nothing meaningful
    if name == "cat":
        _cat(r, first, out)
    elif name in ("head", "tail"):
        _head_tail(r, first, out, None)
    elif name == "sed":
        _sed(r, first, out)
    elif name == "nl":
        _nl(r, first, out)
    elif listing:
        _listing(r, first, out, True)
    elif name == "wc":
        _wc(r, first, out)
    elif name in HASH_ALG:
        _hash(r, first, out, HASH_ALG[name])
    elif name == "file":
        _file(r, first, out)
    elif name == "stat":
        _stat(r, first, out)
    elif name in ("grep", "egrep", "fgrep"):
        _grep(r, first, out)
    elif name in ("tar", "unzip"):
        _archive_listing(r, first, out)
    else:
        _errors_only(r, out)


def _plain_cat(c: SimpleCommand) -> bool:
    flags, ops = _opts(c.words[1:])
    return not flags and len(ops) == 1 and ops[0].literal


def _has_file_operand(c: SimpleCommand) -> bool:
    flags, ops = _opts(c.words[1:])
    # numeric operand after -n is the count, not a file
    words = c.words[1:]
    skip = set()
    for i, w in enumerate(words):
        if w.text in ("-n", "-c", "--lines", "--bytes") and i + 1 < len(words):
            skip.add(id(words[i + 1]))
    return any(id(o) not in skip for o in ops)


def _errors_only(r: "Replayer", out: OutSlice) -> None:
    for line in out.lines[:50]:
        m = CAT_ERR_RE.match(line) or LS_ERR_RE.match(line) or FIND_ERR_RE.match(line)
        if m:
            p = r.resolve(m.group(1))
            if p:
                r.observe_absent(p)


def _content_obs(r: "Replayer", p: str, text: str, out: OutSlice, method: str, full_if_closed: bool,
                 partial_kind: str = "prefix", start_line: int | None = None, extra_flags=()) -> None:
    flags = list(extra_flags)
    if _binary(text):
        r.observe_exists(p, method)
        node = r.paths.get(p)
        if node is not None and node.obs and node.obs[-1].completeness == "path_only":
            node.obs[-1].flags.append("binary_not_recoverable")
        r.stats["binary_reads"] += 1
        return
    if out.wrapped:
        flags.append("wrap_joined")
    alts = [a for a in out.alts]
    if alts:
        flags.append("wrap_ambiguous")
    if out.truncated:
        r.observe_content(p, text, "partial", method, "gapped", start_line, flags + ["output_truncated"])
        return
    if full_if_closed and out.closed:
        r.observe_content(p, text, "full", method, None, None, flags, alternatives=alts)
        return
    if not out.closed:
        flags.append("output_not_closed")
    r.observe_content(p, text, "partial", method, partial_kind, start_line, flags, alternatives=alts)


def _single_error(r: "Replayer", out: OutSlice, p: str) -> bool:
    lines = out.lines
    if len(lines) == 1:
        m = CAT_ERR_RE.match(lines[0])
        if m:
            r.observe_absent(p)
            return True
        if DIR_ERR_RE.match(lines[0]):
            r.observe_exists(p, "error", kind="dir")
            return True
    return False


def _cat(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    numbered = False
    for f in flags:
        if f in ("-n", "--number"):
            numbered = True
        else:
            # -A, -v, -e, -T, -s ... change the bytes shown
            for w in ops:
                p = r.resolve(w)
                if p:
                    r.observe_exists(p, f"cat {f}")
            return
    if not ops:
        return
    if any(not w.literal for w in ops):
        _errors_only(r, out)
        return
    paths = [r.resolve(w) for w in ops]
    if any(p is None for p in paths):
        return
    if len(paths) == 1:
        p = paths[0]
        if _single_error(r, out, p):
            return
        text = out.text
        if numbered:
            text = _strip_numbers(text, all_lines=True)
            if text is None:
                r.observe_exists(p, "cat -n")
                return
        _content_obs(r, p, text, out, "cat -n" if numbered else "cat", True)
        return
    _multi_cat(r, paths, out, numbered)


def _multi_cat(r: "Replayer", paths: list[str], out: OutSlice, numbered: bool) -> None:
    text = out.text
    # drop error lines for missing operands; they appear in order
    missing = set()
    keep_lines = []
    for line in text.split("\n"):
        m = CAT_ERR_RE.match(line)
        if m:
            p = r.resolve(m.group(1))
            if p:
                missing.add(p)
                r.observe_absent(p)
            continue
        keep_lines.append(line)
    text = "\n".join(keep_lines)
    present = [p for p in paths if p not in missing]
    for p in present:
        r.observe_exists(p, "multi_cat")
    r.stats["multi_cat"] += 1
    if numbered or out.truncated or not out.closed:
        return
    # peel known contents from both ends; if exactly one file is left, it is the remainder
    known = {}
    for p in present:
        n = r.paths.get(p)
        if n is not None and n.latest is not None:
            known[p] = n.latest
    lo, hi = 0, len(present)
    s, e = 0, len(text)
    while lo < hi and present[lo] in known and text.startswith(known[present[lo]], s):
        s += len(known[present[lo]])
        lo += 1
    while hi > lo and present[hi - 1] in known and text.endswith(known[present[hi - 1]], s, e) \
            and e - len(known[present[hi - 1]]) >= s:
        e -= len(known[present[hi - 1]])
        hi -= 1
    if hi - lo == 1:
        p = present[lo]
        _content_obs(r, p, text[s:e], out, "multi_cat_peeled", True, extra_flags=["peeled_from_multi_cat"])
        r.stats["multi_cat_peeled"] += 1


def _strip_numbers(text: str, all_lines: bool) -> str | None:
    """Undo `cat -n` / `nl` numbering (%6d + TAB rendered as spaces to column 8)."""
    lines = text.split("\n")
    trailing = text.endswith("\n")
    if trailing:
        lines = lines[:-1]
    out = []
    for line in lines:
        head = line[:6]
        if head.strip().isdigit() and head == head.rjust(6) and (len(line) <= 6 or line[6:8] == "  " or len(line) == 7):
            out.append(line[8:])
        elif not all_lines and line.strip() == "":
            out.append("")
        else:
            return None
    return "\n".join(out) + ("\n" if trailing else "")


def _nl(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    if len(ops) != 1 or not ops[0].literal:
        return
    p = r.resolve(ops[0])
    if p is None or _single_error(r, out, p):
        return
    ba = any(f in ("-ba", "--body-numbering=a") for f in flags) or (
        "-b" in flags)  # nl -b a (separate arg) also numbers all
    if any(f not in ("-ba", "-b", "--body-numbering=a") for f in flags):
        r.observe_exists(p, "nl")
        return
    text = _strip_numbers(out.text, all_lines=ba)
    if text is None:
        r.observe_exists(p, "nl")
        return
    _content_obs(r, p, text, out, "nl", True, extra_flags=[] if ba else ["nl_blank_lines_ambiguous"])


def _count_arg(words: list[Word], default: int) -> tuple[str, str | None, Word | None, list[Word]]:
    """Parse head/tail args -> (unit, count string, None, operands)."""
    unit, count = "n", None
    ops: list[Word] = []
    i = 0
    while i < len(words):
        t = words[i].text
        if t in ("-n", "--lines", "-c", "--bytes") and i + 1 < len(words):
            unit = "c" if t in ("-c", "--bytes") else "n"
            count = words[i + 1].text
            i += 2
            continue
        if t.startswith("--lines="):
            count = t.split("=", 1)[1]
        elif t.startswith("--bytes="):
            unit, count = "c", t.split("=", 1)[1]
        elif re.match(r"^-n[+-]?\d+$", t):
            count = t[2:]
        elif re.match(r"^-c[+-]?\d+$", t):
            unit, count = "c", t[2:]
        elif re.match(r"^-\d+$", t):
            count = t[1:]
        elif t in ("-q", "--quiet", "--silent", "-v", "--verbose"):
            pass
        elif t.startswith("-") and len(t) > 1:
            return unit, "unsupported", None, []
        else:
            ops.append(words[i])
        i += 1
    return unit, count if count is not None else str(default), None, ops


def _head_tail(r: "Replayer", c: SimpleCommand, out: OutSlice, file_word: Word | None) -> None:
    kind = c.name
    unit, count, _, ops = _count_arg(c.words[1:], 10)
    if count == "unsupported" or any(t.text in ("-f", "-F", "--follow") for t in c.words[1:]):
        return
    if file_word is not None:
        ops = [file_word]
    if not ops:
        return
    if any(not w.literal for w in ops):
        _errors_only(r, out)
        return
    paths = [r.resolve(w) for w in ops]
    if any(p is None for p in paths):
        return
    if len(paths) == 1:
        _head_tail_one(r, kind, unit, count, paths[0], out)
        return
    # multiple files: ==> name <== headers
    sections = _split_headers(out.text, ops)
    if sections is None:
        for p in paths:
            r.observe_exists(p, kind)
        return
    for k, (w, body) in enumerate(sections):
        p = r.resolve(w)
        if p is None:
            continue
        is_last = k == len(sections) - 1
        sub = OutSlice(body, out.closed if is_last else True, bool(TRUNC_RE.search(body)), out.wrapped)
        _head_tail_one(r, kind, unit, count, p, sub)


def _split_headers(text: str, ops: list[Word]) -> list[tuple[Word, str]] | None:
    by_name = {w.text: w for w in ops}
    lines = text.split("\n")
    res = []
    cur = None
    buf: list[str] = []
    for i, line in enumerate(lines):
        m = re.match(r"^==> (.+) <==$", line)
        if m and m.group(1) in by_name:
            if cur is not None:
                if buf and buf[-1] == "":
                    buf = buf[:-1]  # separator blank line printed before the next header
                res.append((cur, "\n".join(buf) + "\n" if buf else ""))
            cur = by_name[m.group(1)]
            buf = []
            continue
        if cur is None:
            if line.strip():
                if CAT_ERR_RE.match(line):
                    continue
                return None
            continue
        buf.append(line)
    if cur is not None:
        body = "\n".join(buf)
        res.append((cur, body))
    return res


def _head_tail_one(r: "Replayer", kind: str, unit: str, count: str, p: str, out: OutSlice) -> None:
    if _single_error(r, out, p):
        return
    text = out.text
    method = f"{kind} -{unit} {count}"
    if unit == "c":
        if not count.isdigit():
            r.observe_exists(p, method)
            return
        n = int(count)
        nbytes = len(text.encode("utf-8", "surrogateescape"))
        # tmux drops a lone trailing newline distinction only at the very end; safe for < n
        _content_obs(r, p, text, out, method, nbytes < n, "prefix" if kind == "head" else "suffix")
        return
    if kind == "tail" and count.startswith("+"):
        k = int(count[1:] or "1") if count[1:].isdigit() else None
        if k is None:
            return
        _content_obs(r, p, text, out, method, k <= 1, "suffix", start_line=k)
        return
    if not count.lstrip("-").isdigit():
        r.observe_exists(p, method)
        return
    n = int(count)
    if n < 0:  # head -n -K: all but the last K lines
        _content_obs(r, p, text, out, method, False, "prefix", start_line=1)
        return
    # fewer lines than asked, or a last line without newline: the file ended inside the window
    full = out.n_lines < n or (kind == "head" and bool(text) and not text.endswith("\n") and not out.alts)
    _content_obs(r, p, text, out, method, full, "prefix" if kind == "head" else "suffix",
                 start_line=1 if kind == "head" else None)


def _sed(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    if flags != ["-n"] or len(ops) != 2 or not all(w.literal for w in ops):
        return
    m = SED_PRINT_RE.match(ops[0].text.strip())
    if not m:
        return
    p = r.resolve(ops[1])
    if p is None or _single_error(r, out, p):
        return
    a = int(m.group(1))
    b = m.group(2)
    if b is None:
        b_n = a
    elif b == "$":
        b_n = None
    else:
        b_n = int(b)
    full = a == 1 and (b_n is None or out.n_lines < b_n
                       or (bool(out.text) and not out.text.endswith("\n") and not out.alts))
    if b_n is not None and b_n < a:
        return
    _content_obs(r, p, out.text, out, f"sed -n {ops[0].text}", full, "range", start_line=a)


# -------------------------------------------------------------------- listings
def _listing(r: "Replayer", c: SimpleCommand, out: OutSlice, complete: bool) -> None:
    if not out.closed or out.truncated:
        complete = False
    if c.name == "ls":
        _ls(r, c, out, complete)
    elif c.name == "find":
        _find(r, c, out, complete)
    else:
        _tree(r, c, out, complete)


def _ls(r: "Replayer", c: SimpleCommand, out: OutSlice, complete: bool) -> None:
    flags, ops = _opts(c.words[1:])
    letters = "".join(f[1:] for f in flags if not f.startswith("--"))
    longs = [f for f in flags if f.startswith("--")]
    if any(not (f in ("--all", "--almost-all", "--human-readable", "--color=never", "--color=auto",
                      "--color", "--full-time", "--recursive", "--classify") or f.startswith("--time-style"))
           for f in longs):
        return
    if set(letters) - set("laAhR1FpdtSrnogiscUXv"):
        return
    long_fmt = bool(set(letters) & set("lnog")) or "--full-time" in longs
    show_all = bool(set(letters) & set("aA")) or "--all" in longs or "--almost-all" in longs
    recursive = "R" in letters or "--recursive" in longs
    dirs_only = "d" in letters
    human = "h" in letters or "--human-readable" in longs
    classify = bool(set(letters) & set("Fp")) or "--classify" in longs
    if "s" in letters or "i" in letters:
        return  # extra leading columns
    if any(w.expand for w in ops):
        _errors_only(r, out)
        return
    has_glob = any(w.glob for w in ops)
    if not ops:
        ops_paths = [r.cwd]
        if r.cwd is None:
            return
    else:
        ops_paths = [r.resolve(Word(w.text, w.raw)) for w in ops]
        if any(p is None for p in ops_paths):
            return
    lines = out.lines
    # errors first
    body = []
    for line in lines:
        m = LS_ERR_RE.match(line)
        if m:
            p = r.resolve(m.group(1))
            if p:
                r.observe_absent(p)
            continue
        body.append(line)
    sections: list[tuple[str | None, list[str]]] = []
    multi = len(ops) > 1 or has_glob or recursive
    cur_hdr: str | None = None
    cur: list[str] = []
    for i, line in enumerate(body):
        is_hdr = (multi and line.endswith(":") and (i == 0 or body[i - 1] == "")
                  and not LS_LONG_RE.match(line))
        if is_hdr:
            if cur_hdr is not None or cur:
                sections.append((cur_hdr, cur))
            cur_hdr, cur = line[:-1], []
            continue
        if line == "" and multi:
            continue
        cur.append(line)
    if cur_hdr is not None or cur:
        sections.append((cur_hdr, cur))

    for hdr, entries in sections:
        if hdr is not None:
            base = r.resolve(hdr)
            if base is None:
                continue
            rel_to = base
            r.observe_exists(base, "ls", kind="dir")
        else:
            rel_to = None
            base = None
            if not has_glob and len(ops_paths) == 1 and not dirs_only:
                single = ops_paths[0]
                # `ls FILE` prints the operand itself
                if _is_self_listing(entries, ops, long_fmt):
                    _ls_entry_obs(r, single, entries[0], long_fmt, human)
                    continue
                rel_to = single
                base = single
                r.observe_exists(single, "ls", kind="dir")
        names = set()
        for e in entries:
            if long_fmt and e.startswith("total "):
                continue
            if long_fmt:
                m = LS_LONG_RE.match(e)
                if not m:
                    complete = False
                    continue
                name = m.group(3)
                if m.group(1) == "l" and " -> " in name:
                    name = name.split(" -> ", 1)[0]
                name = _ls_unquote(name)
                if name is None:
                    complete = False
                    continue
                tokens = [name]
            else:
                tokens = _ls_short_names(e)
                if tokens is None:
                    complete = False
                    continue
            for name in tokens:
                kind_hint = None
                if classify and name[-1:] in "/*@=|":
                    kind_hint = "dir" if name.endswith("/") else None
                    name = name[:-1] if name[-1] in "/*@=|" else name
                if name in (".", ".."):
                    continue
                names.add(name)
                if rel_to is not None:
                    p = norm(rel_to + "/" + name)
                else:
                    p = r.resolve(name)
                    if p is None:
                        continue
                _ls_entry_obs(r, p, e, long_fmt, human, kind_hint)
        if base is not None and complete and not dirs_only:
            r.listings.setdefault(base, []).append((r.clock, frozenset(names), show_all,
                                                    "children"))


def _ls_unquote(name: str) -> str | None:
    """GNU ls indents every name by one space when some name needs quotes."""
    if name.startswith(" ") and not name.startswith("  "):
        name = name[1:]
    if name[:1] in ("'", '"') or name.startswith("$'"):
        words = _shell_words(name)
        return words[0] if words and len(words) == 1 else None
    return name


def _ls_short_names(line: str) -> list[str] | None:
    if "'" in line or '"' in line or "\\" in line:
        return _shell_words(line)
    return line.split()


def _shell_words(s: str) -> list[str] | None:
    from .shell import parse
    try:
        sts = parse(s + "\n")
    except Exception:
        return None
    if len(sts) != 1 or len(sts[0].items) != 1 or len(sts[0].items[0][1].commands) != 1:
        return None
    c = sts[0].items[0][1].commands[0]
    if c.redirects or c.assigns:
        return None
    return [w.text for w in c.words]


def _is_self_listing(entries: list[str], ops: list[Word], long_fmt: bool) -> bool:
    if len(entries) != 1 or not ops:
        return False
    e = entries[0]
    if long_fmt:
        m = LS_LONG_RE.match(e)
        return bool(m) and m.group(1) != "d" and _ls_unquote(m.group(3).split(" -> ")[0]) == ops[0].text
    return (_ls_short_names(e) or [None]) == [ops[0].text]


def _ls_entry_obs(r: "Replayer", p: str, line: str, long_fmt: bool, human: bool, kind_hint=None) -> None:
    if long_fmt:
        m = LS_LONG_RE.match(line)
        if not m:
            return
        t = m.group(1)
        if t == "d":
            r.observe_exists(p, "ls", kind="dir")
            return
        if t != "-":
            return  # links, devices
        size = m.group(2)
        r.observe_exists(p, "ls -l", kind="file",
                         size=int(size) if size.isdigit() and not human else None)
        return
    if kind_hint == "dir":
        r.observe_exists(p, "ls", kind="dir")
        return
    if p in r.dirs:
        return
    r.observe_exists(p, "ls", kind="unknown")


def _find(r: "Replayer", c: SimpleCommand, out: OutSlice, complete: bool) -> None:
    words = c.words[1:]
    starts: list[Word] = []
    i = 0
    while i < len(words) and not words[i].text.startswith(("-", "(", "!", "\\(")):
        starts.append(words[i])
        i += 1
    preds = [w.text for w in words[i:]]
    if any(p in ("-exec", "-execdir", "-printf", "-ls", "-fprint", "-delete", "-print0", "-ok") for p in preds):
        return
    if any(w.expand for w in starts):
        return
    if not starts:
        starts = [Word(".", ".")]
    typ = None
    filtered = False
    maxdepth = None
    j = 0
    while j < len(preds):
        t = preds[j]
        if t == "-type" and j + 1 < len(preds):
            typ = preds[j + 1] if typ is None else "mixed"
            j += 2
            continue
        if t == "-maxdepth" and j + 1 < len(preds):
            maxdepth = preds[j + 1]
            j += 2
            continue
        if t in ("-print", "-follow", "-L", "-xdev", "-mount", "-depth"):
            j += 1
            continue
        filtered = True
        j += 1
    start_map = {}
    for w in starts:
        p = r.resolve(Word(w.text, w.raw))
        if p is None:
            return
        start_map[w.text.rstrip("/") or "/"] = p
    lines = out.lines
    seen: list[str] = []
    for line in lines:
        m = FIND_ERR_RE.match(line)
        if m:
            p = r.resolve(m.group(1))
            if p:
                r.observe_absent(p)
            continue
        if not line:
            continue
        hit = None
        for typed, p0 in start_map.items():
            if line == typed or line.startswith(typed.rstrip("/") + "/") or typed == "." and line.startswith("./"):
                hit = (typed, p0)
                break
        if hit is None:
            complete = False
            continue
        typed, p0 = hit
        rel = line[len(typed):].lstrip("/") if line != typed else ""
        p = norm(p0 + "/" + rel) if rel else p0
        seen.append(p)
    seen_set = set(seen)
    for p in seen:
        if typ == "f":
            r.observe_exists(p, "find -type f", kind="file")
        elif typ == "d":
            r.observe_exists(p, "find -type d", kind="dir")
        else:
            is_dir = p in start_map.values() or any(q.startswith(p + "/") for q in seen_set)
            r.observe_exists(p, "find", kind="dir" if is_dir else "unknown")
    if complete and not filtered and typ in (None, "f") and maxdepth in (None,):
        for p0 in start_map.values():
            under = frozenset(q for q in seen_set if q.startswith(p0.rstrip("/") + "/"))
            r.listings.setdefault(p0, []).append(
                (r.clock, under, True, "recursive_files" if typ == "f" else "recursive_all"))
    elif complete and not filtered and typ in (None, "f") and maxdepth == "1":
        for p0 in start_map.values():
            names = frozenset(posixpath.basename(q) for q in seen_set if posixpath.dirname(q) == p0)
            if typ is None:
                r.listings.setdefault(p0, []).append((r.clock, names, True, "children"))


def _tree(r: "Replayer", c: SimpleCommand, out: OutSlice, complete: bool) -> None:
    flags, ops = _opts(c.words[1:])
    if any(f not in ("-a", "-F", "--noreport", "-L") and not f.startswith("-L") for f in flags):
        return
    if any(f.startswith("-L") for f in flags):
        complete = False
    if len(ops) > 1 or (ops and not ops[0].literal):
        return
    root = r.resolve(ops[0]) if ops else r.cwd
    if root is None:
        return
    lines = out.lines
    if not lines:
        return
    stack: list[str] = [root]
    entries: list[tuple[str, int]] = []
    for line in lines[1:]:
        m = TREE_RE.match(line)
        if not m:
            continue
        depth = len(m.group(1)) // 4
        name = m.group(2)
        if " -> " in name:
            name = name.split(" -> ", 1)[0]
        stack = stack[: depth + 1]
        if len(stack) < depth + 1:
            return
        p = norm(stack[-1] + "/" + name.rstrip("/"))
        entries.append((p, depth))
        stack.append(p)
    pset = {p for p, _ in entries}
    for p, _ in entries:
        is_dir = any(q.startswith(p + "/") for q in pset)
        r.observe_exists(p, "tree", kind="dir" if is_dir else "unknown")
    if complete:
        r.listings.setdefault(root, []).append((r.clock, frozenset(pset), "-a" in flags, "recursive_all"))


# -------------------------------------------------------------------- archives
UNZIP_L_RE = re.compile(r"^\s*\d+\s+\d{2,4}-\d{2}-\d{2,4}\s+\d{2}:\d{2}\s+(.+)$")
UNZIP_X_RE = re.compile(r"^\s*(?:inflating|extracting|creating|linking): (.+?)\s*(?:->.*)?$")
TAR_TV_RE = re.compile(r"^[-dlhcbp][rwxsStT-]{9}\s+\S+\s+\d+\s+\S+\s+\S+\s+(.+)$")


def _archive_listing(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    """Remember which members an archive holds (tar -t, unzip -l) or which files an
    extraction printed (tar -xv, unzip), so extraction coverage can be exact."""
    if not out.closed or out.truncated:
        return
    texts = [w.text for w in c.words[1:]]
    names: list[str] = []
    if c.name == "unzip":
        listing = any(t == "-l" or (t.startswith("-") and not t.startswith("--") and "l" in t[1:]) for t in texts)
        quiet = any(t.startswith("-") and "q" in t for t in texts)
        for line in out.lines:
            m = (UNZIP_L_RE if listing else UNZIP_X_RE).match(line)
            if m:
                names.append(m.group(1))
        if listing:
            arch = next((w for w in c.words[1:] if not w.text.startswith("-")), None)
            p = r.resolve(arch) if arch else None
            if p and names:
                r.archive_members[p] = names
        elif not quiet and names:
            r.extract_hint = ("printed_paths", names)
        return
    mode_t = any(t in ("--list",) or (not t.startswith("--") and "t" in t.lstrip("-") and (t.startswith("-") or i == 0))
                 for i, t in enumerate(texts))
    verbose = any(t in ("--verbose",) or (not t.startswith("--") and "v" in t.lstrip("-") and (t.startswith("-") or i == 0))
                  for i, t in enumerate(texts))
    for line in out.lines:
        if not line or line.startswith("tar: ") or line.startswith("gzip: "):
            continue
        if verbose:
            m = TAR_TV_RE.match(line)
            if m:
                names.append(m.group(1).split(" -> ")[0])
                continue
            if mode_t:
                continue
        names.append(line)
    if not names or any(l.startswith("tar: ") and "Error" in l for l in out.lines):
        return
    if mode_t:
        arch = None
        for i, t in enumerate(texts):
            if t.startswith("--file="):
                arch = t.split("=", 1)[1]
                break
            if not t.startswith("--") and (t.startswith("-") or i == 0) and t.lstrip("-").endswith("f") and i + 1 < len(texts):
                arch = texts[i + 1]
                break
        p = r.resolve(arch) if arch else None
        if p:
            r.archive_members[p] = names
    elif verbose:
        r.extract_hint = ("member_names", names)


# -------------------------------------------------------------------- metadata
def _wc(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    letters = "".join(f[1:] for f in flags if not f.startswith("--"))
    if not ops or any(not w.literal for w in ops) or set(letters) - set("lcwm"):
        _errors_only(r, out)
        return
    cols = [ch for ch in "lwc" if ch in letters] if letters else ["l", "w", "c"]
    if "m" in letters:
        return
    for line in out.lines:
        m = WC_RE.match(line)
        if not m or m.group(5) == "total":
            continue
        nums = [g for g in m.groups()[:4] if g is not None]
        if len(nums) != len(cols):
            continue
        p = r.resolve(m.group(5))
        if p is None:
            continue
        r.observe_exists(p, "wc")
        for k, v in zip(cols, nums):
            if k == "l":
                r.observe_meta(p, "lines", int(v))
            elif k == "c":
                r.observe_meta(p, "size", int(v))
    _errors_only(r, out)


def _hash(r: "Replayer", c: SimpleCommand, out: OutSlice, alg: str) -> None:
    flags, ops = _opts(c.words[1:])
    if flags or not ops:
        return
    for line in out.lines:
        m = HASH_RE.match(line)
        if not m:
            continue
        p = r.resolve(m.group(2))
        if p is None:
            continue
        r.observe_exists(p, alg)
        r.observe_meta(p, alg, m.group(1))
    _errors_only(r, out)


def _file(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    if flags or not ops:
        return
    for line in out.lines:
        if ": " not in line:
            continue
        name, desc = line.split(": ", 1)
        p = r.resolve(name.strip())
        if p is None:
            continue
        desc = desc.strip()
        if desc.startswith("cannot open") and "No such file" in desc:
            r.observe_absent(p)
        elif desc == "directory":
            r.observe_exists(p, "file", kind="dir")
        elif desc == "empty":
            r.observe_exists(p, "file", size=0)
        else:
            r.observe_exists(p, "file")


def _stat(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    if flags or not ops:
        return
    cur = None
    for line in out.lines:
        m = re.match(r"^\s*File: ['‘]?(.+?)['’]?$", line)
        if m:
            cur = r.resolve(m.group(1))
            continue
        m = re.match(r"^\s*Size: (\d+)\s+Blocks: \d+\s+IO Block: \d+\s+(.+)$", line)
        if m and cur:
            if m.group(2).strip().startswith("regular"):
                r.observe_exists(cur, "stat", size=int(m.group(1)))
            elif m.group(2).strip() == "directory":
                r.observe_exists(cur, "stat", kind="dir")
            cur = None
    _errors_only(r, out)


def _grep(r: "Replayer", c: SimpleCommand, out: OutSlice) -> None:
    flags, ops = _opts(c.words[1:])
    letters = "".join(f[1:] for f in flags if not f.startswith("--"))
    if "l" in letters and ops:
        targets = ops[1:]
        if any(not w.literal for w in targets):
            return
        tpaths = [r.resolve(w) for w in targets]
        for line in out.lines:
            p = r.resolve(line)
            if p and any(t and (p == t or p.startswith(t.rstrip("/") + "/")) for t in tpaths):
                r.observe_exists(p, "grep -l")
    _errors_only(r, out)
