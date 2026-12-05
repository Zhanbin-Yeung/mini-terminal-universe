"""TU stage 1: deterministic replay of a Terminus-2 trajectory.

Walks the executed commands in order, tracks the agent's file operations,
and collects every file state the terminal output exposes. The result keeps
each pre-existing file at its earliest observed version (E0), records the
agent's own changes separately, and reports final-workspace stats for the
seed filter.

Precision over recall: when a content observation cannot be attributed with
confidence, the file is kept as path-only or partial, never filled in.
"""
from __future__ import annotations

import fnmatch
import hashlib
import posixpath
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

from . import reads
from .paths import norm
from .shell import Pipeline, SimpleCommand, Statement, Word, interpret_echo, interpret_printf, parse
from .terminal import Prompt, Segment, align, initial_prompt, logical_lines
from .trajectory import TMUX_SPECIAL, turns

SCHEMA_VERSION = 1
# Pseudo-filesystems, plus Harbor's own infrastructure that agents stumble on with `find /`
# (agent/verifier logs, the staging server, tests and solutions mounted for grading).
IGNORED_ROOTS = ("/proc", "/sys", "/dev", "/run", "/logs", "/staging", "/tests", "/solution", "/oracle",
                 "/installed-agent")
# Files that come from the t-bench base image rather than the task; reconstruction starts
# from plain ubuntu:24.04, so they are dropped from E0 and from the final workspace.
BASE_IMAGE_NOISE = frozenset({"/app/.gitkeep"})
MAX_WARNINGS = 200

# Commands that never change files (apart from explicit redirections).
READ_ONLY = {
    "cat", "ls", "ll", "find", "tree", "head", "tail", "nl", "less", "more", "grep", "egrep", "fgrep",
    "rg", "wc", "file", "stat", "which", "type", "echo", "printf", "pwd", "md5sum", "sha256sum",
    "sha1sum", "sha512sum", "cksum", "b2sum", "od", "xxd", "hexdump", "strings", "diff", "cmp", "sort",
    "uniq", "cut", "tr", "awk", "jq", "column", "date", "env", "printenv", "id", "whoami", "uname",
    "hostname", "df", "du", "free", "ps", "top", "sleep", "true", "false", ":", "test", "[", "[[",
    "base64", "basename", "dirname", "realpath", "readlink", "seq", "expr", "bc", "history", "clear",
    "set", "export", "unset", "alias", "source", ".", "exit", "wait", "read", "mount", "lsof",
    "zcat", "bzcat", "xzcat", "zless", "zgrep", "zipinfo", "tac", "rev", "fold", "fmt", "comm", "join",
    "paste", "iconv", "sed", "perl", "xargs", "time", "timeout", "nproc", "locale", "lsb_release",
    "getent", "groups", "tput", "reset", "yes", "watch", "dpkg", "apt", "apt-get", "apt-cache", "pip",
    "pip3", "python3-config", "unzip", "tar", "7z", "7za", "gzip", "gunzip", "bzip2", "bunzip2", "xz",
    "unxz", "zip", "cp", "mv", "rm", "mkdir", "rmdir", "touch", "chmod", "chown", "ln", "cd", "pushd",
    "popd", "tee", "dd", "truncate", "wget", "curl", "file", "python3", "python", "bash", "sh", "node",
    "openssl", "gpg", "sha224sum", "sha384sum", "hd", "look", "dos2unix", "unix2dos", "split",
}
# perl/sed/etc. are listed above only so they are not treated as unknown; their
# write behaviour is handled explicitly in _apply_command.
SYSTEM_ONLY = {"apt", "apt-get", "apt-cache", "dpkg", "pip", "pip3", "which", "type", "nproc"}
INTERPRETERS = {"python", "python3", "python3.12", "bash", "sh", "node", "ruby", "php", "perl", "Rscript"}
INTERACTIVE = {"vim", "vi", "nano", "emacs", "less", "more", "top", "man", "htop", "ed"}
EDITORS = {"vim", "vi", "nano", "emacs", "ed"}
SILENT = {"cd", "mkdir", "touch", "rm", "cp", "mv", "chmod", "chown", "export", "true", ":", "unset",
          "alias", "ln", "rmdir", "sleep", "pushd", "popd", "set", "source", "."}
WRITE_HINT_RE = re.compile(
    r"open\([^)]*['\"][^'\"]*[wax+][^'\"]*['\"]|\.write|dump\(|to_csv|to_json|to_excel|savefig|\.save\(|"
    r"makedirs|mkdir|rename|replace\(|shutil|copy|move|extract|unlink|remove\(|rmtree|write_text|"
    r"write_bytes|>\s*\S|tofile|ZipFile\([^)]*['\"][wa]|tarfile\.open\([^)]*['\"]w|touch\(|"
    # code that builds or runs other programs can write anything
    r"setup\(|build_ext|Extension\(|subprocess|os\.system|os\.popen|\bexec\(|cmake|\bmake\b",
)


@dataclass
class Obs:
    content: str | None
    completeness: str            # full, partial, path_only
    t: int
    turn: int
    cmd: int
    command: str
    method: str
    partial_kind: str | None = None  # prefix, suffix, range, gapped, lossy
    start_line: int | None = None
    flags: list[str] = field(default_factory=list)
    confidence: str = "high"
    alternatives: list[str] = field(default_factory=list)  # other readings of ambiguous wraps


class Node:
    """A file identity; survives mv, so reads after a rename still reach E0."""

    __slots__ = ("path", "origin", "reason", "first_t", "pristine", "dirty_maybe", "obs", "meta",
                 "latest", "approx_text", "appended", "mirror", "deleted", "kind", "first_change")

    def __init__(self, path: str, origin: str, reason: str, t: int, kind: str = "file"):
        self.path = path              # path at first observation
        self.origin = origin          # pre, uncertain, suspect, created
        self.reason = reason
        self.first_t = t
        self.pristine = True          # unchanged by the agent so far
        self.dirty_maybe = False      # an opaque command may have changed it
        self.obs: list[Obs] = []      # observations of the original content
        self.meta: dict = {}          # size / lines / hashes seen while pristine
        self.latest: str | None = None  # current content if fully known
        self.approx_text: str | None = None  # best-effort text (e.g. heredoc with $vars)
        self.appended: str | None = ""  # text appended since pristine (None if other edits)
        self.mirror: Node | None = None  # pristine original this node is an unmodified copy of
        self.deleted = False
        self.kind = kind              # file, unknown (listed without type info)
        self.first_change: dict | None = None


@dataclass
class OpaqueOp:
    t: int
    kind: str                      # global, dir, paths
    desc: str
    scope: str | None = None       # directory for kind=dir
    paths: frozenset = frozenset()  # for kind=paths
    text: str | None = None        # script text for kind=global (None = unknown)
    writes: bool = True


class Replayer:
    def __init__(self, prompt: Prompt | None, root: str | None):
        self.prompt = prompt
        self.root = root or "/app"
        self.cwd: str | None = self.root
        self.prev_cwd: str | None = None
        self.paths: dict[str, Node] = {}
        self.nodes: list[Node] = []
        self.dirs: dict[str, str] = {self.root: "pre"}
        self.absent: dict[str, int] = {}
        self.listings: dict[str, list[tuple[int, frozenset, bool, str]]] = {}
        self.opaque: list[OpaqueOp] = []
        self.changes: list[dict] = []
        self.warnings: list[dict] = []
        self.warn_counts: Counter = Counter()
        self.stats: Counter = Counter()
        self.clock = 0
        self.turn = 0
        self.cmd = 0
        self.command = ""
        self.interactive = False
        self.archive_members: dict[str, list[str]] = {}
        self.first_change_clock: int | None = None
        self.extract_hint: tuple[str, list[str]] | None = None

    # ------------------------------------------------------------------ utils
    def warn(self, code: str, detail: str = "") -> None:
        self.warn_counts[code] += 1
        if len(self.warnings) < MAX_WARNINGS:
            self.warnings.append({"turn": self.turn, "cmd": self.cmd, "code": code, "detail": detail[:300]})

    def resolve(self, w: Word | str | None, cwd: str | None = None) -> str | None:
        if w is None:
            return None
        if isinstance(w, Word):
            if not w.literal:
                return None
            s = w.text
        else:
            s = w
        if not s:
            return None
        base = cwd if cwd is not None else self.cwd
        if not s.startswith("/"):
            if base is None:
                return None
            s = base + "/" + s
        return norm(s)

    @staticmethod
    def ignored(p: str) -> bool:
        return any(p == r or p.startswith(r + "/") for r in IGNORED_ROOTS)

    def in_root(self, p: str) -> bool:
        return p == self.root or p.startswith(self.root.rstrip("/") + "/")

    def prov(self, method: str) -> dict:
        return {"turn": self.turn, "cmd": self.cmd, "command": self.command[:300], "method": method}

    def is_dir(self, p: str) -> bool:
        if p in self.dirs:
            return True
        pre = p.rstrip("/") + "/"
        return any(k.startswith(pre) for k in self.paths)

    # ---------------------------------------------------------- classification
    def _listed_absent(self, p: str, t: int) -> bool:
        d, name = posixpath.split(p)
        for anc in [d] + _ancestors(d):
            for (lt, names, dot, mode) in self.listings.get(anc, ()):
                if lt >= t:
                    continue
                rel = p[len(anc) + 1:] if anc != "/" else p[1:]
                if not dot and any(part.startswith(".") for part in rel.split("/")):
                    continue
                if mode == "children" and rel.split("/", 1)[0] not in names:
                    return True  # the path (or the directory leading to it) was not there
                if mode in ("recursive_files", "recursive_all") and p not in names:
                    return True
        return False

    def classify(self, p: str, t: int) -> tuple[str, str]:
        if p in self.absent and self.absent[p] < t:
            return "created", "absent_earlier"
        if self._listed_absent(p, t):
            return "created", "missing_from_earlier_listing"
        for anc in _ancestors(p):
            if self.dirs.get(anc) == "created":
                return "created", "under_agent_created_dir"
            if anc in self.absent and self.absent[anc] < t and anc not in self.dirs:
                return "created", "ancestor_absent_earlier"
        unknown = suspect = False
        why = ""
        base = posixpath.basename(p)
        for op in self.opaque:
            if op.t >= t:
                break
            if op.kind == "paths" and p in op.paths:
                return "created", op.desc
            if op.kind == "dir" and (p == op.scope or p.startswith(op.scope.rstrip("/") + "/")) \
                    and p not in op.paths:  # op.paths here lists exemptions (e.g. the archive itself)
                return "created", op.desc
            if op.kind == "global" and op.writes:
                if op.text is None:
                    unknown = True
                    why = why or op.desc
                elif _mentions(op.text, p, base, self.root):
                    suspect = True
                    why = op.desc
                else:
                    unknown = True  # scripts can build file names at run time
                    why = why or op.desc
        if suspect:
            return "suspect", "mentioned_by:" + why
        if unknown:
            return "uncertain", "after_opaque:" + why
        return "pre", ""

    def node_for(self, p: str, t: int, kind: str = "file") -> Node:
        n = self.paths.get(p)
        if n is not None:
            if n.kind == "unknown" and kind == "file":
                n.kind = "file"
            return n
        origin, reason = self.classify(p, t)
        n = Node(p, origin, reason, t, kind)
        self.paths[p] = n
        self.nodes.append(n)
        self._register_parents(p, origin)
        return n

    def _register_parents(self, p: str, origin: str) -> None:
        for anc in _ancestors(p):
            if anc in self.dirs:
                break
            self.dirs[anc] = "pre" if origin in ("pre", "uncertain") else "unknown"

    def new_created(self, p: str, how: str, content: str | None, approx: str | None = None) -> Node:
        n = Node(p, "created", how, self.clock)
        n.pristine = False
        n.latest = content
        n.approx_text = approx if approx is not None else content
        n.appended = None
        self.paths[p] = n
        self.nodes.append(n)
        self._register_parents(p, "created")
        return n

    # ------------------------------------------------------------ observations
    def observe_exists(self, p: str, method: str, kind: str = "file", size: int | None = None) -> None:
        if self.ignored(p):
            return
        if kind == "dir":
            if p not in self.dirs:
                origin, _ = self.classify(p, self.clock)
                self.dirs[p] = "pre" if origin in ("pre", "uncertain") else "unknown"
            self._register_parents(p, "pre")
            return
        if p in self.dirs and kind == "unknown":
            return
        n = self.node_for(p, self.clock, kind)
        if n.pristine and not n.obs:
            n.obs.append(Obs(None, "path_only", self.clock, self.turn, self.cmd, self.command, method))
        if size is not None:
            self.observe_meta(p, "size", size)
            if size == 0 and n.pristine and not n.dirty_maybe:
                self.observe_content(p, "", "full", method + ":size0")
            elif size == 0 and n.latest is None and not n.pristine:
                n.latest = ""

    def observe_absent(self, p: str) -> None:
        if self.ignored(p):
            return
        self.absent.setdefault(p, self.clock)
        n = self.paths.get(p)
        if n is not None and not n.deleted:
            # our model thought it existed: something we could not see removed it
            self.warn("absent_but_tracked", p)
            self._delete(p, record=False)

    def observe_meta(self, p: str, key: str, value) -> None:
        n = self.paths.get(p)
        if n is None:
            if self.ignored(p):
                return
            n = self.node_for(p, self.clock)
        if n.pristine and not n.dirty_maybe:
            n.meta.setdefault(key, value)
        if n.mirror is not None and n.pristine:
            n.mirror.meta.setdefault(key, value)

    def observe_content(self, p: str, content: str | None, completeness: str, method: str,
                        partial_kind: str | None = None, start_line: int | None = None,
                        flags: list[str] | None = None, alternatives: list[str] | None = None) -> None:
        if self.ignored(p):
            return
        if p in self.dirs and p not in self.paths:
            return
        n = self.node_for(p, self.clock)
        flags = list(flags or [])
        alternatives = list(alternatives or [])
        if completeness == "full" and not alternatives:
            n.latest = content
            if content is not None:
                n.approx_text = content
        if n.pristine:
            conf = "low" if n.dirty_maybe else "high"
            if n.dirty_maybe:
                flags.append("read_after_opaque_command")
            o = Obs(content, completeness, self.clock, self.turn, self.cmd, self.command, method,
                    partial_kind, start_line, flags, conf, alternatives)
            n.obs.append(o)
            if n.mirror is not None:
                n.mirror.obs.append(Obs(content, completeness, self.clock, self.turn, self.cmd, self.command,
                                        method + ":via_copy", partial_kind, start_line, flags + ["via_copy"],
                                        "low" if n.mirror.dirty_maybe else conf, alternatives))
        elif (n.origin in ("pre", "uncertain") and completeness == "full" and content is not None
              and not alternatives
              and n.appended and content.endswith(n.appended) and not n.dirty_maybe):
            base = content[: len(content) - len(n.appended)]
            n.obs.append(Obs(base, "full", self.clock, self.turn, self.cmd, self.command, method + ":minus_append",
                             flags=flags + ["derived_from_append"], confidence="low"))
            n.appended = None

    # ----------------------------------------------------------------- changes
    def _change(self, op: str, path: str, **kw) -> None:
        if self.first_change_clock is None:
            self.first_change_clock = self.clock
        rec = {"turn": self.turn, "cmd": self.cmd, "op": op, "path": path}
        rec.update(kw)
        self.changes.append(rec)

    def _touch_node(self, n: Node, op: str) -> None:
        if n.pristine:
            n.pristine = False
            n.first_change = {"turn": self.turn, "cmd": self.cmd, "op": op}

    def write_file(self, p: str | None, content: str | None, append: bool, how: str,
                   approx: str | None = None) -> None:
        if p is None:
            self.warn("unresolved_write_target", self.command[:120])
            self._global_opaque("unresolved write target", None)
            return
        if p in ("/dev/null", "/dev/stdout", "/dev/stderr") or self.ignored(p):
            return
        n = self.paths.get(p)
        if n is None or n.deleted:
            if append:
                # appending to a file we never saw: it may already exist
                origin, reason = self.classify(p, self.clock)
                if origin == "pre" and p not in self.absent:
                    n = self.node_for(p, self.clock)
                    n.appended = content if content is not None else None
                    self._touch_node(n, "append")
                    n.latest = None
                    n.approx_text = None
                    self._change("append", p, content=content, content_known=content is not None,
                                 target_existed="unknown")
                    return
            self.new_created(p, how, content, approx)
            self._change("create", p, content=content, content_known=content is not None, via=how)
            return
        self._touch_node(n, "append" if append else "overwrite")
        if append:
            if n.appended is not None and content is not None:
                n.appended += content
            else:
                n.appended = None
            n.latest = n.latest + content if (n.latest is not None and content is not None) else None
            n.approx_text = (n.approx_text or "") + (approx or content or "")
        else:
            n.appended = None
            n.latest = content
            n.approx_text = approx if approx is not None else content
        n.mirror = None
        self._change("append" if append else "overwrite", p, content=content, content_known=content is not None,
                     via=how)

    def modify_unknown(self, p: str | None, how: str) -> None:
        if p is None:
            self._global_opaque(how, None)
            return
        if self.ignored(p):
            return
        n = self.paths.get(p)
        if n is None:
            n = self.node_for(p, self.clock)
        self._touch_node(n, "modify_unknown")
        n.latest = None
        n.appended = None
        n.mirror = None
        self._change("modify_unknown", p, via=how)

    def _delete(self, p: str, record: bool = True, how: str = "rm") -> None:
        n = self.paths.pop(p, None)
        if n is None:
            return
        n.deleted = True
        self.absent[p] = self.clock
        if record:
            self._touch_node(n, "delete")
            self._change("delete", p, via=how)

    def delete_tree(self, p: str, recursive: bool, how: str) -> None:
        targets = [p] if p in self.paths else []
        if recursive:
            pre = p.rstrip("/") + "/"
            targets += [k for k in self.paths if k.startswith(pre)]
            for d in [d for d in self.dirs if d == p or d.startswith(pre)]:
                del self.dirs[d]
                self.absent[d] = self.clock
        for k in targets:
            self._delete(k, how=how)
        if not targets:
            self.absent.setdefault(p, self.clock)

    def move(self, src: str, dst: str) -> None:
        if src in self.paths:
            n = self.paths.pop(src)
            if dst in self.paths and self.paths[dst] is not n:
                self._delete(dst, how="mv_overwrite")
            self.paths[dst] = n
            self.absent[src] = self.clock
            self.absent.pop(dst, None)
            self._register_parents(dst, "created")
            self._change("move", dst, src=src)
            return
        pre = src.rstrip("/") + "/"
        moved = [k for k in self.paths if k.startswith(pre)]
        if moved or src in self.dirs:
            for k in moved:
                n = self.paths.pop(k)
                nk = dst + k[len(src):]
                self.paths[nk] = n
                self.absent[k] = self.clock
            for d in [d for d in self.dirs if d == src or d.startswith(pre)]:
                self.dirs[dst + d[len(src):]] = self.dirs.pop(d)
            self._change("move", dst, src=src, tree=True)
            # files we never saw under src are now under dst
            self.opaque.append(OpaqueOp(self.clock, "dir", f"mv {src}", scope=dst))
            return
        # unseen source: dst now holds something we never saw
        origin, _ = self.classify(src, self.clock)
        if origin in ("pre", "uncertain"):
            n = self.node_for(src, self.clock)
            n.obs.append(Obs(None, "path_only", self.clock, self.turn, self.cmd, self.command, "mv_source"))
            self.move(src, dst)
            return
        self.opaque.append(OpaqueOp(self.clock, "paths", f"mv {src}", paths=frozenset([dst])))
        self._change("move", dst, src=src, src_seen=False)

    def copy(self, src: str, dst: str, recursive: bool) -> None:
        if src in self.paths:
            s = self.paths[src]
            if dst in self.paths and not self.paths[dst].deleted:
                d = self.paths[dst]
                self._touch_node(d, "overwrite")
                d.latest = s.latest
                d.approx_text = s.approx_text
                d.appended = None
                d.mirror = s if s.pristine else None
            else:
                d = self.new_created(dst, "cp", s.latest, s.approx_text)
                d.mirror = s if (s.pristine and s.origin in ("pre", "uncertain")) else None
                d.pristine = True if d.mirror is not None else False
            self._change("copy", dst, src=src, content_known=s.latest is not None)
            return
        if recursive or src in self.dirs or self.is_dir(src):
            pre = src.rstrip("/") + "/"
            for k in [k for k in list(self.paths) if k.startswith(pre)]:
                self.copy(k, dst + k[len(src):], False)
            self.dirs.setdefault(dst, "created")
            self.opaque.append(OpaqueOp(self.clock, "dir", f"cp -r {src}", scope=dst))
            self._change("copy", dst, src=src, tree=True)
            return
        origin, _ = self.classify(src, self.clock)
        if origin in ("pre", "uncertain"):
            n = self.node_for(src, self.clock)
            n.obs.append(Obs(None, "path_only", self.clock, self.turn, self.cmd, self.command, "cp_source"))
            self.copy(src, dst, False)
            return
        self.opaque.append(OpaqueOp(self.clock, "paths", f"cp {src}", paths=frozenset([dst])))
        self._change("copy", dst, src=src, src_seen=False)

    def _global_opaque(self, desc: str, text: str | None, writes: bool = True) -> None:
        self.opaque.append(OpaqueOp(self.clock, "global", desc[:120], text=text, writes=writes))
        if not writes:
            return
        for n in self.paths.values():
            if not n.pristine or n.dirty_maybe:
                continue
            p = _node_current_path(self, n)
            if text is None or _mentions(text, p, posixpath.basename(p), self.root):
                n.dirty_maybe = True

    # ---------------------------------------------------------------- the loop
    def run(self, conversations: list[dict]) -> None:
        for tr in turns(conversations):
            self.turn = tr.turn
            if not tr.executed:
                if not tr.json_ok and tr.obs_kind in ("incremental", "screen"):
                    # Harbor ran something we could not parse
                    self.warn("unparsed_executed_turn")
                    self._global_opaque("unparsed turn", None)
                self.stats["turns_skipped"] += 1
                continue
            self.stats["turns"] += 1
            self._run_turn(tr)

    def _run_turn(self, tr) -> None:
        # Concatenate keystrokes; tmux special keys split the stream.
        chunks: list[tuple[int, str]] = []
        buf = ""
        buf_cmd = 0
        starts: list[int] = []
        owners: list[int] = []
        for ci, ks in enumerate(tr.keystrokes):
            if ks.strip() in TMUX_SPECIAL:
                if buf:
                    chunks.append((buf_cmd, buf))
                    buf = ""
                chunks.append((ci, "\x00" + ks.strip()))
                continue
            if not buf:
                buf_cmd = ci
            starts.append(len(buf))
            owners.append(ci)
            buf += ks
        if buf:
            chunks.append((buf_cmd, buf))

        lines = []
        if tr.obs_text is not None:
            lines = logical_lines(tr.obs_text, self.prompt)
        all_stmts: list[tuple[int, Statement, bool]] = []
        for base_cmd, text in chunks:
            if text.startswith("\x00"):
                key = text[1:]
                if key in ("C-c", "C-d", "q", "Escape") and self.interactive:
                    self.interactive = False
                continue
            # statements only run once a newline is sent
            runnable = text[: text.rfind("\n") + 1] if "\n" in text else ""
            if not runnable:
                continue
            for st in parse(runnable):
                pos = runnable.find(st.first_line) if st.first_line else 0
                # map statement back to the command object that started it
                local = [s for s, o in zip(starts, owners) if o >= base_cmd]
                ci = base_cmd
                if pos >= 0:
                    k = bisect_right(local, pos) - 1
                    ci = base_cmd + max(k, 0)
                all_stmts.append((ci, st, st.complete))
        segs = align(lines, [st.first_line for _, st, _ in all_stmts]) if lines else [None] * len(all_stmts)
        for (ci, st, complete), seg in zip(all_stmts, segs):
            self.cmd = ci
            self.command = st.source or st.first_line
            if self.interactive:
                if seg is None:
                    self.stats["stmts_in_interactive"] += 1
                    continue
                self.interactive = False
            if not complete:
                self.warn("unterminated_quote_or_heredoc", st.first_line[:120])
                self._global_opaque("unterminated input", None)
                continue
            if seg is not None and seg.cwd:
                shown = _expand_home(seg.cwd)
                if self.cwd != shown:
                    if self.cwd is not None:
                        self.warn("cwd_resync", f"{self.cwd} -> {shown}")
                    self.cwd = shown
            if seg is not None and any(l.text.endswith(": event not found") and l.text.startswith("bash: ")
                                       for l in seg.lines[:3]):
                self.warn("history_expansion_failed", st.first_line[:120])
                continue  # bash refused the line; nothing ran
            self.stats["stmts"] += 1
            if seg is None:
                self.stats["stmts_unaligned"] += 1
            self._apply_statement(st, seg)

    # ------------------------------------------------------------- statements
    def _apply_statement(self, st: Statement, seg: Segment | None) -> None:
        if st.compound or st.background:
            self.stats["compound"] += 1
            self._apply_compound(st)
            return
        slices = reads.split_output(self, st, seg)
        for k, (conn, pipe) in enumerate(st.items):
            self.clock += 1
            maybe = conn == "||"
            self.extract_hint = None
            if slices is not None and slices[k] is not None:
                reads.observe_pipeline(self, pipe, slices[k], seg)
            self._apply_pipeline(pipe, maybe=maybe)

    def _apply_compound(self, st: Statement) -> None:
        saved = self.cwd
        for cmd in st.simple_commands():
            self.clock += 1
            if not cmd.words:
                for r in cmd.redirects:
                    if r.writes_file:
                        self.modify_unknown(self.resolve(r.target), "compound_redirect")
                continue
            name = cmd.words[0].text
            if name.startswith("__") or name in READ_ONLY and name not in ("cp", "mv", "rm", "mkdir", "touch",
                                                                          "tee", "sed", "perl", "unzip", "tar",
                                                                          "7z", "gzip", "gunzip", "python3",
                                                                          "python", "bash", "sh", "dd", "zip",
                                                                          "wget", "curl", "ln", "truncate",
                                                                          "bzip2", "xz", "base64", "split"):
                for r in cmd.redirects:
                    if r.writes_file:
                        self.modify_unknown(self.resolve(r.target), "compound_redirect")
                continue
            # anything that writes inside a loop/conditional: effects are not reliable
            self._apply_command(cmd, stdin=None, maybe=True)
        if self.cwd != saved:
            self.cwd = saved

    def _apply_pipeline(self, pipe: Pipeline, maybe: bool = False) -> None:
        stdin: str | None = None
        n = len(pipe.commands)
        for i, cmd in enumerate(pipe.commands):
            hd = cmd.stdin_heredoc()
            hs = cmd.stdin_herestring()
            if hd is not None:
                stdin = hd.body if hd.exact else None
                approx = hd.body
            elif hs is not None:
                stdin = hs.text + "\n" if hs.literal else None
                approx = stdin
            else:
                approx = stdin
                for r in cmd.redirects:
                    if r.op == "<" and r.target is not None:
                        p = self.resolve(r.target)
                        node = self.paths.get(p) if p else None
                        stdin = node.latest if node else None
                        approx = stdin
                if i == 0 and hd is None and hs is None and not any(r.op == "<" for r in cmd.redirects):
                    stdin = None
            stdout = self._apply_command(cmd, stdin=stdin, approx_stdin=approx, maybe=maybe,
                                         last=(i == n - 1))
            stdin = stdout

    def _apply_command(self, cmd: SimpleCommand, stdin: str | None, approx_stdin: str | None = None,
                       maybe: bool = False, last: bool = True) -> str | None:
        """Apply one simple command's file effects; return its stdout if statically known."""
        if not cmd.words:
            out = None
            for r in cmd.redirects:
                if r.writes_file:
                    # `> file` alone truncates/creates
                    self.write_file(self.resolve(r.target), "" if not maybe else None, r.append, "redirect")
            return out
        name = cmd.words[0].text
        base = cmd.name
        args = cmd.words[1:]
        stdout: str | None = None
        approx_out: str | None = None

        if base in ("echo",):
            if all(a.literal or not a.expand for a in args):
                stdout = interpret_echo([a.text for a in args])
            approx_out = interpret_echo([a.text for a in args])
        elif base == "printf":
            if all(not a.expand for a in args):
                stdout = interpret_printf([a.text for a in args])
            approx_out = interpret_printf([a.text for a in args])
        elif base == "cat":
            files = [a for a in args if not (a.text.startswith("-") and len(a.text) > 1)]
            flags = [a.text for a in args if a.text.startswith("-") and len(a.text) > 1]
            if not files or (len(files) == 1 and files[0].text == "-"):
                stdout = stdin if not flags else None
                approx_out = approx_stdin
            elif not flags:
                parts = []
                for a in files:
                    p = self.resolve(a)
                    node = self.paths.get(p) if p else None
                    parts.append(node.latest if node is not None else None)
                if all(x is not None for x in parts):
                    stdout = "".join(parts)
                approx_out = stdout
        elif base == "cd":
            self._cd(args)
        elif base in ("pushd",):
            self.prev_cwd = self.cwd
            self._cd(args)
        elif base == "mkdir":
            parents = any(a.text.startswith("-") and "p" in a.text for a in args)
            for a in args:
                if a.text.startswith("-"):
                    continue
                p = self.resolve(a)
                if p is None:
                    self.warn("unresolved_mkdir", a.raw)
                    continue
                chain = [p] + (_ancestors(p) if parents else [])
                for d in chain:
                    if d in self.dirs or d in self.paths:
                        break
                    known_absent = (d in self.absent or self._listed_absent(d, self.clock + 1)
                                    or self.dirs.get(posixpath.dirname(d)) == "created")
                    self.dirs[d] = "created" if (known_absent or (not parents and not maybe)) else "maybe_created"
                    self._change("mkdir", d)
                # parents were created first: resolve from the top so children inherit "created"
                for d in reversed(chain):
                    if self.dirs.get(d) == "maybe_created" and self.dirs.get(posixpath.dirname(d)) == "created":
                        self.dirs[d] = "created"
        elif base == "touch":
            for a in args:
                if a.text.startswith("-"):
                    continue
                p = self.resolve(a)
                if p is None:
                    self._global_opaque("touch with expansion", " ".join(x.raw for x in args))
                    continue
                if p not in self.paths:
                    origin, _ = self.classify(p, self.clock)
                    if origin == "pre" and p not in self.absent:
                        # touching an unseen path: it may or may not have existed
                        n = self.new_created(p, "touch", None)
                        n.reason = "touch_unseen"
                    else:
                        self.new_created(p, "touch", "")
                    self._change("touch", p)
        elif base in ("rm", "rmdir"):
            recursive = any(a.text.startswith("-") and ("r" in a.text or "R" in a.text) for a in args) or base == "rmdir"
            for a in args:
                if a.text.startswith("-") and a.literal:
                    continue
                if a.glob and not a.expand:
                    pat = self.resolve(Word(a.text, a.raw))
                    if pat is None:
                        continue
                    for k in [k for k in list(self.paths) if glob_match(k, pat)]:
                        self.delete_tree(k, recursive, "rm_glob")
                    for d in [d for d in list(self.dirs) if glob_match(d, pat)]:
                        self.delete_tree(d, recursive, "rm_glob")
                    continue
                p = self.resolve(a)
                if p is None:
                    self.warn("unresolved_rm", a.raw)
                    continue
                self.delete_tree(p, recursive, base)
        elif base in ("cp", "mv", "install", "rsync"):
            self._cp_mv(base, args, maybe)
        elif base == "ln":
            ops = [a for a in args if not a.text.startswith("-")]
            if len(ops) >= 2:
                p = self.resolve(ops[-1])
                if p is not None and p not in self.paths:
                    self.new_created(p, "ln", None)
                    self._change("link", p)
        elif base == "tee":
            append = any(a.text in ("-a", "--append") for a in args)
            for a in args:
                if a.text.startswith("-"):
                    continue
                self.write_file(self.resolve(a), stdin if not maybe else None, append, "tee",
                                approx=approx_stdin)
            stdout = stdin
            approx_out = approx_stdin
        elif base in ("sed", "perl"):
            self._sed_perl(base, args)
        elif base in ("unzip", "tar", "7z", "7za", "gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "zip"):
            self._archive(base, args)
        elif base in ("dd", "truncate", "wget", "curl", "split", "dos2unix", "unix2dos"):
            self._misc_writer(base, args)
        elif base in EDITORS:
            for a in args:
                if not a.text.startswith("-") and not a.text.startswith("+"):
                    self.modify_unknown(self.resolve(a), base)
            self.interactive = True
        elif base in INTERACTIVE:
            self.interactive = True
        elif base in INTERPRETERS or name.startswith("./") or name.endswith((".py", ".sh")):
            self._interpreter(cmd, stdin, approx_stdin)
        elif base in READ_ONLY or base in SYSTEM_ONLY:
            pass
        elif base.startswith("__"):
            pass
        else:
            self.stats["unknown_command"] += 1
            self.warn("unknown_command", base)
            self._global_opaque(base, " ".join(w.raw for w in cmd.words))

        # redirections
        for r in cmd.redirects:
            if not r.writes_file:
                continue
            p = self.resolve(r.target)
            content = stdout if (r.is_stdout and r.op not in ("&>", "&>>") and not maybe) else None
            approx = approx_out if r.is_stdout else None
            if not r.is_stdout:
                # stderr capture: usually empty but unknowable
                content = None
            self.write_file(p, content, r.append, f"redirect:{base}", approx=approx)
        if any(r.is_stdout and r.writes_file for r in cmd.redirects):
            return ""
        return stdout

    def _cd(self, args: list[Word]) -> None:
        ops = [a for a in args if not (a.text.startswith("-") and a.text != "-")]
        if not ops:
            self.prev_cwd, self.cwd = self.cwd, "/root"
            return
        if ops[0].text == "-" and ops[0].literal:
            self.prev_cwd, self.cwd = self.cwd, self.prev_cwd
            return
        p = self.resolve(ops[0])
        if p is None:
            self.warn("unresolved_cd", ops[0].raw)
        self.prev_cwd, self.cwd = self.cwd, p
        if p is not None and p not in self.dirs:
            self.observe_exists(p, "cd", kind="dir")

    def _cp_mv(self, base: str, args: list[Word], maybe: bool) -> None:
        recursive = base in ("rsync",) or any(
            a.text.startswith("-") and not a.text.startswith("--") and ("r" in a.text or "R" in a.text or "a" in a.text)
            for a in args) or any(a.text in ("--recursive", "--archive") for a in args)
        ops = [a for a in args if not (a.text.startswith("-") and a.literal)]
        target_dir_flag = None
        for i, a in enumerate(args):
            if a.text == "-t" and i + 1 < len(args):
                target_dir_flag = args[i + 1]
        if target_dir_flag is not None:
            ops = [a for a in ops if a is not target_dir_flag]
            dst_w = target_dir_flag
            srcs = ops
        else:
            if len(ops) < 2:
                return
            dst_w, srcs = ops[-1], ops[:-1]
        dst = self.resolve(dst_w)
        if dst is None:
            self.warn(f"unresolved_{base}_target", dst_w.raw)
            self._global_opaque(f"{base} to unresolved target", None)
            return
        dst_is_dir = (dst_w.text.endswith("/") or target_dir_flag is not None or len(srcs) > 1
                      or self.is_dir(dst))
        for s in srcs:
            if s.glob and not s.expand:
                pat = self.resolve(Word(s.text, s.raw))
                matched = [k for k in list(self.paths) if pat and glob_match(k, pat)
                           and "/" not in k[len(posixpath.dirname(pat)) + 1:]]
                for k in matched:
                    self._cp_mv_one(base, k, dst + "/" + posixpath.basename(k), recursive)
                # unseen matches land in dst
                self.opaque.append(OpaqueOp(self.clock, "dir", f"{base} glob", scope=dst))
                continue
            sp = self.resolve(s)
            if sp is None:
                self.warn(f"unresolved_{base}_source", s.raw)
                self.opaque.append(OpaqueOp(self.clock, "dir" if dst_is_dir else "paths", f"{base} unresolved",
                                            scope=dst if dst_is_dir else None,
                                            paths=frozenset() if dst_is_dir else frozenset([dst])))
                if base == "mv":
                    self._global_opaque("mv unresolved source", " ".join(a.raw for a in args))
                continue
            target = dst + "/" + posixpath.basename(sp) if dst_is_dir else dst
            if base == "rsync" and s.text.endswith("/"):
                target = dst
            self._cp_mv_one(base, sp, target, recursive)
        if maybe:
            self.warn("conditional_copy_move", self.command[:120])

    def _cp_mv_one(self, base: str, src: str, dst: str, recursive: bool) -> None:
        if base == "mv":
            self.move(src, dst)
        else:
            self.copy(src, dst, recursive)

    def _sed_perl(self, base: str, args: list[Word]) -> None:
        inplace = any(a.text.startswith("-i") or (a.text.startswith("-") and not a.text.startswith("--")
                                                  and "i" in a.text and base == "perl")
                      or a.text.startswith("--in-place") for a in args)
        if not inplace:
            return
        ops = []
        skip_next = False
        script_seen = False
        has_e = any(a.text in ("-e", "--expression") or a.text.startswith("-") and "e" in a.text[1:]
                    for a in args if a.text.startswith("-") and not a.text.startswith("--in"))
        for a in args:
            if skip_next:
                skip_next = False
                continue
            if a.text in ("-e", "-f", "--expression", "--file"):
                skip_next = True
                continue
            if a.text.startswith("-"):
                continue
            if not has_e and not script_seen:
                script_seen = True
                continue
            ops.append(a)
        for a in ops:
            if a.glob and not a.expand:
                pat = self.resolve(Word(a.text, a.raw))
                for k in [k for k in list(self.paths) if pat and glob_match(k, pat)]:
                    self.modify_unknown(k, f"{base} -i")
                continue
            self.modify_unknown(self.resolve(a), f"{base} -i")

    def _archive(self, base: str, args: list[Word]) -> None:
        texts = [a.text for a in args]
        ops = [a for a in args if not a.text.startswith("-")]
        if base == "unzip":
            if any(t in ("-l", "-Z", "-t", "-v", "-p", "-c", "-z") or (t.startswith("-") and set(t[1:]) & set("lZtvpcz"))
                   for t in texts):
                return
            dest = None
            for i, t in enumerate(texts):
                if t == "-d" and i + 1 < len(args):
                    dest = self.resolve(args[i + 1])
                    ops = [o for o in ops if o is not args[i + 1]]
                elif t.startswith("-d") and len(t) > 2:
                    dest = self.resolve(t[2:])
            if dest is None:
                dest = self.cwd
            arch = self.resolve(ops[0]) if ops else None
            self._extraction(dest, "unzip", arch, printed_relative_to_cwd=True)
            return
        if base == "tar":
            long_modes = {"--extract": "x", "--get": "x", "--create": "c", "--list": "t", "--append": "r",
                          "--update": "u"}
            mode = ""
            for i, t in enumerate(texts):
                if t in long_modes:
                    mode = long_modes[t]
                    break
                if t.startswith("--") or not (t.startswith("-") or i == 0):
                    continue
                mode = next((m for m in "xctru" if m in t.lstrip("-")), "")
                if mode:
                    break
            if mode == "t" or not mode:
                return
            dest = self.cwd
            out_file = None
            for i, t in enumerate(texts):
                if t in ("-C", "--directory") and i + 1 < len(args):
                    dest = self.resolve(args[i + 1])
                elif t.startswith("--directory="):
                    dest = self.resolve(t.split("=", 1)[1])
            # archive file: the word after the short-option cluster that ends in f
            for i, t in enumerate(texts):
                if t.startswith("--file="):
                    out_file = self.resolve(t.split("=", 1)[1])
                    break
                if not t.startswith("--") and (t.startswith("-") or i == 0) and t.lstrip("-").endswith("f"):
                    if i + 1 < len(args):
                        out_file = self.resolve(args[i + 1])
                    break
            if mode == "x":
                self._extraction(dest, "tar -x", out_file)
            elif out_file is not None:
                self.write_file(out_file, None, mode in "ru", "tar -c")
            return
        if base in ("7z", "7za"):
            sub = ops[0].text if ops else ""
            if sub in ("x", "e"):
                dest = self.cwd
                for t in texts:
                    if t.startswith("-o"):
                        dest = self.resolve(t[2:])
                self._extraction(dest, "7z x")
            elif sub in ("a", "u") and len(ops) > 1:
                self.write_file(self.resolve(ops[1]), None, False, "7z a")
            return
        if base == "zip":
            if any(t in ("-T", "-sf") for t in texts):
                return
            if ops:
                self.write_file(self.resolve(ops[0]), None, False, "zip")
            return
        # gzip family
        keep = any(t in ("-k", "--keep", "-c", "--stdout") or (t.startswith("-") and not t.startswith("--") and ("k" in t[1:] or "c" in t[1:])) for t in texts)
        listing = any(t in ("-l", "-t", "--list", "--test") for t in texts)
        if listing:
            return
        decompress = base in ("gunzip", "bunzip2", "unxz") or any(t in ("-d", "--decompress") or (t.startswith("-") and not t.startswith("--") and "d" in t[1:]) for t in texts)
        ext = {"gzip": ".gz", "gunzip": ".gz", "bzip2": ".bz2", "bunzip2": ".bz2", "xz": ".xz", "unxz": ".xz"}[base]
        for a in ops:
            p = self.resolve(a)
            if p is None:
                self._global_opaque(f"{base} unresolved", " ".join(x.raw for x in args))
                continue
            if any(t in ("-c", "--stdout") or (t.startswith("-") and not t.startswith("--") and "c" in t[1:]) for t in texts):
                continue  # writes to stdout (redirect handled by caller)
            if decompress:
                outp = p[: -len(ext)] if p.endswith(ext) else (p[:-4] + ".tar" if p.endswith(".tgz") else None)
                if outp:
                    self.write_file(outp, None, False, base)
            else:
                self.write_file(p + ext, None, False, base)
            if not keep:
                self.delete_tree(p, False, base)

    def _extraction(self, dest: str | None, how: str, archive: str | None = None,
                    printed_relative_to_cwd: bool = False) -> None:
        if dest is None:
            self.warn("unresolved_extraction_dest", self.command[:120])
            self._global_opaque(how, None)
            return
        if dest not in self.dirs:
            self.dirs[dest] = "maybe_created"
        names = None
        base = dest
        if self.extract_hint is not None:
            kind, names = self.extract_hint
            if kind == "printed_paths" and printed_relative_to_cwd:
                base = self.cwd
        elif archive is not None and archive in self.archive_members:
            names = self.archive_members[archive]
        if names and base is not None:
            paths = set()
            for nm in names:
                p = self.resolve(nm.rstrip("/"), base)
                if p is None:
                    continue
                if nm.endswith("/"):
                    self.dirs.setdefault(p, "maybe_created")
                else:
                    paths.add(p)
            self.opaque.append(OpaqueOp(self.clock, "paths", how, paths=frozenset(paths)))
            for p in paths:
                n = self.paths.get(p)
                if n is not None:
                    self._touch_node(n, "overwrite")
                    n.latest = None
                    n.appended = None
            self.stats["extractions_exact"] += 1
            self._change("extract", dest, via=how, members=len(paths))
            return
        self.stats["extractions_dir_scoped"] += 1
        self.opaque.append(OpaqueOp(self.clock, "dir", how, scope=dest,
                                    paths=frozenset([archive]) if archive else frozenset()))
        pre = dest.rstrip("/") + "/"
        for n in self.paths.values():
            p = _node_current_path(self, n)
            if n.pristine and (p.startswith(pre)):
                n.dirty_maybe = True
        self._change("extract", dest, via=how)

    def _misc_writer(self, base: str, args: list[Word]) -> None:
        texts = [a.text for a in args]
        if base == "dd":
            for t in texts:
                if t.startswith("of="):
                    self.write_file(self.resolve(t[3:]), None, False, "dd")
            return
        if base == "truncate":
            ops = [a for a in args if not a.text.startswith("-")]
            for a in ops:
                if a.text.isdigit() or a.text.startswith(("+", "-")) or a.text.endswith(("K", "M", "G")):
                    continue
                self.modify_unknown(self.resolve(a), "truncate")
            return
        if base in ("wget", "curl"):
            for i, t in enumerate(texts):
                if t in ("-O", "-o", "--output", "--output-document") and i + 1 < len(args):
                    if args[i + 1].text != "-":
                        self.write_file(self.resolve(args[i + 1]), None, False, base)
                    return
            if base == "wget":
                urls = [t for t in texts if "://" in t]
                for u in urls:
                    name = u.rstrip("/").rsplit("/", 1)[-1] or "index.html"
                    self.write_file(self.resolve(name), None, False, "wget")
            return
        if base in ("dos2unix", "unix2dos"):
            for a in args:
                if not a.text.startswith("-"):
                    self.modify_unknown(self.resolve(a), base)
            return
        if base == "split":
            self.opaque.append(OpaqueOp(self.clock, "dir", "split", scope=self.cwd or self.root))

    def _interpreter(self, cmd: SimpleCommand, stdin: str | None, approx_stdin: str | None) -> None:
        name = cmd.words[0].text
        base = cmd.name
        args = cmd.words[1:]
        texts = [a.text for a in args]
        text: str | None = None
        desc = base
        if texts and texts[0] in ("--version", "-V", "--help", "-h", "-v") and len(texts) == 1:
            return
        if base.startswith("python") or base in INTERPRETERS:
            if base.startswith("python") and len(texts) >= 2 and texts[0] == "-m":
                mod = texts[1]
                if mod in ("pip", "tabnanny") or (mod == "json.tool" and len(texts) <= 3):
                    return  # no workspace writes (json.tool with an outfile falls through)
                if mod == "venv":
                    if len(args) > 2:
                        p = self.resolve(args[2])
                        if p:
                            self.dirs[p] = "created"
                    return
                # pytest, cProfile, unittest, http.server, tarfile ... may write anything;
                # when a script is named, its text helps the mention check
                desc = f"python -m {mod}"
                script = next((a for a in args[2:] if a.text.endswith(".py")), None)
                node = self.paths.get(self.resolve(script)) if script else None
                body = (node.latest or node.approx_text) if node is not None else None
                text = None if body is None else body + "\n" + " ".join(texts)
                self.stats["script_runs"] += 1
                self._global_opaque(desc, text, True)
                return
            elif any(t in ("-c", "-e") for t in texts):
                i = next(i for i, t in enumerate(texts) if t in ("-c", "-e"))
                if i + 1 < len(args):
                    text = args[i + 1].text
                    desc = f"{base} -c"
                    if args[i + 1].expand:
                        text = None
            elif not texts or texts[0] == "-":
                text = stdin if stdin is not None else approx_stdin
                desc = f"{base} <stdin>"
                if text is None and not cmd.stdin_heredoc():
                    # bare interpreter: interactive REPL
                    if not texts:
                        self.interactive = True
                    return
            else:
                script = next((a for a in args if not a.text.startswith("-")), None)
                p = self.resolve(script) if script else None
                node = self.paths.get(p) if p else None
                desc = f"{base} {script.text if script else ''}"
                if node is not None:
                    text = node.latest if node.latest is not None else node.approx_text
                if text is not None:
                    text = text + "\n" + " ".join(texts)
        else:
            p = self.resolve(cmd.words[0])
            node = self.paths.get(p) if p else None
            desc = name
            if node is not None:
                text = (node.latest if node.latest is not None else node.approx_text)
                if text is not None:
                    text = text + "\n" + " ".join(texts)
        self.stats["script_runs"] += 1
        if text is None:
            self.stats["script_runs_unknown_text"] += 1
        writes = True if text is None else bool(WRITE_HINT_RE.search(text))
        self._global_opaque(desc, text, writes)

    # ------------------------------------------------------------------ result
    def result(self) -> dict:
        e0, excluded = [], []
        for n in self.nodes:
            p = n.path
            if self.ignored(p) or p in BASE_IMAGE_NOISE:
                continue
            entry_scope = "workspace" if self.in_root(p) else "external"
            if n.origin in ("created", "suspect"):
                if n.origin == "suspect" or n.reason not in ("cp", "touch") and not n.reason.startswith("redirect"):
                    excluded.append({"path": p, "origin": n.origin, "reason": n.reason})
                continue
            if n.kind == "unknown" and self.is_dir(p):
                continue
            if p in self.dirs and not n.obs:
                continue
            best = _best_obs(n)
            if best is None:
                continue
            flags = list(dict.fromkeys(best.flags))
            completeness, content, verified, partial_kind = _finalize_obs(n, best, flags)
            exact = None
            whitespace_sensitive = _tab_sensitive(p)
            if completeness == "full":
                # tmux drops trailing whitespace and renders tabs as spaces; only a byte size or
                # hash taken before the agent's first change proves the text is byte-exact
                exact = "verified" if set(verified) & {"size", "md5", "sha1", "sha256", "sha512"} else "unverified"
                if exact == "unverified" and _tab_sensitive(p):
                    flags.append("tabs_may_be_lost")
            whitespace_sensitive = _tab_sensitive(p) or "tabs_expanded_suspected" in flags
            if n.origin == "uncertain":
                flags.append("origin_uncertain")
            if n.kind == "unknown":
                flags.append("type_unknown")
            e0.append({
                "path": p,
                "scope": entry_scope,
                "content": content,
                "completeness": completeness,
                "exact": exact,
                "whitespace_sensitive": whitespace_sensitive,
                "partial_kind": partial_kind if completeness == "partial" else None,
                "start_line": best.start_line if completeness == "partial" else None,
                "origin": n.origin,
                "origin_reason": n.reason or None,
                "confidence": best.confidence,
                "flags": flags,
                "meta": n.meta or None,
                "verified_by": verified,
                "provenance": {"turn": best.turn, "cmd": best.cmd, "command": best.command[:300],
                               "method": best.method},
                "first_change": n.first_change,
                "n_observations": len(n.obs),
            })
        e0.sort(key=lambda e: e["path"])
        e0_dirs = sorted(d for d, o in self.dirs.items() if o == "pre" and not self.ignored(d))

        final_files = []
        for p, n in sorted(self.paths.items()):
            if n.deleted or self.ignored(p) or not self.in_root(p) or p in BASE_IMAGE_NOISE:
                continue
            if n.kind == "unknown" and self.is_dir(p):
                continue
            content = n.latest
            if content is None and n.pristine:
                b = _best_obs(n)
                if b is not None and b.completeness == "full":
                    content = b.content
            lines = _count_lines(content) if content is not None else n.meta.get("lines") if n.pristine else None
            final_files.append({"path": p, "origin": n.origin, "content_known": content is not None,
                                "lines": lines})
        n_files = len(final_files)
        n_lines = sum(f["lines"] or 0 for f in final_files)
        e0_ws = [e for e in e0 if e["scope"] == "workspace"]
        e0_lines = sum(_count_lines(e["content"]) for e in e0_ws if e["content"] is not None)
        return {
            "schema_version": SCHEMA_VERSION,
            "workspace_root": self.root,
            "e0": e0,
            "e0_dirs": e0_dirs,
            "excluded_observed": excluded,
            "changes": self.changes,
            "final_workspace": {
                "files": final_files,
                "n_files": n_files,
                "n_lines": n_lines,
                "n_files_content_unknown": sum(1 for f in final_files if f["lines"] is None),
                "passes_seed_filter": n_files >= 5 and n_lines >= 100,
            },
            "e0_stats": {
                "n_files": len(e0_ws),
                "n_full": sum(1 for e in e0_ws if e["completeness"] == "full"),
                "n_partial": sum(1 for e in e0_ws if e["completeness"] == "partial"),
                "n_path_only": sum(1 for e in e0_ws if e["completeness"] == "path_only"),
                "n_lines": e0_lines,
                "n_external": len(e0) - len(e0_ws),
            },
            "stats": dict(self.stats),
            "warning_counts": dict(self.warn_counts),
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------- helpers
def glob_match(path: str, pattern: str) -> bool:
    """Shell-style match where wildcards do not cross '/'."""
    pp, qq = path.split("/"), pattern.split("/")
    return len(pp) == len(qq) and all(fnmatch.fnmatchcase(a, b) for a, b in zip(pp, qq))


def _ancestors(p: str) -> list[str]:
    out = []
    while True:
        d = posixpath.dirname(p)
        if d == p or not d:
            break
        out.append(d)
        p = d
    return out


def _expand_home(cwd: str) -> str:
    if cwd == "~":
        return "/root"
    if cwd.startswith("~/"):
        return "/root" + cwd[1:]
    return cwd


def _node_current_path(r: Replayer, n: Node) -> str:
    # The path a node was first seen at; after a rename the mention check uses the old name,
    # which is what scripts written before the rename refer to.
    return n.path


def _mentions(text: str, p: str, base: str, root: str) -> bool:
    if len(base) >= 3 and base in text:
        return True
    d = posixpath.dirname(p)
    while d and d != root and d != "/" and len(d) > len(root):
        if d in text or (posixpath.relpath(d, root) in text and len(posixpath.basename(d)) >= 3
                         and re.search(r"['\"/]" + re.escape(posixpath.relpath(d, root)) + r"['\"/]", text)):
            return True
        d = posixpath.dirname(d)
    return False


_RANK = {"full": 3, "partial": 2, "path_only": 1}


def _best_obs(n: Node) -> Obs | None:
    if not n.obs:
        return None
    best = None
    for o in n.obs:
        key = (_RANK[o.completeness], o.confidence == "high", len(o.content or ""), -o.t)
        if best is None or key > best[0]:
            best = (key, o)
    # earliest full high-confidence observation wins among fulls
    fulls = [o for o in n.obs if o.completeness == "full" and o.confidence == best[1].confidence]
    if best[1].completeness == "full" and fulls:
        return min(fulls, key=lambda o: o.t)
    return best[1]


def _finalize_obs(n: Node, best: Obs, flags: list[str]) -> tuple[str, str | None, list[str], str | None]:
    """Settle completeness of the chosen observation using size/line/hash metadata."""
    completeness, content, kind = best.completeness, best.content, best.partial_kind
    if content is None:
        return completeness, None, [], kind
    cands = [content] + [a for a in best.alternatives if not a.startswith("\x00")]
    if completeness == "full":
        if best.alternatives:
            good = [c for c in dict.fromkeys(cands) if _verify(c, n.meta) == (_verify(c, n.meta)[0], [])
                    and _verify(c, n.meta)[0]]
            if len(good) == 1:
                flags.append("wrap_resolved_by_meta")
                return "full", good[0], _verify(good[0], n.meta)[0], None
            return "partial", content, [], "lossy"
        verified, bad = _verify(content, n.meta)
        if bad:
            flags.append("meta_mismatch:" + ",".join(bad))
            if "size" in bad and "lines" not in bad and _tab_expansion_consistent(content, n.meta["size"]):
                # tmux rendered tabs as spaces; the text is complete but whitespace-damaged
                flags.append("tabs_expanded_suspected")
                return "full", content, [v for v in verified if v == "lines"], None
            return "partial", content, verified, "lossy"
        highs = {o.content for o in n.obs if o.completeness == "full" and o.confidence == best.confidence
                 and not o.alternatives}
        if len(highs) > 1:
            flags.append("conflicting_observations")
            if not verified:
                return "partial", content, [], "lossy"
        return "full", content, verified, None
    # a prefix that already has the file's full size is the whole file
    if completeness == "partial" and kind in ("prefix", "range") and (best.start_line or 1) == 1 \
            and not best.flags.count("output_truncated"):
        for c in cands:
            verified, bad = _verify(c, n.meta)
            if verified and not bad and ("size" in verified or any(h in verified for h in ("md5", "sha1", "sha256"))):
                flags.append("prefix_is_whole_file")
                return "full", c, verified, None
    return completeness, content, [], kind


TAB_SENSITIVE_NAMES = frozenset({"Makefile", "makefile", "GNUmakefile", ".gitattributes", ".gitmodules"})
TAB_SENSITIVE_EXT = (".mk", ".tsv", ".tab")


def _tab_sensitive(p: str) -> bool:
    """Files where tabs carry meaning (recipes, column separators)."""
    b = posixpath.basename(p)
    return b in TAB_SENSITIVE_NAMES or b.startswith("Makefile.") or b.endswith(TAB_SENSITIVE_EXT)


def _tab_expansion_consistent(content: str, size: int) -> bool:
    """Could replacing space runs that end on 8-column tab stops with tabs shrink the text to `size` bytes?"""
    delta = len(content.encode("utf-8", "surrogateescape")) - size
    if delta <= 0:
        return False
    room = 0
    for line in content.split("\n"):
        col = run = 0
        for ch in line:
            col += 1
            if ch == " ":
                run += 1
                if col % 8 == 0 and run >= 2:
                    room += run - 1  # this run could have been one tab
                    run = 0
            else:
                run = 0
        if room >= delta:
            return True
    return room >= delta


def _count_lines(s: str | None) -> int:
    if not s:
        return 0
    return s.count("\n") + (0 if s.endswith("\n") else 1)


def _verify(content: str, meta: dict) -> tuple[list[str], list[str]]:
    ok, bad = [], []
    b = content.encode("utf-8", "surrogateescape")
    if "size" in meta:
        (ok if meta["size"] == len(b) else bad).append("size")
    if "lines" in meta:
        (ok if meta["lines"] == content.count("\n") else bad).append("lines")
    for alg in ("md5", "sha1", "sha256", "sha512"):
        if alg in meta:
            (ok if getattr(hashlib, alg)(b).hexdigest() == meta[alg] else bad).append(alg)
    return ok, bad


INSTR_PATH_RE = re.compile(r"(?<![\w/])(/app(?:/[\w.\-]+)+)")


def instruction_paths(first_message: str) -> list[str]:
    """Absolute /app paths named in the task text of the Terminus-2 system prompt."""
    i = first_message.find("Task Description:")
    j = first_message.find("Current terminal state:")
    text = first_message[i if i >= 0 else 0: j if j > i else len(first_message)]
    out = []
    for m in INSTR_PATH_RE.finditer(text):
        p = norm(m.group(1).rstrip("."))
        if p not in out:
            out.append(p)
    return out


def replay_conversation(conversations: list[dict]) -> dict:
    first = conversations[0]["content"] if conversations else ""
    prompt, cwd = initial_prompt(first)
    root = _expand_home(cwd) if cwd else "/app"
    r = Replayer(prompt, root)
    r.run(conversations)
    out = r.result()
    # Paths the task text promises but the trajectory showed absent before the agent changed
    # anything: a sign the trial ran in some other task's container.
    named = instruction_paths(first)
    fc = r.first_change_clock
    out["instruction_paths"] = named
    made = {c["path"] for c in r.changes if c["op"] in ("create", "overwrite", "append", "mkdir", "copy", "move",
                                                         "extract", "touch", "link")}

    seen_later = {n.path for n in r.nodes} | set(r.dirs) | set(r.paths)

    def produced(p: str) -> bool:
        # outputs the task asks for are absent at first; once anything shows up there
        # (made by a transparent op or by a script) the path was an output, not a missing input
        pre = p.rstrip("/") + "/"
        return any(m == p or m.startswith(pre) for m in made | seen_later)

    out["instruction_paths_missing"] = [p for p in named if p in r.absent and (fc is None or r.absent[p] < fc)
                                        and not produced(p)]
    if prompt is None:
        out["warnings"].insert(0, {"turn": -1, "cmd": -1, "code": "no_initial_prompt", "detail": ""})
    return out


def replay_row(row: dict) -> dict:
    """Replay one corpus row; keeps identifying columns."""
    try:
        rec = replay_conversation(list(row["conversations"]))
        rec["error"] = None
    except Exception as e:  # never kill a batch on one bad row
        rec = {"schema_version": SCHEMA_VERSION, "e0": [], "error": f"{type(e).__name__}: {e}"}
    for k in ("trial_name", "task", "run_id", "episode", "model", "agent"):
        if k in row:
            rec[k] = row[k]
    return rec
