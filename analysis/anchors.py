"""String literals of a test suite, and whether an instruction states them.

Test-anchored instruction coverage (analysis/data_side.py, `coverage`): the anchors are what a suite asserts
(Python ast over test_outputs.py: every string constant except docstrings, assert messages and f-string fragments,
and except open()/encoding mode strings), each classified as
  path    (except bare "/app") contains "/" and no whitespace, or looks like a file name (stem.ext, ext 1-5 alphanumerics);
  format  a regex (passed to a re.* call, or containing \\d \\s \\w ^...$ escapes) or a strptime/strftime format (%Y ...);
  field   identifier-like token (letters, digits, _ or -, starting with a letter or _), length >= 2;
  value   any other literal of length >= 2 (e.g. "ERROR", "1.2.3", "Total: ").
Matching (covered): path strict = the full literal occurs in the instruction, loose = strict or its basename occurs;
field occurs with non-word boundaries on both sides (case-sensitive); value occurs as a substring (case-sensitive);
format is not string-matched (a regex literal never appears in prose). Test files that are not valid Python fall
back to single-line literals found by regex (anchors_fallback).

Answer literals of a Single-WS suite (analysis/suite_checks.py, `static`): string constants of class "value", split
into lines, each stripped line of length >= 3 counted once, plus numeric constants whose decimal form has >= 3
digits (excluding bools). Paths and field names are not answer literals: a good instruction is expected to name its
paths and fields. num_in matches a number by its repr, with and without thousands separators, and for floats also
with 2 decimals, each bounded by non-digits.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict

MODES = {"/app", "/app/", "r", "w", "a", "rb", "wb", "ab", "r+", "w+", "utf-8", "utf8", "ascii", "latin-1"}
FILE_RE = re.compile(r"^[\w.\-]+\.[A-Za-z0-9]{1,5}$")
IDENT_RE = re.compile(r"^[A-Za-z_][\w\-]*$")
REGEX_HINT = re.compile(r"\\[dswDSWb.()\[\]]|^\^|\$$|\(\?|\[\^?[^\]]+\][*+?]")
TIMEFMT_RE = re.compile(r"%[YmdHMSjbBaAzZfIp]")
STR_RE = re.compile(r"""(?<![\w"'])(?:r|b|rb|br)?("[^"\n\\]*(?:\\.[^"\n\\]*)*"|'[^'\n\\]*(?:\\.[^'\n\\]*)*')""")


def classify(s: str, is_regex_arg: bool, out: dict):
    s = s.strip()
    if len(s) < 2 or s in MODES:
        return
    if is_regex_arg or TIMEFMT_RE.search(s) or (REGEX_HINT.search(s) and not FILE_RE.match(s)):
        out["format"].add(s)
    elif ("/" in s and not re.search(r"\s", s)) or FILE_RE.match(s):
        out["path"].add(s)
    elif IDENT_RE.match(s):
        out["field"].add(s)
    else:
        out["value"].add(s)


def anchors_fallback(src: str, with_msgs: bool = False) -> dict[str, set[str]]:
    """For test files that are not valid Python (generator artifacts): single-line string literals by regex,
    minus docstrings (triple quotes are not matched) and assert-message strings (text after the assert's comma)."""
    out = defaultdict(set)
    for line in src.splitlines():
        code = line.split("#", 1)[0]
        m = re.match(r"\s*assert\s+(.*?),\s*f?[\"'].*$", code)
        if m and not with_msgs:
            code = m.group(1)
        for lit in STR_RE.findall(code):
            if lit.startswith(("f'", 'f"')) and not with_msgs:
                continue
            classify(lit[1:-1], "re." in code and code.find("re.") < code.find(lit), out)
    return out


def anchors(src: str, with_msgs: bool = False) -> dict[str, set[str]]:
    """with_msgs=True is the sensitivity variant: assert-message literals (and their f-string text parts) count too."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        out = anchors_fallback(src, with_msgs)
        out["_fallback"] = {"1"}
        return out
    skip: set[int] = set()
    msg_nodes: set[int] = set()
    regex_args: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                skip.add(id(b[0].value))
        if isinstance(node, ast.Assert) and node.msg is not None:
            for n in ast.walk(node.msg):
                skip.add(id(n))
                msg_nodes.add(id(n))
        if isinstance(node, ast.JoinedStr):
            for n in ast.walk(node):
                skip.add(id(n))
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            mod = getattr(getattr(f, "value", None), "id", "")
            if name == "open" or name in ("encode", "decode"):
                for a in node.args[1:] + [k.value for k in node.keywords]:
                    skip.add(id(a))
            if mod == "re" and node.args:
                regex_args.add(id(node.args[0]))
    if with_msgs:
        skip -= msg_nodes
    out = defaultdict(set)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or id(node) in skip:
            continue
        classify(node.value, id(node) in regex_args, out)
    return out


def covered(cls: str, a: str, text: str) -> dict[str, bool]:
    if cls == "path":
        strict = a in text
        base = a.rstrip("/").rsplit("/", 1)[-1]
        return {"strict": strict, "loose": strict or (len(base) >= 2 and base in text)}
    if cls == "field":
        return {"strict": re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text) is not None}
    return {"strict": a in text}


def answer_literals(src: str) -> tuple[set[str], set[float]]:
    tree = ast.parse(src)
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                skip.add(id(b[0].value))
        if isinstance(node, ast.Assert) and node.msg is not None:
            skip |= {id(n) for n in ast.walk(node.msg)}
        if isinstance(node, ast.JoinedStr):
            skip |= {id(n) for n in ast.walk(node)}
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("open", "encode", "decode"):
                skip |= {id(a) for a in node.args[1:] + [k.value for k in node.keywords]}
    strs, nums = set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or id(node) in skip:
            continue
        v = node.value
        if isinstance(v, str):
            for line in v.splitlines() or [v]:
                s = line.strip()
                if len(s) < 3 or s in MODES:
                    continue
                cls = defaultdict(set)
                classify(s, False, cls)
                if cls["value"]:
                    strs.add(s)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if len(re.sub(r"\D", "", repr(abs(v)))) >= 3:
                nums.add(v)
    return strs, nums


def num_forms(v) -> set[str]:
    f = {repr(v), str(v)}
    if isinstance(v, int):
        f.add(f"{v:,}")
    else:
        f |= {f"{v:.2f}", f"{v:,.2f}", f"{v:g}"}
        if v == int(v):
            f |= {str(int(v)), f"{int(v):,}"}
    return f


def num_in(v, text) -> bool:
    return any(re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d])", text) for s in num_forms(v))
