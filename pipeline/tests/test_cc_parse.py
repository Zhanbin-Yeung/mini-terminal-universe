"""Checks for pipeline.cc.executor.parse_json_answer, the final-answer parser of the Claude Code stages.

    uv run --no-project --with pytest python -m pytest pipeline/tests/test_cc_parse.py      (standard library otherwise)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.cc.executor import parse_json_answer  # noqa: E402

CASES = [
    # (final text, expected object or None)
    ('{"label": "sufficient"}', {"label": "sufficient"}),
    ('```json\n{"label": "insufficient"}\n```', {"label": "insufficient"}),
    ('Done.\n\n```json\n{"label": "sufficient", "present": ["a {b}"]}\n```', {"label": "sufficient", "present": ["a {b}"]}),
    # prose braces before a fenced answer: the first-"{" span fails, the fenced fallback reads it (judge 0786__iseC2EF)
    ('Constraints B in {2.5.0,3.0.0}, C in {1.5.0,1.9.0}.\n\n```json\n{"label": "sufficient", "missing_critical": []}\n```',
     {"label": "sufficient", "missing_critical": []}),
    # a JSON example in the prose, then the answer (judge 7108__Svd5TJk)
    ('One file wraps readings in `{"readings": [...]}`.\n\n```json\n{"label": "sufficient"}\n```', {"label": "sufficient"}),
    # two fenced blocks: the last one that decodes is the answer
    ('```json\n{"draft": 1}\n```\nrevised:\n```json\n{"label": "insufficient"}\n```', {"label": "insufficient"}),
    ('```json\n{"label": "sufficient"}\n```\n```json\n{broken\n```', {"label": "sufficient"}),
    ("", None),
    ("I could not finish.", None),
    ('```json\n{"label": \n```', None),
]


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", CASES, ids=[repr(t[:40]) for t, _ in CASES])


def test_parse_json_answer(case):
    text, want = case
    got, err = parse_json_answer(text)
    assert got == want
    assert (want is None) == (err is not None), err
