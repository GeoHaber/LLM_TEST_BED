"""A compared model that only reasoned gave no answer, and is shown and judged that way.

Four copies served `reasoning_content` as the reply (compare, compare-stream,
/chat) and as the judge's text, where extract_judge_scores could read an
"overall: 8/10" out of half-finished reasoning. All go through
zen_core_libs.llm.reply_text.answer_text now.
"""

from __future__ import annotations

import ast
from pathlib import Path

import comparator_backend as cb

THOUGHT = {"role": "assistant", "content": "", "reasoning_content": "overall: 8/10 ... wait"}


def test_reasoning_only_reply_is_labelled_not_served():
    assert cb._response_text(THOUGHT, "t") == cb.NO_ANSWER_LABEL
    assert cb._response_text({"content": " 42 "}, "t") == "42"
    assert cb._response_text({"content": ""}, "t") == ""


def test_a_judge_that_only_reasoned_yields_no_score():
    raw = cb.answer_text(THOUGHT, where="judge")
    assert raw == ""
    assert cb.extract_judge_scores(raw).get("overall", 0) == 0


def test_reasoning_content_is_read_only_by_the_one_helper():
    root = Path(cb.__file__).resolve().parent
    files = [Path(cb.__file__)]
    comp_dir = root / "comparator"
    if comp_dir.is_dir():
        files.extend(sorted(comp_dir.glob("*.py")))
    readers = set()
    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    if isinstance(node, ast.Constant) and node.value == "reasoning_content":
                        readers.add(fn.name)
    assert readers == {"_response_text"}, readers
