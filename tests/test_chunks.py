import json
from pathlib import Path

import pytest

from assistant.chunks import MAX_LINES, cut
from assistant.repositories import link

PYTHON = '''import os
import sys
VALUE = 1

# Says hello.
def hello():
    return 1


@decorated
def other():
    return 2


class Big:
    """Long."""

    def first(self):
        return 1
''' + "        # more\n" * 70 + '''
    def second(self):
        return 2
'''


@pytest.mark.parametrize("path, text", [
    ("a.py", PYTHON),
    ("broken.py", "def (:\n" * 100),
    ("a.ts", "import a from 'a';\n\n/** Adds. */\nexport function add() {\n" + "  a();\n" * 20 + "}\n\nconst x = 1;\n"),
    ("a.md", "# One\n\ntext\ntext\n\n## Two\n\n```\n# not a heading\n```\n"),
    (str(Path(__file__)), Path(__file__).read_text(encoding="utf-8")),
])
def test_every_line_is_in_exactly_one_chunk(path: str, text: str) -> None:
    lines = text.split("\n")
    covered: list[int] = []
    for chunk in cut("repo", path, text):
        assert chunk.start and chunk.end and chunk.end - chunk.start < MAX_LINES
        assert chunk.text == "\n".join(lines[chunk.start - 1:chunk.end])
        covered += range(chunk.start, chunk.end + 1)
    assert len(covered) == len(set(covered))
    assert all(n in covered for n, line in enumerate(lines, 1) if line.strip())


def test_python_is_cut_by_functions() -> None:
    chunks = {chunk.name: chunk for chunk in cut("repo", "a.py", PYTHON)}
    assert chunks["other"].text.strip().startswith("@decorated")
    assert "def second" in chunks["Big.second"].text
    assert "def first" not in chunks["Big.second"].text


def test_short_methods_stay_together() -> None:
    methods = "".join(f"    def m{n}(self):\n        return {n}\n\n" for n in range(30))
    first = cut("repo", "a.py", f"class Big:\n{methods}")[0]
    assert first.name.startswith("Big.m0, m1, m2")
    assert first.end and first.end <= 40


def test_notebook_has_cells_without_lines() -> None:
    notebook = json.dumps({"cells": [{"source": ["a = 1\n", "b = 2"]}, {"source": []}]})
    [chunk] = cut("repo", "a.ipynb", notebook)
    assert (chunk.name, chunk.text, chunk.start) == ("komórka 1", "a = 1\nb = 2", None)


def test_link_leads_to_lines_of_a_commit() -> None:
    assert link("repo", "abc", "0. Song/a.py", 3, 9).endswith("/repo/blob/abc/0.%20Song/a.py#L3-L9")
