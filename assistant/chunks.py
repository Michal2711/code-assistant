"""Cuts files into whole functions, classes and sections."""
import ast
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

MAX_LINES = 60
MIN_LINES = 3
JOINED_LINES = 40

Block = tuple[int, int, str]
"""First line, last line and name. Lines are counted from 1."""


@dataclass(frozen=True)
class Chunk:
    repo: str
    path: str
    name: str
    text: str
    start: int | None
    """None in notebooks, where GitHub has no links to lines."""
    end: int | None


def _windows(lines: list[str], start: int, end: int, name: str) -> Iterator[Block]:
    """Cuts what is too long, at an empty line when there is one."""
    while end - start + 1 > MAX_LINES:
        last = start + MAX_LINES - 1
        cut = next((n for n in range(last, start + MAX_LINES // 2, -1) if not lines[n - 1].strip()), last)
        yield start, cut, name
        start = cut + 1
    yield start, end, name


def _is_filled(lines: list[str], start: int, end: int, least: int = 1) -> bool:
    return sum(bool(line.strip()) for line in lines[start - 1:end]) >= least


def _joined(blocks: Iterator[Block]) -> Iterator[Block]:
    """Puts short neighbouring methods together, as one alone says little."""
    waiting = next(blocks)
    for start, end, name in blocks:
        if end - waiting[0] < JOINED_LINES:
            waiting = waiting[0], end, f"{waiting[2]}, {name.split('.')[-1]}"
        else:
            yield waiting
            waiting = start, end, name
    yield waiting


def _python(body: list[ast.stmt], lines: list[str], start: int, end: int, parent: str = "") -> Iterator[Block]:
    for node in body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        if _is_filled(lines, start, first - 1, MIN_LINES):
            yield start, first - 1, parent
            start = first
        last = node.end_lineno or node.lineno
        name = f"{parent}.{node.name}" if parent else node.name
        if isinstance(node, ast.ClassDef) and last - start >= MAX_LINES:
            yield from _joined(_python(node.body, lines, start, last, name))
        else:
            yield start, last, name
        start = last + 1
    if start <= end:
        yield start, end, parent


_DECLARATION = re.compile(
    r"^(?:export )?(?:default )?(?:async )?(?:abstract )?(?:function|class|interface|type|enum|const|let)\s+(\w+)")
_COMMENT = re.compile(r"^\s*(?://|/\*|\*)")


def _typescript(lines: list[str]) -> Iterator[Block]:
    start, name = 1, ""
    for number, line in enumerate(lines, 1):
        found = _DECLARATION.match(line)
        if not found:
            continue
        first = number
        while first > start and _COMMENT.match(lines[first - 2]):
            first -= 1
        # Short constants stay together.
        if _is_filled(lines, start, first - 1, 8):
            yield start, first - 1, name
            start, name = first, ""
        name = name if name and number - start < 8 else found[1]
    yield start, len(lines), name


def _markdown(lines: list[str]) -> Iterator[Block]:
    start, name, is_code = 1, "", False
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            is_code = not is_code
        if is_code or not re.match(r"#{1,4} ", line):
            continue
        if _is_filled(lines, start, number - 1, MIN_LINES):
            yield start, number - 1, name
            start = number
        name = line.lstrip("# ").strip()
    yield start, len(lines), name


def _blocks(path: str, lines: list[str]) -> Iterator[Block]:
    suffix = PurePosixPath(path).suffix
    if suffix == ".py":
        try:
            body = ast.parse("\n".join(lines)).body
        except (SyntaxError, ValueError):
            return iter([(1, len(lines), "")])
        return _python(body, lines, 1, len(lines))
    if suffix in {".ts", ".tsx", ".js"}:
        return _typescript(lines)
    if suffix == ".md":
        return _markdown(lines)
    return iter([(1, len(lines), "")])


def _notebook(repo: str, path: str, text: str) -> Iterator[Chunk]:
    for number, cell in enumerate(json.loads(text)["cells"], 1):
        lines = "".join(cell["source"]).split("\n")
        for start, end, _ in _windows(lines, 1, len(lines), ""):
            if _is_filled(lines, start, end):
                yield Chunk(repo, path, f"komórka {number}", "\n".join(lines[start - 1:end]), None, None)


def cut(repo: str, path: str, text: str) -> list[Chunk]:
    if path.endswith(".ipynb"):
        return list(_notebook(repo, path, text))
    lines = text.split("\n")
    chunks = []
    for block in _blocks(path, lines):
        for first, last, name in _windows(lines, *block):
            filled = [number for number in range(first, last + 1) if lines[number - 1].strip()]
            if filled:
                first, last = filled[0], filled[-1]
                chunks.append(Chunk(repo, path, name, "\n".join(lines[first - 1:last]), first, last))
    return chunks
