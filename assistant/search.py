"""Finds code by meaning and by exact words, and joins both lists."""
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

from assistant.chunks import Chunk
from assistant.embeddings import Embed

# Usual values for BM25 and for reciprocal rank fusion.
K1, B = 1.5, 0.75
RANK_OFFSET = 60
MAX_PER_FILE = 2
IMPORTS_WEIGHT = 0.5

_WORD = re.compile(r"[^\W_]+(?:[_-][^\W_]+)*")
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[^\W\d_]+|\d+")
_IMPORT = re.compile(r"\s*(?:from .+ import|import|sys\.path|#|//|[\w, ]*\)?$)")
_STOP = frozenset("a an the is are of in and or to for it its do does how what which with by on this that from "
                  "self return def import none true false if else".split())


def words(text: str) -> list[str]:
    """Whole names and their parts: `gradient_penalty` is also `gradient` and `penalty`."""
    found = []
    for word in _WORD.findall(text):
        parts = [part.lower() for part in _PART.findall(word)]
        found += [word.lower(), *(parts if len(parts) > 1 else [])]
    return [word for word in found if word not in _STOP and len(word) > 1]


def described(chunk: Chunk) -> str:
    """The code with its place, because names of files and projects say a lot."""
    return f"{chunk.repo} {chunk.path} {chunk.name}\n{chunk.text}"


def is_imports(text: str) -> bool:
    """Lists of imports name everything and explain nothing."""
    lines = text.splitlines()
    return "import" in text and all(_IMPORT.match(line) for line in lines)


class WordSearch:
    """BM25."""

    def __init__(self, texts: Iterable[str]) -> None:
        counts = [Counter(words(text)) for text in texts]
        lengths = np.array([sum(count.values()) for count in counts], dtype=float)
        self.size = len(counts)
        self.penalty = K1 * (1 - B + B * lengths / lengths.mean())
        self.places: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for number, count in enumerate(counts):
            for word, times in count.items():
                self.places[word].append((number, times))

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.size)
        for word in set(words(query)):
            places = self.places.get(word, [])
            rarity = math.log(1 + (self.size - len(places) + 0.5) / (len(places) + 0.5))
            for number, times in places:
                scores[number] += rarity * times * (K1 + 1) / (times + self.penalty[number])
        return scores


def _by_rank(scores: np.ndarray) -> np.ndarray:
    """Points for the place on a list. Chunks without any score get none."""
    points = np.zeros(len(scores))
    order = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    points[order] = 1 / (RANK_OFFSET + 1 + np.arange(len(order)))
    return points


class CodeSearch:
    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray, embed: Embed) -> None:
        self.chunks, self.vectors, self.embed = chunks, vectors, embed
        self.word_search = WordSearch(described(chunk) for chunk in chunks)
        self.weights = np.array([IMPORTS_WEIGHT if is_imports(chunk.text) else 1.0 for chunk in chunks])

    def find(self, query: str, names: Sequence[str] = (), repo: str | None = None,
             count: int = 8, mode: str = "both") -> list[int]:
        """Numbers of the best chunks. `names` are words that should appear exactly as given."""
        points = np.zeros(len(self.chunks))
        if mode != "words":
            points += _by_rank(self.vectors @ self.embed([" ".join([query, *names])])[0])
        if mode != "meaning":
            points += _by_rank(self.word_search.scores(" ".join([query, *names])))
        points *= self.weights
        found: list[int] = []
        per_file: Counter[tuple[str, str]] = Counter()
        for number in map(int, np.argsort(-points, kind="stable")):
            chunk = self.chunks[number]
            file = (chunk.repo, chunk.path)
            if len(found) == count or points[number] == 0:
                break
            if (repo and chunk.repo != repo) or per_file[file] == MAX_PER_FILE:
                continue
            per_file[file] += 1
            found.append(number)
        return found
