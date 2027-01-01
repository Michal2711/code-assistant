"""A model that gives prepared replies, so tests need no key."""
from types import SimpleNamespace
from typing import Any

import numpy as np

from assistant.chunks import Chunk
from assistant.config import Model
from assistant.index import Library
from assistant.search import CodeSearch

MODEL = Model("fake", "low", 100, input_price=1, cached_price=0.1, output_price=2)
CHUNKS = [
    Chunk("games", "src/search.py", "alphabeta", "def alphabeta(board):\n    return best_move", 10, 11),
    Chunk("music", "a b/gan.py", "gradient_penalty", "def gradient_penalty(disc):\n    return loss", 1, 2),
]


def library() -> Library:
    search = CodeSearch(CHUNKS, np.eye(2, dtype=np.float32), lambda texts: np.zeros((len(texts), 2), dtype=np.float32))
    return Library(search, {"games": "abc", "music": "def"})


def say(text: str) -> list[Any]:
    return [SimpleNamespace(type="response.output_text.delta", delta=text), _completed([])]


def search(query: str, *names: str) -> list[Any]:
    arguments = f'{{"query": "{query}", "names": {list(names)}, "repo": null}}'.replace("'", '"')
    return _call("search_code", arguments)


def open_file(source: int) -> list[Any]:
    return _call("open_file", f'{{"source": {source}}}')


def _call(name: str, arguments: str) -> list[Any]:
    return [_completed([SimpleNamespace(type="function_call", call_id="1", name=name, arguments=arguments)])]


def _completed(output: list[Any]) -> Any:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100, input_tokens_details=SimpleNamespace(cached_tokens=500))
    return SimpleNamespace(type="response.completed", response=SimpleNamespace(output=output, usage=usage))


class Client:
    def __init__(self, *replies: list[Any]) -> None:
        self.replies, self.requests = list(replies), []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **request: Any) -> Any:
        self.requests.append({**request, "input": list(request["input"])})
        return iter(self.replies.pop(0))
