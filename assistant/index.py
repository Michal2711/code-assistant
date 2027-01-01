"""Downloads the repositories and prepares them for searching: python -m assistant.index"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from assistant import embeddings, repositories
from assistant.chunks import Chunk, cut
from assistant.config import DATA, REPOSITORIES, SEARCH
from assistant.search import CodeSearch, described

INDEX = DATA / "index.npz"


@dataclass(frozen=True)
class Library:
    search: CodeSearch
    commits: dict[str, str]

    def link(self, chunk: Chunk) -> str:
        return repositories.link(chunk.repo, self.commits[chunk.repo], chunk.path, chunk.start, chunk.end)


def build() -> None:
    chunks: list[Chunk] = []
    commits: dict[str, str] = {}
    for repo in REPOSITORIES.projects:
        try:
            folder, commits[repo] = repositories.update(repo)
        except repositories.NotPublic:
            print(f"{repo}: SKIPPED, it is private or has another name")
            continue
        before = len(chunks)
        for path, text in repositories.files(folder):
            chunks += cut(repo, path, text)
        print(f"{repo}: {len(chunks) - before} chunks")
    vectors = embeddings.get(SEARCH.embeddings)([described(chunk) for chunk in chunks])
    content = {"embeddings": SEARCH.embeddings, "commits": commits, "chunks": [asdict(chunk) for chunk in chunks]}
    # Replaced in one step, so a broken update leaves the previous index.
    new = INDEX.with_suffix(".new.npz")
    np.savez(new, vectors=vectors, content=json.dumps(content))
    os.replace(new, INDEX)
    print(f"Ready: {len(chunks)} chunks from {len(commits)} repositories")


def load() -> Library:
    if not INDEX.exists():
        raise SystemExit("There is no index yet. Run: python -m assistant.index")
    with np.load(INDEX) as saved:
        vectors, content = saved["vectors"], json.loads(str(saved["content"]))
    if content["embeddings"] != SEARCH.embeddings:
        raise SystemExit("The embeddings in config.toml have changed. Run: python -m assistant.index")
    chunks = [Chunk(**chunk) for chunk in content["chunks"]]
    return Library(CodeSearch(chunks, vectors, embeddings.get(SEARCH.embeddings)), content["commits"])


if __name__ == "__main__":
    build()
