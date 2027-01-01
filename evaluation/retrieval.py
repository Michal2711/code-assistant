"""Compares the ways of searching, without asking a language model: python -m evaluation.retrieval

`query` and `names` in questions.json stand for what the model would search for.
"""
import json
from fnmatch import fnmatch
from pathlib import Path

from assistant.config import SEARCH
from assistant.index import load

MODES = {"meaning": "znaczenie", "words": "słowa", "both": "razem"}


def main() -> None:
    questions = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    library = load()
    search = library.search
    # Questions about a repository that is not available now are left out.
    questions = [q for q in questions if any(path.split("/")[0] in {"*", *library.commits} for path in q["expected"])]
    places: dict[str, list[int | None]] = {mode: [] for mode in MODES}
    print("miejsce pierwszego właściwego pliku:", ", ".join(MODES.values()))
    for question in questions:
        for mode in MODES:
            found = [search.chunks[i] for i in search.find(question["query"], question["names"], count=SEARCH.results, mode=mode)]
            files = [f"{chunk.repo}/{chunk.path}" for chunk in found]
            places[mode].append(next((place for place, file in enumerate(files, 1)
                                      if any(fnmatch(file, pattern) for pattern in question["expected"])), None))
        print("  ".join(str(places[mode][-1] or "-").rjust(2) for mode in MODES), question["question"])
    for mode, name in MODES.items():
        hits = [place for place in places[mode] if place]
        print(f"{name}: {len(hits)}/{len(questions)} w {SEARCH.results} wynikach, "
              f"{hits.count(1)} na pierwszym miejscu, MRR {sum(1 / place for place in hits) / len(questions):.2f}")


if __name__ == "__main__":
    main()
