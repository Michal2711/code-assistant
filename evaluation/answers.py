"""Asks the real model every question and saves the answers: python -m evaluation.answers

It uses the OpenAI key and costs a few cents at most. Read the answers too: a right file does not prove a right answer.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from openai import OpenAI

from assistant.agent import CONTACT, Agent, Answer
from assistant.config import DATA, MODEL, REPOSITORIES, SEARCH
from assistant.index import load


def main() -> None:
    questions = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    agent = Agent(OpenAI(timeout=60), load(), MODEL, SEARCH.results, REPOSITORIES.projects)
    # Questions about a repository that is not available now are left out.
    commits = agent.library.commits
    questions = [q for q in questions if not q["expected"] or any(path.split("/")[0] in {"*", *commits} for path in q["expected"])]

    def check(question: dict[str, Any]) -> dict[str, Any]:
        answer = Answer()
        for _ in agent.ask(question["question"], answer):
            pass
        chunks = [answer.library.search.chunks[answer.found[number - 1]] for number in answer.cited]
        files = [f"{chunk.repo}/{chunk.path}" for chunk in chunks]
        if question["expected"]:
            is_right = any(fnmatch(file, pattern) for file in files for pattern in question["expected"])
        else:
            is_right = CONTACT in answer.text  # nothing in the code answers it
        if re.search(r"[\u0400-\u04ff]", answer.text):
            is_right = False  # the model slipped into another language
        return {"question": question["question"], "is_right": is_right, "answer": answer.text, "searches": answer.searches,
                "links": list(map(answer.library.link, chunks)), "dollars": answer.dollars}

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, questions))
    for result in results:
        print("dobrze    " if result["is_right"] else "SPRAWDŹ   ", result["question"])
    path = DATA / "answers.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(r['is_right'] for r in results)}/{len(results)}, koszt ${sum(r['dollars'] for r in results):.3f}, odpowiedzi: {path}")


if __name__ == "__main__":
    main()
