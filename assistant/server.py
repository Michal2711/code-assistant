"""The page and its API: python -m assistant.server"""
import json
import logging
import os
import threading
import time
from collections.abc import Iterator

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

from assistant.agent import Agent, Answer
from assistant.config import DATA, LIMITS, MODEL, REPOSITORIES, ROOT, SEARCH
from assistant.index import INDEX, build, load
from assistant.limits import LimitReached, Usage

PORT = 8200
log = logging.getLogger("uvicorn.error")


class Turn(BaseModel):
    question: str
    answer: str


class Question(BaseModel):
    text: str
    earlier: list[Turn] = Field(default=[], max_length=20)


def create_app(agent: Agent, usage: Usage) -> FastAPI:
    app = FastAPI(title="Code assistant", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(ROOT / "frontend" / "index.html")

    @app.get("/health")
    def health() -> dict[str, list[str]]:
        return {"repositories": list(agent.library.commits)}

    @app.post("/ask")
    def ask(question: Question, request: Request) -> StreamingResponse:
        text = question.text.strip()
        if not text or len(text) > usage.limits.question_length:
            raise HTTPException(400, f"Pytanie może mieć od 1 do {usage.limits.question_length} znaków.")
        try:
            month = usage.start(request.client.host if request.client else "")
        except LimitReached as reached:
            raise HTTPException(429, str(reached)) from None

        def events() -> Iterator[str]:
            answer = Answer()
            try:
                for event in agent.ask(text, answer, [(turn.question, turn.answer) for turn in question.earlier]):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                usage.finish(month, answer.dollars)
            except Exception:
                # The reserved amount stays, as the cost is not known.
                log.exception("Answering failed")
                yield f"data: {json.dumps({'type': 'error'})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


def keep_fresh(agent: Agent) -> None:
    """Downloads new code from time to time. After a failure the old index stays in use."""
    while True:
        time.sleep(SEARCH.refresh * 3600)
        try:
            build()
            agent.library = load()
        except Exception:
            log.exception("Updating the index failed")


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Put your key in the .env file: OPENAI_API_KEY=...")
    if not INDEX.exists():
        build()
    agent = Agent(OpenAI(timeout=60), load(), MODEL, SEARCH.results, REPOSITORIES.projects)
    threading.Thread(target=keep_fresh, args=[agent], daemon=True).start()
    # In the container only the server's own Caddy can connect, and it gives the real address of the visitor.
    is_container = os.environ.get("IN_CONTAINER") == "1"
    uvicorn.run(create_app(agent, Usage(DATA / "usage.db", LIMITS)), port=PORT,
                host="0.0.0.0" if is_container else "127.0.0.1", forwarded_allow_ips="*" if is_container else None)


if __name__ == "__main__":
    main()
