import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from assistant.agent import Agent
from assistant.config import Limits
from assistant.limits import RESERVED_DOLLARS, Usage
from assistant.server import create_app
from tests import fake

MONTH = datetime.now(timezone.utc).strftime("%Y-%m")


def start(folder: Path, limits: Limits, *replies: list) -> tuple[TestClient, Usage]:
    usage = Usage(folder / "usage.db", limits)
    return TestClient(create_app(Agent(fake.Client(*replies), fake.library(), fake.MODEL, 8, {}), usage)), usage


def test_question_is_answered_and_paid_for(tmp_path: Path) -> None:
    page, usage = start(tmp_path, Limits(1, 1.0, 50), fake.search("board"), fake.say("Ą [1]"))
    response = page.post("/ask", json={"text": "Jak?"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert events[1] == {"type": "text", "text": "Ą [1]"}
    assert usage.spent(MONTH) == pytest.approx(0.0015)
    assert page.post("/ask", json={"text": "Jak?"}).status_code == 429


def test_monthly_budget_stops_questions(tmp_path: Path) -> None:
    page, _ = start(tmp_path, Limits(9, RESERVED_DOLLARS / 2, 50))
    assert "budżet" in page.post("/ask", json={"text": "Jak?"}).json()["detail"]


def test_failure_keeps_the_reserved_cost_and_hides_details(tmp_path: Path) -> None:
    page, usage = start(tmp_path, Limits(9, 1.0, 50))
    assert page.post("/ask", json={"text": "Jak?"}).text == 'data: {"type": "error"}\n\n'
    assert usage.spent(MONTH) == RESERVED_DOLLARS


@pytest.mark.parametrize("text", ["", "  ", "a" * 51])
def test_wrong_questions_are_free(tmp_path: Path, text: str) -> None:
    page, usage = start(tmp_path, Limits(9, 1.0, 50))
    assert page.post("/ask", json={"text": text}).status_code == 400
    assert usage.spent(MONTH) == 0
