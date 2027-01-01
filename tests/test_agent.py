import pytest

from assistant.agent import CONTACT, MAX_TURNS, NOT_FOUND, Agent, Answer
from tests import fake


def run(*replies: list) -> tuple[list[dict], Answer, fake.Client]:
    client, answer = fake.Client(*replies), Answer()
    return list(Agent(client, fake.library(), fake.MODEL, 8, {"games": "Chess"}).ask("Jak?", answer)), answer, client


def test_answer_has_links_only_to_found_code() -> None:
    events, answer, client = run(fake.search("penalty", "gradient_penalty"), fake.say("Tak [1], a to zmyślone [7]."))
    assert [event["type"] for event in events] == ["search", "text", "sources"]
    [source] = events[-1]["sources"]
    assert source["link"].endswith("/music/blob/def/a%20b/gan.py#L1-L2")
    assert "gradient_penalty" in client.requests[1]["input"][-1]["output"]
    assert answer.dollars == pytest.approx(2 * (500 * 1 + 500 * 0.1 + 100 * 2) / 1_000_000)


def test_number_of_turns_is_limited() -> None:
    _, _, client = run(*[fake.search("board")] * MAX_TURNS, fake.say("Nie znalazłem."))
    assert [request["tool_choice"] for request in client.requests] == ["required", "auto", "auto", "auto", "none"]


def test_found_file_can_be_opened() -> None:
    events, answer, client = run(fake.search("penalty"), fake.open_file(1), fake.open_file(9), fake.say("Tak [1]."))
    assert [event["type"] for event in events] == ["search", "open", "open", "text", "sources"]
    assert "[1] music/a b/gan.py" in client.requests[2]["input"][-1]["output"]
    assert client.requests[3]["input"][-1]["output"] == "There is no such source."
    assert len(answer.found) == 1


def test_missing_answer_offers_contact() -> None:
    events, answer, client = run(fake.search("kubernetes"), fake.say("Nu pot.\n[contact]"))
    assert answer.text == f"{NOT_FOUND['pl']}\n{CONTACT}"
    assert events[-1] == {"type": "sources", "sources": [], "contact": True}
    assert "- games: Chess" in client.requests[0]["instructions"]


def test_related_code_stays_in_the_answer() -> None:
    events, answer, _ = run(fake.search("penalty"), fake.say("Nie znalazłem, ale jest Docker [1].\n[contact]"))
    assert answer.text.startswith("Nie znalazłem, ale")
    assert events[-1]["contact"] and len(events[-1]["sources"]) == 1


def test_earlier_conversation_is_short_and_without_sources() -> None:
    client = fake.Client(fake.search("board"), fake.say("Tak."))
    agent = Agent(client, fake.library(), fake.MODEL, 8, {})
    list(agent.ask("A testy?", Answer(), [("stare", "x")] * 3 + [("Jak?", "Tak [1]." + "a" * 9000)]))
    messages = client.requests[0]["input"]
    assert len(messages) == 7
    assert messages[5]["content"].startswith("Tak.") and len(messages[5]["content"]) == 1500
