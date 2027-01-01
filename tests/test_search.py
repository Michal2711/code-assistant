from assistant.search import is_imports, words
from tests.fake import library


def test_names_are_found_whole_and_in_parts() -> None:
    assert words("gradient_penalty WGANTrainer") == ["gradient_penalty", "gradient", "penalty", "wgantrainer", "wgan", "trainer"]


def test_exact_name_wins() -> None:
    search = library().search
    assert search.find("something", ["gradient_penalty"], mode="words") == [1]
    assert search.find("board", repo="music", mode="words") == []


def test_imports_are_recognised() -> None:
    assert is_imports("import os\nfrom a import (\n    b, c\n)\n\n# note")
    assert not is_imports("import os\nos.remove(path)")
