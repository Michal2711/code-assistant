"""Settings from config.toml and the key from .env."""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Repositories:
    owner: str
    skip: list[str]
    projects: dict[str, str]
    """Names and descriptions."""


@dataclass(frozen=True)
class Search:
    embeddings: str
    results: int
    refresh: float


@dataclass(frozen=True)
class Model:
    name: str
    reasoning: str
    max_output_tokens: int
    input_price: float
    cached_price: float
    output_price: float


@dataclass(frozen=True)
class Limits:
    questions_per_day: int
    dollars_per_month: float
    question_length: int


_values = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
REPOSITORIES = Repositories(**_values["repositories"])
SEARCH = Search(**_values["search"])
MODEL = Model(**_values["model"])
LIMITS = Limits(**_values["limits"])
