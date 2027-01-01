"""Limits of questions and spending, kept in a small SQLite file."""
import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from assistant.config import Limits

# Taken before an answer and corrected after it, so broken connections are counted too.
RESERVED_DOLLARS = 0.02


class LimitReached(Exception):
    """The message is shown to the visitor."""


class Usage:
    def __init__(self, path: Path, limits: Limits) -> None:
        self.path, self.limits = path, limits
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as database, database:
            database.execute("CREATE TABLE IF NOT EXISTS questions (day TEXT, visitor TEXT, count INTEGER, PRIMARY KEY (day, visitor))")
            database.execute("CREATE TABLE IF NOT EXISTS spending (month TEXT PRIMARY KEY, dollars REAL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def start(self, address: str) -> str:
        """Counts a question and returns the month that pays for it."""
        now = datetime.now(timezone.utc)
        day, month = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m")
        # Addresses are not stored, only their shortcuts that change every day.
        visitor = hashlib.sha256(f"{day} {address}".encode()).hexdigest()[:16]
        with closing(self._connect()) as database, database:
            database.execute("BEGIN IMMEDIATE")
            if self._spent(database, month) + RESERVED_DOLLARS > self.limits.dollars_per_month:
                raise LimitReached("Asystent wykorzystał już budżet na ten miesiąc.")
            row = database.execute("SELECT count FROM questions WHERE day = ? AND visitor = ?", (day, visitor)).fetchone()
            if row and row[0] >= self.limits.questions_per_day:
                raise LimitReached("To już wszystkie pytania na dziś. Zapraszam jutro.")
            database.execute("DELETE FROM questions WHERE day < ?", (day,))
            database.execute("INSERT INTO questions VALUES (?, ?, 1) ON CONFLICT DO UPDATE SET count = count + 1", (day, visitor))
            self._add(database, month, RESERVED_DOLLARS)
        return month

    def finish(self, month: str, dollars: float) -> None:
        with closing(self._connect()) as database, database:
            self._add(database, month, dollars - RESERVED_DOLLARS)

    def spent(self, month: str) -> float:
        with closing(self._connect()) as database:
            return self._spent(database, month)

    @staticmethod
    def _spent(database: sqlite3.Connection, month: str) -> float:
        row = database.execute("SELECT dollars FROM spending WHERE month = ?", (month,)).fetchone()
        return row[0] if row else 0.0

    @staticmethod
    def _add(database: sqlite3.Connection, month: str, dollars: float) -> None:
        database.execute("INSERT INTO spending VALUES (?, ?) ON CONFLICT DO UPDATE SET dollars = dollars + excluded.dollars", (month, dollars))
