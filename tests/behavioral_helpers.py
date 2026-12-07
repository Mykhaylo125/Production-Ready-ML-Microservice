"""Helpers for the CheckList-style behavioral tests: failure counting and input perturbations."""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MAX_SHOWN_FAILURES = 8
_LONG_WORD = re.compile(r"[A-Za-z]{5,}")

# text -> changed text, or None when the change does not apply to this text
Perturbation = Callable[[str], str | None]


@dataclass
class Failures:
    """Counts cases and keeps the failing ones, so a budget check gives a readable message."""

    name: str
    total: int = 0
    failed: list[str] = field(default_factory=list)

    def record(self, ok: bool, description: str) -> None:
        self.total += 1
        if not ok:
            self.failed.append(description)

    @property
    def rate(self) -> float:
        return len(self.failed) / self.total if self.total else 0.0

    @property
    def summary(self) -> str:
        return f"{self.name}: {len(self.failed)}/{self.total} failed ({self.rate:.0%})"

    def assert_rate_at_most(self, budget: float) -> None:
        assert self.total, f"{self.name}: no cases were run"
        # logged at INFO: run with `-o log_cli=true --log-cli-level=INFO` to see every rate
        logger.info(self.summary)
        shown = "\n  ".join(self.failed[:MAX_SHOWN_FAILURES])
        assert self.rate <= budget, f"{self.summary}, budget {budget:.0%}. Failures:\n  {shown}"


def _replace(text: str, match: re.Match[str], new_word: str) -> str:
    return text[: match.start()] + new_word + text[match.end() :]


def swap_letters(text: str) -> str | None:
    """Swap two neighbouring letters in the middle of the first long word (a typical typing slip).

    Deterministic on purpose: no random generator, so a failing case can be reproduced by eye.
    Returns None when the text has no word of 5+ letters (a swap in a short word can spell
    another real word, e.g. lost -> lots).
    """
    match = _LONG_WORD.search(text)
    if match is None:
        return None
    word = match.group()
    mid = len(word) // 2
    return _replace(text, match, word[:mid] + word[mid + 1] + word[mid] + word[mid + 2 :])


def drop_letter(text: str) -> str | None:
    """Delete one letter from the middle of the last long word (a missed key press)."""
    matches = list(_LONG_WORD.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    word = match.group()
    mid = len(word) // 2
    return _replace(text, match, word[:mid] + word[mid + 1 :])


TYPOS: tuple[Perturbation, ...] = (swap_letters, drop_letter)

FILLERS: tuple[Perturbation, ...] = (
    lambda t: f"hello, {t}",
    lambda t: f"hi there, {t}, thanks",
    lambda t: f"please, {t}. thank you!",
)

PUNCTUATION: tuple[Perturbation, ...] = (
    lambda t: f"{t}?",
    lambda t: f"{t}!!!",
    lambda t: f"{t}.",
    lambda t: f"{t} ...",
)
