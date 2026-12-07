"""Helpers for the CheckList-style behavioral tests: failure rates and input perturbations."""

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_LONG_WORD = re.compile(r"[A-Za-z]{5,}")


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

    def assert_rate_at_most(self, budget: float) -> None:
        assert self.total, f"{self.name}: no cases were run"
        # logged at INFO: run with `-o log_cli=true --log-cli-level=INFO` to see every rate
        logger.info(
            "%s: %d/%d failed (%.0f %%)", self.name, len(self.failed), self.total, 100 * self.rate
        )
        assert self.rate <= budget, (
            f"{self.name}: {len(self.failed)}/{self.total} cases failed ({self.rate:.0%}), "
            f"budget {budget:.0%}. First failures:\n  " + "\n  ".join(self.failed[:8])
        )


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
    typo = word[:mid] + word[mid + 1] + word[mid] + word[mid + 2 :]
    return text[: match.start()] + typo + text[match.end() :]


def drop_letter(text: str) -> str | None:
    """Delete one letter from the middle of the last long word (a missed key press)."""
    matches = list(_LONG_WORD.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    word = match.group()
    mid = len(word) // 2
    return text[: match.start()] + word[:mid] + word[mid + 1 :] + text[match.end() :]


FILLERS = (
    lambda t: f"hello, {t}",
    lambda t: f"hi there, {t}, thanks",
    lambda t: f"please, {t}. thank you!",
)

PUNCTUATION = (
    lambda t: f"{t}?",
    lambda t: f"{t}!!!",
    lambda t: f"{t}.",
    lambda t: f"{t} ...",
)
