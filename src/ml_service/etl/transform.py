"""Transform: clean, validate and split the raw rows. Pure functions, no I/O or logging.

Order matters (see transform()): text is cleaned before duplicates are looked for, duplicates are
removed before the leakage check, and the train/val split happens last, so a duplicate can never
end up on both sides of the split.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import cast

import ftfy
from sklearn.model_selection import train_test_split

from ml_service.db.models import Split
from ml_service.etl.errors import EtlError
from ml_service.etl.extract import RawDataset, RawRows


@dataclass(frozen=True)
class Row:
    text: str
    label_id: int
    split: Split


@dataclass(frozen=True)
class CleanDataset:
    label_names: dict[int, str]  # normalized, id -> name
    rows: list[Row]


@dataclass(frozen=True)
class StepStats:
    step: str
    rows_in: int
    rows_out: int

    @property
    def dropped(self) -> int:
        return self.rows_in - self.rows_out


@dataclass(frozen=True)
class TransformResult:
    dataset: CleanDataset
    steps: list[StepStats]


def normalize_label(name: str) -> str:
    """lowercase snake_case: 'Refund_not_showing_up' -> 'refund_not_showing_up', 'x?' -> 'x'."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def normalize_labels(names: list[str]) -> dict[int, str]:
    normalized = {i: normalize_label(name) for i, name in enumerate(names)}
    if len(set(normalized.values())) != len(normalized):
        raise EtlError("Label normalization produced duplicate names")
    return normalized


# ftfy repairs mojibake and HTML entities, strips control/zero-width characters and applies NFKC
# (folds compatibility characters such as full-width letters); no stemming or stop-word removal,
# because the transformer's own tokenizer needs the raw words ("not" and "my" carry intent)
_FTFY_CONFIG = ftfy.TextFixerConfig(normalization="NFKC")


def clean_text(text: str) -> str:
    """Fix encoding and Unicode with ftfy, lowercase, collapse whitespace. Punctuation stays:
    '?' and '!' carry intent signal."""
    return " ".join(ftfy.fix_text(text, _FTFY_CONFIG).lower().split())


def drop_duplicates_and_conflicts(rows: RawRows) -> tuple[RawRows, int]:
    """Keep the first of exact duplicates; drop every row of a text that has conflicting labels.

    Returns (kept rows in original order, exact duplicates dropped); the conflict drops are the
    remaining difference, which the caller reports as its own step.
    """
    labels_by_text: dict[str, set[int]] = defaultdict(set)
    for text, label in rows:
        labels_by_text[text].add(label)
    kept: RawRows = []
    seen: set[str] = set()
    duplicates = 0
    for text, label in rows:
        if len(labels_by_text[text]) > 1:
            continue
        if text in seen:
            duplicates += 1
        else:
            seen.add(text)
            kept.append((text, label))
    return kept, duplicates


def stratified_split(rows: RawRows, val_fraction: float, seed: int) -> tuple[RawRows, RawRows]:
    """Hold out ~val_fraction of every class; deterministic for a given seed and sklearn version.

    sklearn raises ValueError if a class has fewer than 2 rows; with banking77 the smallest class
    has 28, so that would mean the data is broken and the run should stop.
    """
    train, val = train_test_split(
        rows,
        test_size=val_fraction,
        stratify=[label for _, label in rows],
        random_state=seed,
    )
    # sklearn's stubs type the result as Any/ndarray; a list input gives lists back
    return cast(RawRows, train), cast(RawRows, val)


def transform(raw: RawDataset, *, val_fraction: float, seed: int) -> TransformResult:
    steps: list[StepStats] = []
    names = normalize_labels(raw.label_names)

    splits: dict[str, RawRows] = {}
    for split, raw_rows in (("train", raw.train), ("test", raw.test)):
        cleaned = [(clean_text(text), label) for text, label in raw_rows]
        non_empty = [(text, label) for text, label in cleaned if text]
        steps.append(StepStats(f"{split}: drop empty", len(cleaned), len(non_empty)))
        kept, duplicates = drop_duplicates_and_conflicts(non_empty)
        steps.append(
            StepStats(f"{split}: drop duplicates", len(non_empty), len(non_empty) - duplicates)
        )
        steps.append(
            StepStats(f"{split}: drop conflicting labels", len(non_empty) - duplicates, len(kept))
        )
        splits[split] = kept

    # the test split is the official benchmark, so overlap is resolved by shrinking train
    test_texts = {text for text, _ in splits["test"]}
    train_clean = [row for row in splits["train"] if row[0] not in test_texts]
    steps.append(StepStats("train: drop rows also in test", len(splits["train"]), len(train_clean)))

    train, val = stratified_split(train_clean, val_fraction, seed)
    steps.append(StepStats("train: split off validation", len(train_clean), len(train)))

    rows = [
        Row(text, label, split)
        for split, split_rows in (
            (Split.TRAIN, train),
            (Split.VAL, val),
            (Split.TEST, splits["test"]),
        )
        for text, label in split_rows
    ]
    return TransformResult(CleanDataset(names, rows), steps)


def class_counts(rows: list[Row], split: Split) -> Counter[int]:
    return Counter(row.label_id for row in rows if row.split == split)


def imbalance_ratio(counts: Counter[int]) -> float:
    """Largest class size over smallest; 1.0 = perfectly balanced."""
    return max(counts.values()) / min(counts.values())
