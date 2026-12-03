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


# ftfy repairs mojibake and HTML entities, removes control characters and applies NFKC (folds
# compatibility characters such as full-width letters); no stemming or stop-word removal, because
# the transformer's own tokenizer needs the raw words ("not" and "my" carry intent)
_FTFY_CONFIG = ftfy.TextFixerConfig(normalization="NFKC")
# ftfy leaves zero-width characters alone, and str.split() does not treat them as whitespace, so
# "refund\u200b" and "refund" would survive as two different, visually identical texts. The joiners
# matter in some scripts and emoji, but this is an English-only dataset
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def clean_text(text: str) -> str:
    """Fix encoding and Unicode with ftfy, drop zero-width characters, lowercase, collapse
    whitespace. Punctuation stays: '?' and '!' carry intent signal."""
    fixed = _ZERO_WIDTH.sub("", ftfy.fix_text(text, _FTFY_CONFIG))
    return " ".join(fixed.lower().split())


@dataclass(frozen=True)
class DedupResult:
    kept: RawRows  # original order
    duplicates: int  # exact (text, label) repeats beyond the first
    conflicts: int  # rows dropped because their text appears with different labels


def drop_duplicates_and_conflicts(rows: RawRows) -> DedupResult:
    """Keep the first of exact duplicates; drop every row of a text that has conflicting labels."""
    labels_by_text: dict[str, set[int]] = defaultdict(set)
    for text, label in rows:
        labels_by_text[text].add(label)
    kept: RawRows = []
    seen: set[str] = set()
    duplicates = conflicts = 0
    for text, label in rows:
        if len(labels_by_text[text]) > 1:
            conflicts += 1
        elif text in seen:
            duplicates += 1
        else:
            seen.add(text)
            kept.append((text, label))
    return DedupResult(kept, duplicates, conflicts)


def stratified_split(rows: RawRows, val_fraction: float, seed: int) -> tuple[RawRows, RawRows]:
    """Hold out ~val_fraction of every class; deterministic for a given seed and sklearn version.

    sklearn needs at least 2 rows per class (banking77's smallest has 28), so a failure here means
    the input is broken and the run should stop with sklearn's reason attached.
    """
    try:
        train, val = train_test_split(
            rows,
            test_size=val_fraction,
            stratify=[label for _, label in rows],
            random_state=seed,
        )
    except ValueError as exc:
        raise EtlError(f"Cannot split off a stratified validation set: {exc}") from exc
    # sklearn's stubs type the result as Any/ndarray; a list input gives lists back
    return cast(RawRows, train), cast(RawRows, val)


def _clean_split(split: Split, raw_rows: RawRows) -> tuple[RawRows, list[StepStats]]:
    """Clean one official split and report what each step dropped."""
    cleaned = [(clean_text(text), label) for text, label in raw_rows]
    non_empty = [(text, label) for text, label in cleaned if text]
    dedup = drop_duplicates_and_conflicts(non_empty)
    after_duplicates = len(non_empty) - dedup.duplicates
    steps = [
        StepStats(f"{split.value}: drop empty", len(cleaned), len(non_empty)),
        StepStats(f"{split.value}: drop duplicates", len(non_empty), after_duplicates),
        StepStats(
            f"{split.value}: drop conflicting labels",
            after_duplicates,
            after_duplicates - dedup.conflicts,
        ),
    ]
    return dedup.kept, steps


def transform_dataset(raw: RawDataset, *, val_fraction: float, seed: int) -> TransformResult:
    names = normalize_labels(raw.label_names)
    train_clean, train_steps = _clean_split(Split.TRAIN, raw.train)
    test_clean, test_steps = _clean_split(Split.TEST, raw.test)
    steps = [*train_steps, *test_steps]

    # the test split is the official benchmark, so overlap is resolved by shrinking train
    test_texts = {text for text, _ in test_clean}
    train_unique = [row for row in train_clean if row[0] not in test_texts]
    steps.append(StepStats("train: drop rows also in test", len(train_clean), len(train_unique)))

    train, val = stratified_split(train_unique, val_fraction, seed)
    steps.append(StepStats("train: split off validation", len(train_unique), len(train)))

    rows = [
        Row(text, label, split)
        for split, split_rows in (
            (Split.TRAIN, train),
            (Split.VAL, val),
            (Split.TEST, test_clean),
        )
        for text, label in split_rows
    ]
    if empty := set(Split) - {row.split for row in rows}:
        raise EtlError(f"No rows left in split(s) {sorted(s.value for s in empty)} after cleaning")
    return TransformResult(CleanDataset(names, rows), steps)


def class_counts(rows: list[Row], split: Split) -> Counter[int]:
    return Counter(row.label_id for row in rows if row.split == split)


def imbalance_ratio(counts: Counter[int]) -> float:
    """Largest class size over smallest; 1.0 = perfectly balanced."""
    return max(counts.values()) / min(counts.values())
