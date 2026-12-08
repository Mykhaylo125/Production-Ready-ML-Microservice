from collections import Counter

import pytest

from ml_service.db.models import Split
from ml_service.etl import versioning
from ml_service.etl.errors import EtlError
from ml_service.etl.extract import RawDataset
from ml_service.etl.transform import (
    CleanDataset,
    Row,
    class_counts,
    clean_text,
    drop_duplicates_and_conflicts,
    imbalance_ratio,
    normalize_label,
    normalize_labels,
    stratified_split,
    transform_dataset,
)
from ml_service.etl.versioning import compute_version_hash, short_hash


def test_label_normalization_fixes_the_two_inconsistent_banking77_names():
    assert normalize_label("Refund_not_showing_up") == "refund_not_showing_up"
    assert normalize_label("reverted_card_payment?") == "reverted_card_payment"
    assert normalize_label("card_arrival") == "card_arrival"


def test_label_normalization_refuses_to_merge_two_labels():
    with pytest.raises(EtlError, match="duplicate"):
        normalize_labels(["Top_up", "top_up?"])


def test_clean_text_fixes_encoding_unicode_and_whitespace():
    # full-width "hello" (U+FF28...) folds under NFKC; mojibake and HTML entities are repaired
    full_width_hello = "\uff28\uff45\uff4c\uff4c\uff4f"
    assert clean_text(f"  {full_width_hello}\tWORLD \n again ") == "hello world again"
    assert clean_text("Caf\u00c3\u00a9 &amp; \u201cquoted\u201d\x07") == 'caf\u00e9 & "quoted"'
    assert clean_text("Why was I charged twice?") == "why was i charged twice?"


def test_clean_text_removes_zero_width_characters_that_would_split_identical_texts():
    # ftfy keeps these and str.split() ignores them: without this step "refund" and "refund" with a
    # hidden joiner would be two different rows that look the same
    zero_width = "\u200b\u200c\u200d\u2060\ufeff"
    assert clean_text(f"re{zero_width}fund{zero_width} my card") == "refund my card"


def test_duplicates_are_collapsed_and_conflicting_labels_are_dropped_entirely():
    result = drop_duplicates_and_conflicts([("a", 1), ("a", 1), ("b", 1), ("b", 2), ("c", 3)])
    assert result.kept == [("a", 1), ("c", 3)]
    assert result.duplicates == 1
    assert result.conflicts == 2  # both "b" rows, whichever label is "right"


def _raw(train, test, names=("one", "two")):
    return RawDataset(list(names), train, test)


def _balanced_train(prefix: str = "train", per_class: int = 10):
    return [(f"{prefix} a {i}", 0) for i in range(per_class)] + [
        (f"{prefix} b {i}", 1) for i in range(per_class)
    ]


def test_transform_removes_train_rows_that_also_appear_in_test_and_counts_every_step():
    # 20 clean rows + 1 duplicate, 1 empty, 1 leaking row that also sits in test
    train = [*_balanced_train(), ("train a 0 ", 0), ("", 1), ("Leaks", 0)]
    raw = _raw(train=train, test=[("LEAKS", 0), ("fresh", 1)])
    result = transform_dataset(raw, val_fraction=0.5, seed=1)
    stats = {step.step: (step.rows_in, step.rows_out) for step in result.steps}

    assert stats["train: drop empty"] == (23, 22)
    assert stats["train: drop duplicates"] == (22, 21)
    assert stats["train: drop rows also in test"] == (21, 20)
    texts_by_split = {
        split: {row.text for row in result.dataset.rows if row.split == split} for split in Split
    }
    assert texts_by_split[Split.TEST] == {"leaks", "fresh"}
    assert (
        not (texts_by_split[Split.TRAIN] | texts_by_split[Split.VAL]) & texts_by_split[Split.TEST]
    )


def test_transform_counts_conflicting_labels_and_test_duplicates_per_split():
    raw = _raw(
        train=[*_balanced_train(), ("clash", 0), ("clash", 1)],
        test=[("t one", 0), ("t one", 0), ("t two", 1)],
    )
    stats = {
        s.step: (s.rows_in, s.rows_out)
        for s in transform_dataset(raw, val_fraction=0.5, seed=1).steps
    }

    assert stats["train: drop conflicting labels"] == (22, 20)
    assert stats["test: drop duplicates"] == (3, 2)


def test_transform_fails_clearly_when_a_split_is_empty_after_cleaning():
    raw = _raw(train=_balanced_train(), test=[("", 0), ("   ", 1)])
    with pytest.raises(EtlError, match=r"No rows left in split\(s\) \['test'\]"):
        transform_dataset(raw, val_fraction=0.5, seed=1)


def test_dataset_texts_are_unique_across_splits_as_the_database_requires():
    raw = _raw(
        train=[(f"t{i % 7}", i % 2) for i in range(40)] + _balanced_train("u", 20),
        test=[("t1", 0), ("t2", 1), ("x", 0)],
    )
    rows = transform_dataset(raw, val_fraction=0.25, seed=3).dataset.rows
    assert len({r.text for r in rows}) == len(rows)


def test_stratified_split_is_deterministic_and_keeps_every_class_on_both_sides():
    rows = [(f"a{i}", 0) for i in range(20)] + [(f"b{i}", 1) for i in range(5)]
    rows += [("rare0", 2), ("rare1", 2)]
    train, val = stratified_split(rows, 0.2, seed=7)

    assert (train, val) == stratified_split(rows, 0.2, seed=7)
    assert (train, val) != stratified_split(rows, 0.2, seed=8)
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == len(rows)
    assert Counter(label for _, label in val) == {0: 4, 1: 1, 2: 1}
    assert {label for _, label in train} == {0, 1, 2}


def test_stratified_split_refuses_a_class_with_a_single_row_and_says_why():
    # sklearn cannot place one row on both sides; for real data this means the input is broken
    with pytest.raises(EtlError, match=r"stratified validation set.*too few"):
        stratified_split([("only", 5), ("x", 0), ("y", 0), ("z", 0)], 0.5, seed=1)


def test_imbalance_ratio_is_largest_over_smallest_class():
    rows = [Row("a", 0, Split.TRAIN)] * 6 + [Row("b", 1, Split.TRAIN)] * 2
    assert imbalance_ratio(class_counts(rows, Split.TRAIN)) == 3.0


def _dataset(rows, names=None):
    return CleanDataset(names or {0: "a", 1: "b"}, rows)


def test_version_hash_ignores_row_order():
    rows = [Row("x", 0, Split.TRAIN), Row("y", 1, Split.TEST), Row("z", 1, Split.VAL)]
    assert compute_version_hash(_dataset(rows)) == compute_version_hash(_dataset(rows[::-1]))


def test_version_hash_changes_with_text_label_split_or_label_name():
    base = [Row("x", 0, Split.TRAIN), Row("y", 1, Split.TEST)]
    reference = compute_version_hash(_dataset(base))
    variants = [
        _dataset([Row("x2", 0, Split.TRAIN), base[1]]),
        _dataset([Row("x", 1, Split.TRAIN), base[1]]),
        _dataset([Row("x", 0, Split.VAL), base[1]]),
        _dataset(base, names={0: "a", 1: "renamed"}),
    ]
    hashes = {compute_version_hash(v) for v in variants}
    assert reference not in hashes
    assert len(hashes) == len(variants)


def test_version_hash_matches_a_pinned_digest():
    # golden value: fails if the canonical serialization changes, which would silently re-version
    # every stored dataset. If the change is intended, bump HASH_FORMAT_VERSION and update this
    rows = [Row("h\u00e9llo", 0, Split.TRAIN), Row("bye", 1, Split.TEST)]
    assert (
        compute_version_hash(_dataset(rows))
        == "56cc0c7b9aec4bee7f018a04c647a9b8d956336f5b4a4baa8e98154038102de1"
    )


def test_version_hash_changes_with_the_format_marker(monkeypatch: pytest.MonkeyPatch):
    dataset = _dataset([Row("x", 0, Split.TRAIN)])
    current = compute_version_hash(dataset)
    monkeypatch.setattr(versioning, "HASH_FORMAT_VERSION", versioning.HASH_FORMAT_VERSION + 1)
    assert compute_version_hash(dataset) != current


def test_short_hash_is_a_prefix_of_the_full_hash():
    digest = compute_version_hash(_dataset([Row("x", 0, Split.TRAIN)]))
    assert digest.startswith(short_hash(digest))
    assert len(short_hash(digest)) == 12
