"""Deterministic dataset version: a SHA-256 over the canonical form of the cleaned data."""

import hashlib
import json

from ml_service.etl.transform import CleanDataset

SHORT_HASH_LENGTH = 12
# bump when the canonical serialization below changes: old and new hashes then never compare equal
# by accident, and the version column of every hashed dataset says which rules produced it
HASH_FORMAT_VERSION = 1


def short_hash(version_hash: str) -> str:
    """The prefix used in log lines and messages; the full hash stays in the database."""
    return version_hash[:SHORT_HASH_LENGTH]


def compute_version_hash(dataset: CleanDataset) -> str:
    """Identical cleaned data -> identical hash, regardless of row order or machine.

    Canonical form (UTF-8, one JSON value per line): a header {"format": N, "labels": sorted
    [id, name] pairs}, then one [split, label_id, text] line per row, sorted. The cleaned rows
    are hashed, not the raw download, so the version describes exactly what training will read.
    """
    header = {"format": HASH_FORMAT_VERSION, "labels": sorted(dataset.label_names.items())}
    body = sorted((row.split.value, row.label_id, row.text) for row in dataset.rows)
    lines = [json.dumps(header, separators=(",", ":"))]
    lines += (json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in body)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
