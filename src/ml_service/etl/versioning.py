"""Deterministic dataset version: a SHA-256 over the canonical form of the cleaned data."""

import hashlib
import json

from ml_service.etl.transform import CleanDataset


def compute_version_hash(dataset: CleanDataset) -> str:
    """Identical cleaned data -> identical hash, regardless of row order or machine.

    Canonical form (UTF-8, one JSON array per line): a header with the sorted (id, name) label
    pairs, then one [split, label_id, text] line per row, sorted. The cleaned rows are hashed, not
    the raw download, so the version describes exactly what training will read.
    """
    header = sorted(dataset.label_names.items())
    body = sorted((row.split.value, row.label_id, row.text) for row in dataset.rows)
    lines = [json.dumps(header, separators=(",", ":"))]
    lines += (json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in body)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
