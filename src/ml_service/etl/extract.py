"""Extract: download the pinned dataset revision from the Hugging Face Hub."""

import json
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from ml_service.config import EtlSettings
from ml_service.etl.errors import EtlError

logger = getLogger(__name__)

# (text, label id) as published, before any cleaning
RawRows = list[tuple[str, int]]


@dataclass(frozen=True)
class RawDataset:
    label_names: list[str]  # index = label id
    train: RawRows
    test: RawRows


def extract_dataset(settings: EtlSettings) -> RawDataset:
    """Fetch both parquet files at the pinned revision (the Hub client caches them locally)."""
    train, train_labels = _read_split(settings, "train")
    test, test_labels = _read_split(settings, "test")
    if train_labels != test_labels:
        raise EtlError("train and test parquet files disagree on the label names")
    for split, rows in (("train", train), ("test", test)):
        _check_label_ids(split, rows, len(train_labels))
    return RawDataset(train_labels, train, test)


def _read_split(settings: EtlSettings, split: str) -> tuple[RawRows, list[str]]:
    path = hf_hub_download(
        repo_id=settings.dataset_name,
        filename=f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=settings.dataset_revision,
    )
    logger.info("Reading %s split from %s", split, path)
    table = pq.read_table(Path(path))
    texts = table.column("text").to_pylist()
    labels = table.column("label").to_pylist()
    # a null text is kept as "" so the transform drops it and counts it
    rows = [(text or "", label) for text, label in zip(texts, labels, strict=True)]
    return rows, _label_names(table.schema.metadata or {})


def _label_names(schema_metadata: dict[bytes, bytes]) -> list[str]:
    """ClassLabel names that the datasets library embeds in the parquet footer."""
    try:
        info = json.loads(schema_metadata[b"huggingface"])
        names = info["info"]["features"]["label"]["names"]
    except (KeyError, TypeError, ValueError) as exc:
        raise EtlError(
            f"Cannot read the label names from the parquet metadata: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise EtlError("The label names in the parquet metadata are not a list of strings")
    return names


def _check_label_ids(split: str, rows: RawRows, label_count: int) -> None:
    # caught here with a clear message, instead of as a foreign-key error during the load
    bad = sorted({label for _, label in rows if not 0 <= label < label_count})
    if bad:
        raise EtlError(f"{split} split has label ids {bad} outside 0..{label_count - 1}")
