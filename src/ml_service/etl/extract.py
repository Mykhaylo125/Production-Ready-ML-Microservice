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


def extract(settings: EtlSettings) -> RawDataset:
    """Fetch both parquet files at the pinned revision (the Hub client caches them locally)."""
    tables = {split: _read_split(settings, split) for split in ("train", "test")}
    label_names = _label_names(tables["train"][1])
    if label_names != _label_names(tables["test"][1]):
        raise EtlError("train and test parquet files disagree on the label names")
    return RawDataset(label_names, tables["train"][0], tables["test"][0])


def _read_split(settings: EtlSettings, split: str) -> tuple[RawRows, dict[bytes, bytes]]:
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
    return rows, table.schema.metadata or {}


def _label_names(schema_metadata: dict[bytes, bytes]) -> list[str]:
    """ClassLabel names that the datasets library embeds in the parquet footer."""
    try:
        info = json.loads(schema_metadata[b"huggingface"])
        return info["info"]["features"]["label"]["names"]
    except (KeyError, ValueError) as exc:
        raise EtlError("Cannot read the label names from the parquet schema metadata") from exc
