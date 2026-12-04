"""Training data: read from the SQLite data layer, tokenized for the model."""

import random
from dataclasses import dataclass
from logging import getLogger

import torch
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from ml_service.config import TrainingSettings
from ml_service.db.models import DatasetVersion, Split
from ml_service.db.repository import (
    current_dataset_version,
    get_dataset_version,
    load_intent_names,
    load_samples,
)
from ml_service.db.session import session_scope
from ml_service.train.errors import TrainingError

logger = getLogger(__name__)

Rows = list[tuple[str, int]]


@dataclass(frozen=True)
class DatasetInfo:
    """Which data a run used: the lineage that gets logged to MLflow."""

    version_hash: str
    source_revision: str
    rows: dict[str, int]


@dataclass(frozen=True)
class SplitData:
    info: DatasetInfo
    intent_names: list[str]  # index = intent id = model output index
    splits: dict[Split, Rows]


class TokenizedDataset(Dataset):
    """Pre-tokenized texts. No padding here: the collator pads each batch to its longest item."""

    def __init__(self, rows: Rows, tokenizer: PreTrainedTokenizerBase) -> None:
        # no max_length: truncation falls back to the model's own limit (512 for DistilBERT),
        # so nothing is cut earlier than the architecture forces
        encoded = tokenizer([text for text, _ in rows], truncation=True)
        self._items = [
            {"input_ids": ids, "attention_mask": mask, "labels": label}
            for ids, mask, (_, label) in zip(
                encoded["input_ids"], encoded["attention_mask"], rows, strict=True
            )
        ]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, list[int] | int]:
        return self._items[index]

    @property
    def max_token_len(self) -> int:
        return max((len(item["input_ids"]) for item in self._items), default=0)  # pyright: ignore[reportArgumentType]


def resolve_dataset_version(session: Session, cfg: TrainingSettings) -> DatasetVersion:
    """The pinned version if configured, else the one ETL loaded most recently."""
    if cfg.dataset_version is not None:
        version = get_dataset_version(session, cfg.dataset_version)
        if version is None:
            raise TrainingError(f"Dataset version {cfg.dataset_version} is not in the database")
        return version
    version = current_dataset_version(session)
    if version is None:
        raise TrainingError("No dataset version in the database: run the ETL first")
    return version


def _cap(rows: Rows, limit: int | None, seed: int) -> Rows:
    """Deterministic random subset (same seed -> same rows), for quick CPU/container runs."""
    if limit is None or len(rows) <= limit:
        return rows
    return random.Random(seed).sample(rows, limit)  # noqa: S311 (sampling, not security)


def load_split_data(engine: Engine, cfg: TrainingSettings, splits: tuple[Split, ...]) -> SplitData:
    """Read the requested splits of the configured dataset version from SQLite."""
    with session_scope(engine) as session:
        version = resolve_dataset_version(session, cfg)
        names = load_intent_names(session)
        loaded = {
            split: _cap(
                load_samples(session, version.id, split), cfg.max_samples_per_split, cfg.seed
            )
            for split in splits
        }
        info = DatasetInfo(
            version_hash=version.version_hash,
            source_revision=version.source_revision,
            rows={split.value: len(rows) for split, rows in loaded.items()},
        )
    if any(not rows for rows in loaded.values()):
        raise TrainingError(f"Dataset version {info.version_hash} has an empty split: {info.rows}")
    if sorted(names) != list(range(len(names))):
        raise TrainingError("Intent ids are not contiguous 0..N-1, cannot map model outputs")
    logger.info("Loaded dataset version=%s rows=%s", info.version_hash[:12], info.rows)
    return SplitData(info=info, intent_names=[names[i] for i in range(len(names))], splits=loaded)


def class_weights(rows: Rows, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights w_c = N / (K * n_c): a perfectly balanced set gives all ones.

    A class absent from `rows` gets weight 0 so it cannot produce infinities.
    """
    counts = torch.zeros(num_classes)
    for _, label in rows:
        counts[label] += 1
    weights = torch.zeros(num_classes)
    present = counts > 0
    weights[present] = len(rows) / (num_classes * counts[present])
    return weights
