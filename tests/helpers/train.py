"""Shared builders for the training tests: a tiny offline model/tokenizer and seeded SQLite data."""

from pathlib import Path

from sqlalchemy import Engine
from transformers import (
    BertTokenizerFast,  # pyright: ignore[reportAttributeAccessIssue]
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.session import session_scope

WORDS = [f"w{i}" for i in range(12)]
INTENT_NAMES = ["alpha", "beta", "gamma"]


def tiny_tokenizer(directory: Path) -> BertTokenizerFast:
    vocab = directory / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    return BertTokenizerFast(str(vocab))


def tiny_model(num_labels: int = len(INTENT_NAMES)) -> DistilBertForSequenceClassification:
    config = DistilBertConfig(
        vocab_size=len(WORDS) + 5,
        dim=16,
        hidden_dim=32,
        n_layers=4,
        n_heads=2,
        num_labels=num_labels,  # pyright: ignore[reportCallIssue]
        attn_implementation="eager",  # pyright: ignore[reportCallIssue]  (as in model.load_model)
    )
    return DistilBertForSequenceClassification(config)


def _rows(split: Split, per_class: int) -> list[tuple[str, int]]:
    # each intent owns 4 words, so the tiny model can actually learn the mapping
    rows: list[tuple[str, int]] = []
    for intent_id in range(len(INTENT_NAMES)):
        for i in range(per_class):
            words = [WORDS[intent_id * 4 + (i + k) % 4] for k in range(3)]
            rows.append((" ".join(words) + f" {split.value}{i}", intent_id))
    return rows


def seed_dataset(engine: Engine, version_hash: str = "f" * 64) -> None:
    """One dataset version with train/val/test rows for 3 intents."""
    with session_scope(engine) as session:
        version = DatasetVersion(
            version_hash=version_hash,
            source_name="banking77",
            source_revision="rev1",
            row_count=0,
        )
        session.add(version)
        if session.get(Intent, 0) is None:  # intents are shared by all versions
            session.add_all(Intent(id=i, name=n) for i, n in enumerate(INTENT_NAMES))
        session.flush()
        counts = {Split.TRAIN: 20, Split.VAL: 8, Split.TEST: 8}
        total = 0
        for split, per_class in counts.items():
            for text, intent_id in _rows(split, per_class):
                session.add(
                    Sample(
                        dataset_version_id=version.id,
                        text=text,
                        intent_id=intent_id,
                        split=split.value,
                    )
                )
                total += 1
        version.row_count = total
