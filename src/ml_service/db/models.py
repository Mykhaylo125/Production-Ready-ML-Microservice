"""ORM models. The schema is created only by Alembic migrations (migrations/), never create_all().

Tables written by ETL: dataset_versions, intents, samples. Written by the API: predictions.
"""

from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# explicit names: SQLite batch migrations (copy-and-rename) can only drop/alter named constraints
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Split(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


def _created_at() -> Mapped[datetime]:
    # UTC: SQLite has no timezone-aware type, so the value is stored without a zone
    return mapped_column(server_default=func.now())


class DatasetVersion(Base):
    """One row per distinct cleaned dataset; version_hash is what MLflow runs reference."""

    __tablename__ = "dataset_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    version_hash: Mapped[str] = mapped_column(String(64), unique=True)  # SHA-256 hex
    source_name: Mapped[str]
    source_revision: Mapped[str]
    row_count: Mapped[int]
    created_at: Mapped[datetime] = _created_at()


class Intent(Base):
    __tablename__ = "intents"

    # the dataset's own label id (0-76), so a model output index maps straight to a row
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(unique=True)


_SPLIT_VALUES = ", ".join(f"'{split.value}'" for split in Split)


class Sample(Base):
    __tablename__ = "samples"
    __table_args__ = (
        # dedup is enforced by the database, not only by the transform step
        UniqueConstraint("dataset_version_id", "text"),
        CheckConstraint(f"split IN ({_SPLIT_VALUES})", name="split_valid"),
        # fine-tuning reads "all rows of version X, split Y"
        Index("ix_samples_dataset_version_id_split", "dataset_version_id", "split"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_version_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE")
    )
    text: Mapped[str] = mapped_column(Text)
    intent_id: Mapped[int] = mapped_column(ForeignKey("intents.id"))
    split: Mapped[str]  # restricted to Split by the CHECK constraint


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[str] = mapped_column(index=True)
    input_text: Mapped[str] = mapped_column(Text)
    # NULL = confidence below the threshold, i.e. the API answered "unknown"
    intent_id: Mapped[int | None] = mapped_column(ForeignKey("intents.id"))
    confidence: Mapped[float]
    model_version: Mapped[str]
    created_at: Mapped[datetime] = _created_at()
