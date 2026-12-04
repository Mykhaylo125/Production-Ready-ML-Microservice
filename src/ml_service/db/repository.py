"""Small, reusable queries."""

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion, Intent, Prediction, Sample, Split


def current_dataset_version(session: Session) -> DatasetVersion | None:
    """The dataset version ETL loaded most recently; insertion order breaks timestamp ties.

    Not simply the highest id: re-loading an older version (rollback, re-ingest) makes it current
    again, because ETL calls mark_dataset_version_loaded for it.
    """
    query = select(DatasetVersion).order_by(
        DatasetVersion.loaded_at.desc(), DatasetVersion.id.desc()
    )
    return session.scalars(query).first()


def mark_dataset_version_loaded(version: DatasetVersion) -> None:
    """Record that ETL just (re)loaded this version, which makes it the current one."""
    version.loaded_at = datetime.now(UTC)


def get_dataset_version(session: Session, version_hash: str) -> DatasetVersion | None:
    return session.scalars(
        select(DatasetVersion).where(DatasetVersion.version_hash == version_hash)
    ).first()


def load_samples(session: Session, version_id: int, split: Split) -> list[tuple[str, int]]:
    """(text, intent_id) rows of one dataset version and split, in a stable order."""
    query = (
        select(Sample.text, Sample.intent_id)
        .where(Sample.dataset_version_id == version_id, Sample.split == split.value)
        .order_by(Sample.id)
    )
    return [(text, intent_id) for text, intent_id in session.execute(query)]


def load_intent_names(session: Session) -> dict[int, str]:
    """Intent id -> name; the id is also the model's output index."""
    return {intent.id: intent.name for intent in session.scalars(select(Intent))}


def save_prediction(
    session: Session,
    *,
    request_id: str,
    input_text: str,
    intent_id: int | None,
    confidence: float,
    model_version: str,
) -> None:
    """Record one served prediction; intent_id None means the API answered "unknown"."""
    session.add(
        Prediction(
            request_id=request_id,
            input_text=input_text,
            intent_id=intent_id,
            confidence=confidence,
            model_version=model_version,
        )
    )
