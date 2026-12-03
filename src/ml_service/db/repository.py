"""Small, reusable queries."""

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion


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
