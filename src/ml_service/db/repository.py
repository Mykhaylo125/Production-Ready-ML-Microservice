"""Small, reusable queries."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion


def latest_dataset_version(session: Session) -> DatasetVersion | None:
    """The currently loaded dataset version: the most recently inserted one."""
    return session.scalars(select(DatasetVersion).order_by(DatasetVersion.id.desc())).first()
