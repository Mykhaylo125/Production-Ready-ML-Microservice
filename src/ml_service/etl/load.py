"""Load: write one cleaned dataset version into SQLite, idempotently, in a single transaction."""

from dataclasses import dataclass
from logging import getLogger

from sqlalchemy import Engine, func, insert, select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion, Intent, Sample
from ml_service.db.repository import mark_dataset_version_loaded
from ml_service.db.session import session_scope
from ml_service.etl.errors import EtlError
from ml_service.etl.transform import CleanDataset
from ml_service.etl.versioning import compute_version_hash, short_hash

logger = getLogger(__name__)


@dataclass(frozen=True)
class LoadResult:
    version_hash: str
    version_id: int
    row_count: int
    inserted: bool  # False = this exact version was already loaded, only loaded_at was refreshed


def load_dataset(
    engine: Engine, dataset: CleanDataset, *, source_name: str, source_revision: str
) -> LoadResult:
    """Insert the dataset as a new version, or just mark it current if it is already stored.

    One transaction: a crash mid-load rolls everything back, so there is never a half-loaded
    version. Running twice cannot duplicate rows because the version is looked up by the hash of
    its content (also UNIQUE in the schema, which makes the loser of a concurrent race fail
    instead of duplicating).
    """
    version_hash = compute_version_hash(dataset)
    with session_scope(engine) as session:
        existing = session.scalars(
            select(DatasetVersion).where(DatasetVersion.version_hash == version_hash)
        ).one_or_none()
        if existing is not None:
            return _refresh_loaded_version(session, existing)
        return _insert_version(session, dataset, version_hash, source_name, source_revision)


def _refresh_loaded_version(session: Session, version: DatasetVersion) -> LoadResult:
    stored = session.scalar(
        select(func.count()).select_from(Sample).where(Sample.dataset_version_id == version.id)
    )
    if stored != version.row_count:
        raise EtlError(
            f"Version {short_hash(version.version_hash)} has {stored} samples but "
            f"row_count={version.row_count}; the database is inconsistent, investigate first"
        )
    mark_dataset_version_loaded(version)
    logger.info("Dataset version %s already loaded, skipped", short_hash(version.version_hash))
    return LoadResult(version.version_hash, version.id, version.row_count, inserted=False)


def _insert_version(
    session: Session,
    dataset: CleanDataset,
    version_hash: str,
    source_name: str,
    source_revision: str,
) -> LoadResult:
    _upsert_intents(session, dataset.label_names)
    version = DatasetVersion(
        version_hash=version_hash,
        source_name=source_name,
        source_revision=source_revision,
        row_count=len(dataset.rows),
    )
    session.add(version)
    session.flush()  # assigns version.id for the samples below
    session.execute(
        insert(Sample),
        [
            {
                "dataset_version_id": version.id,
                "text": row.text,
                "intent_id": row.label_id,
                "split": row.split.value,
            }
            for row in dataset.rows
        ],
    )
    logger.info(
        "Loaded dataset version %s with %d samples", short_hash(version_hash), len(dataset.rows)
    )
    return LoadResult(version_hash, version.id, len(dataset.rows), inserted=True)


def _upsert_intents(session: Session, label_names: dict[int, str]) -> None:
    stored = {intent.id: intent.name for intent in session.scalars(select(Intent))}
    for label_id, name in label_names.items():
        if label_id not in stored:
            session.add(Intent(id=label_id, name=name))
        elif stored[label_id] != name:
            # intents are shared by all versions; renaming one silently would rewrite history
            raise EtlError(
                f"Intent {label_id} is stored as {stored[label_id]!r} but this dataset calls it "
                f"{name!r}; refusing to rename"
            )
