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

logger = getLogger(__name__)


@dataclass(frozen=True)
class LoadResult:
    version_hash: str
    version_id: int
    row_count: int
    inserted: bool  # False = this exact version was already loaded, only loaded_at was refreshed


def load_dataset(
    engine: Engine,
    dataset: CleanDataset,
    version_hash: str,
    *,
    source_name: str,
    source_revision: str,
) -> LoadResult:
    """Insert the version if it is new, otherwise just mark it as the current one.

    One transaction: a crash mid-load rolls everything back, so there is never a half-loaded
    version. Running twice cannot duplicate rows because the version is looked up by its hash
    (also UNIQUE in the schema, which makes the loser of a concurrent race fail instead of
    duplicating).
    """
    with session_scope(engine) as session:
        version = session.scalars(
            select(DatasetVersion).where(DatasetVersion.version_hash == version_hash)
        ).one_or_none()

        if version is not None:
            stored = session.scalar(
                select(func.count())
                .select_from(Sample)
                .where(Sample.dataset_version_id == version.id)
            )
            if stored != version.row_count:
                raise EtlError(
                    f"Version {version_hash[:12]} has {stored} samples but row_count="
                    f"{version.row_count}; the database is inconsistent, investigate first"
                )
            mark_dataset_version_loaded(version)
            logger.info("Dataset version %s already loaded, skipped", version_hash[:12])
            return LoadResult(version_hash, version.id, version.row_count, inserted=False)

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
            "Loaded dataset version %s with %d samples", version_hash[:12], len(dataset.rows)
        )
        return LoadResult(version_hash, version.id, len(dataset.rows), inserted=True)


def _upsert_intents(session: Session, label_names: dict[int, str]) -> None:
    existing = {intent.id: intent.name for intent in session.scalars(select(Intent))}
    for label_id, name in label_names.items():
        if label_id not in existing:
            session.add(Intent(id=label_id, name=name))
        elif existing[label_id] != name:
            # intents are shared by all versions; renaming one silently would rewrite history
            raise EtlError(
                f"Intent {label_id} is stored as {existing[label_id]!r} but this dataset calls it "
                f"{name!r}; refusing to rename"
            )
