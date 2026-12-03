"""Load: write one cleaned dataset version into SQLite, idempotently, in a single transaction."""

from dataclasses import dataclass
from logging import getLogger

from sqlalchemy import Engine, insert, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion, Intent, Sample
from ml_service.db.repository import mark_dataset_version_loaded
from ml_service.db.session import session_scope
from ml_service.etl.errors import EtlError
from ml_service.etl.transform import CleanDataset
from ml_service.etl.versioning import compute_version_hash, short_hash

logger = getLogger(__name__)

# (split, label id, text): the identity of one sample, as hashed by compute_version_hash
SampleKey = tuple[str, int, str]


@dataclass(frozen=True)
class LoadResult:
    version_hash: str
    version_id: int
    row_count: int
    inserted: bool  # False = this exact version was already loaded, only loaded_at was refreshed


def load_dataset(
    engine: Engine, dataset: CleanDataset, *, source_name: str, source_revision: str
) -> LoadResult:
    """Insert the dataset as a new version, or verify and re-mark it if it is already stored.

    One transaction: a crash mid-load rolls everything back, so there is never a half-loaded
    version. It starts with BEGIN IMMEDIATE, so concurrent ETL runs queue for the write lock
    (up to the busy timeout) instead of racing; the second one then finds the committed version
    and takes the "already loaded" path. The UNIQUE hash column stays as a last line of defence.
    """
    version_hash = compute_version_hash(dataset)
    try:
        with session_scope(engine) as session:
            # first statement of the transaction: takes the write lock before the lookup below
            session.execute(text("BEGIN IMMEDIATE"))
            existing = session.scalars(
                select(DatasetVersion).where(DatasetVersion.version_hash == version_hash)
            ).one_or_none()
            if existing is not None:
                return _verify_and_refresh(session, existing, dataset, source_name, source_revision)
            return _insert_version(session, dataset, version_hash, source_name, source_revision)
    except (IntegrityError, OperationalError) as exc:
        raise EtlError(
            f"The database rejected the load of version {short_hash(version_hash)} "
            f"({type(exc.orig).__name__}: {exc.orig}); another process may hold the write lock "
            "or the dataset violates the schema"
        ) from exc


def _verify_and_refresh(
    session: Session,
    version: DatasetVersion,
    dataset: CleanDataset,
    source_name: str,
    source_revision: str,
) -> LoadResult:
    """The hash promises identical content; check the database still keeps that promise."""
    _check_stored_content(session, version, dataset)
    if (version.source_name, version.source_revision) != (source_name, source_revision):
        # not an error: identical cleaned data from a newer upstream revision is the same version,
        # and the row keeps the provenance of the run that first stored it
        logger.warning(
            "Version %s was first stored from %s@%s; this run read %s@%s with identical content",
            short_hash(version.version_hash),
            version.source_name,
            version.source_revision,
            source_name,
            source_revision,
        )
    mark_dataset_version_loaded(version)
    logger.info("Dataset version %s already loaded, skipped", short_hash(version.version_hash))
    return LoadResult(version.version_hash, version.id, version.row_count, inserted=False)


def _check_stored_content(session: Session, version: DatasetVersion, dataset: CleanDataset) -> None:
    short = short_hash(version.version_hash)
    if version.row_count != len(dataset.rows):
        raise EtlError(
            f"Version {short} records row_count={version.row_count} but the dataset has "
            f"{len(dataset.rows)} rows; the database is inconsistent, investigate first"
        )
    stored = {
        (split, intent_id, sample_text)
        for split, intent_id, sample_text in session.execute(
            select(Sample.split, Sample.intent_id, Sample.text).where(
                Sample.dataset_version_id == version.id
            )
        )
    }
    expected = {(row.split.value, row.label_id, row.text) for row in dataset.rows}
    if stored != expected:
        missing, unexpected = expected - stored, stored - expected
        raise EtlError(
            f"Stored samples of version {short} differ from its content: {len(missing)} missing, "
            f"{len(unexpected)} unexpected (e.g. missing {_example(missing)}, unexpected "
            f"{_example(unexpected)}); the database is corrupted, investigate first"
        )
    _check_intent_names(_stored_intents(session), dataset.label_names)


def _example(keys: set[SampleKey]) -> str:
    return repr(min(keys)) if keys else "none"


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


def _stored_intents(session: Session) -> dict[int, str]:
    return {intent.id: intent.name for intent in session.scalars(select(Intent))}


def _check_intent_names(stored: dict[int, str], label_names: dict[int, str]) -> None:
    for label_id, name in label_names.items():
        if label_id in stored and stored[label_id] != name:
            # intents are shared by all versions; renaming one silently would rewrite history
            raise EtlError(
                f"Intent {label_id} is stored as {stored[label_id]!r} but this dataset calls it "
                f"{name!r}; refusing to rename"
            )


def _upsert_intents(session: Session, label_names: dict[int, str]) -> None:
    stored = _stored_intents(session)
    _check_intent_names(stored, label_names)
    for label_id, name in label_names.items():
        if label_id not in stored:
            session.add(Intent(id=label_id, name=name))
