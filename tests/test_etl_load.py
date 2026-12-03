import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.repository import current_dataset_version
from ml_service.db.session import session_scope
from ml_service.etl.errors import EtlError
from ml_service.etl.load import load_dataset
from ml_service.etl.transform import CleanDataset, Row
from ml_service.etl.versioning import compute_version_hash

SOURCE = {"source_name": "banking77", "source_revision": "rev1"}


def _dataset(suffix: str = "") -> CleanDataset:
    # a different suffix means different content, hence a different version
    rows = [
        Row("hello", 0, Split.TRAIN),
        Row("bye", 1, Split.VAL),
        Row("hi" + suffix, 1, Split.TEST),
    ]
    return CleanDataset({0: "greeting", 1: "farewell"}, rows)


def _count(session: Session, model: type) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def _table_counts(engine: Engine) -> tuple[int, int, int]:
    with session_scope(engine) as session:
        return (_count(session, DatasetVersion), _count(session, Intent), _count(session, Sample))


def test_first_load_inserts_version_intents_and_samples(engine: Engine):
    result = load_dataset(engine, _dataset(), **SOURCE)

    assert result.inserted
    assert result.row_count == 3
    assert result.version_hash == compute_version_hash(_dataset())
    assert _table_counts(engine) == (1, 2, 3)
    with session_scope(engine) as session:
        assert set(session.scalars(select(Sample.split))) == {"train", "val", "test"}
        version = session.scalars(select(DatasetVersion)).one()
        assert (version.source_name, version.source_revision) == ("banking77", "rev1")


def test_second_identical_load_adds_nothing_and_refreshes_loaded_at(engine: Engine):
    first = load_dataset(engine, _dataset(), **SOURCE)
    with session_scope(engine) as session:
        loaded_before = session.scalars(select(DatasetVersion.loaded_at)).one()

    second = load_dataset(engine, _dataset(), **SOURCE)

    assert not second.inserted
    assert second.version_id == first.version_id
    assert _table_counts(engine) == (1, 2, 3)
    with session_scope(engine) as session:
        assert session.scalars(select(DatasetVersion.loaded_at)).one() > loaded_before


def test_reloading_an_older_version_makes_it_current_again(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    load_dataset(engine, _dataset("2"), **SOURCE)
    load_dataset(engine, _dataset(), **SOURCE)

    with session_scope(engine) as session:
        current = current_dataset_version(session)
        assert current is not None
        assert current.version_hash == compute_version_hash(_dataset())
        assert _count(session, DatasetVersion) == 2


def test_a_failure_mid_load_rolls_everything_back(engine: Engine):
    # a duplicate text violates UNIQUE(dataset_version_id, text) only at the samples insert,
    # after the version and intents were already written in the same transaction
    broken = CleanDataset(
        {0: "greeting"}, [Row("same", 0, Split.TRAIN), Row("same", 0, Split.TEST)]
    )
    with pytest.raises(Exception, match="UNIQUE"):
        load_dataset(engine, broken, **SOURCE)

    assert _table_counts(engine) == (0, 0, 0)


def test_renaming_an_existing_intent_is_refused(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    renamed = CleanDataset({0: "salutation", 1: "farewell"}, [Row("x", 0, Split.TRAIN)])
    with pytest.raises(EtlError, match="refusing to rename"):
        load_dataset(engine, renamed, **SOURCE)


def test_a_stored_version_with_a_wrong_sample_count_is_reported_not_trusted(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    with session_scope(engine) as session:
        session.execute(delete(Sample).where(Sample.text == "bye"))
    with pytest.raises(EtlError, match="inconsistent"):
        load_dataset(engine, _dataset(), **SOURCE)
