import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.repository import current_dataset_version
from ml_service.db.session import session_scope
from ml_service.etl.errors import EtlError
from ml_service.etl.load import load_dataset
from ml_service.etl.transform import CleanDataset, Row

SOURCE = {"source_name": "banking77", "source_revision": "rev1"}


def _dataset(extra: str = "") -> CleanDataset:
    rows = [
        Row("hello", 0, Split.TRAIN),
        Row("bye", 1, Split.VAL),
        Row("hi" + extra, 1, Split.TEST),
    ]
    return CleanDataset({0: "greeting", 1: "farewell"}, rows)


def _count(session: Session, model: type) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def test_first_load_inserts_version_intents_and_samples(engine: Engine):
    result = load_dataset(engine, _dataset(), "h1", **SOURCE)

    assert result.inserted
    assert result.row_count == 3
    with session_scope(engine) as session:
        assert (
            _count(session, DatasetVersion),
            _count(session, Intent),
            _count(session, Sample),
        ) == (
            1,
            2,
            3,
        )
        splits = set(session.scalars(select(Sample.split)))
        assert splits == {"train", "val", "test"}


def test_second_identical_load_adds_nothing_and_refreshes_loaded_at(engine: Engine):
    first = load_dataset(engine, _dataset(), "h1", **SOURCE)
    with session_scope(engine) as session:
        loaded_before = session.scalars(select(DatasetVersion.loaded_at)).one()

    second = load_dataset(engine, _dataset(), "h1", **SOURCE)

    assert not second.inserted
    assert second.version_id == first.version_id
    with session_scope(engine) as session:
        assert (_count(session, DatasetVersion), _count(session, Sample)) == (1, 3)
        assert session.scalars(select(DatasetVersion.loaded_at)).one() > loaded_before


def test_reloading_an_older_version_makes_it_current_again(engine: Engine):
    load_dataset(engine, _dataset(), "h1", **SOURCE)
    load_dataset(engine, _dataset("2"), "h2", **SOURCE)
    load_dataset(engine, _dataset(), "h1", **SOURCE)

    with session_scope(engine) as session:
        current = current_dataset_version(session)
        assert current is not None
        assert current.version_hash == "h1"
        assert _count(session, DatasetVersion) == 2


def test_a_failure_mid_load_rolls_everything_back(engine: Engine):
    # a duplicate text violates UNIQUE(dataset_version_id, text) only at the samples insert,
    # after the version and intents were already written in the same transaction
    broken = CleanDataset(
        {0: "greeting"}, [Row("same", 0, Split.TRAIN), Row("same", 0, Split.TEST)]
    )
    with pytest.raises(Exception, match="UNIQUE"):
        load_dataset(engine, broken, "bad", **SOURCE)

    with session_scope(engine) as session:
        assert (
            _count(session, DatasetVersion),
            _count(session, Intent),
            _count(session, Sample),
        ) == (
            0,
            0,
            0,
        )


def test_renaming_an_existing_intent_is_refused(engine: Engine):
    load_dataset(engine, _dataset(), "h1", **SOURCE)
    renamed = CleanDataset({0: "salutation", 1: "farewell"}, [Row("x", 0, Split.TRAIN)])
    with pytest.raises(EtlError, match="refusing to rename"):
        load_dataset(engine, renamed, "h2", **SOURCE)


def test_a_stored_version_with_a_wrong_sample_count_is_reported_not_trusted(engine: Engine):
    load_dataset(engine, _dataset(), "h1", **SOURCE)
    with session_scope(engine) as session:
        session.execute(delete(Sample).where(Sample.text == "bye"))
    with pytest.raises(EtlError, match="inconsistent"):
        load_dataset(engine, _dataset(), "h1", **SOURCE)
