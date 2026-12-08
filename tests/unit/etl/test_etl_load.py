import logging
import threading
import time

import pytest
from sqlalchemy import Engine, delete, func, select, update
from sqlalchemy.orm import Session

from ml_service.config import get_settings
from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.repository import current_dataset_version
from ml_service.db.session import create_db_engine, session_scope
from ml_service.etl import load
from ml_service.etl.errors import EtlError
from ml_service.etl.load import LoadResult, load_dataset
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


def test_a_failure_mid_load_rolls_everything_back_and_is_an_etl_error(engine: Engine):
    # a duplicate text violates UNIQUE(dataset_version_id, text) only at the samples insert,
    # after the version and intents were already written in the same transaction
    broken = CleanDataset(
        {0: "greeting"}, [Row("same", 0, Split.TRAIN), Row("same", 0, Split.TEST)]
    )
    with pytest.raises(EtlError, match=r"rejected the load.*IntegrityError.*UNIQUE"):
        load_dataset(engine, broken, **SOURCE)

    assert _table_counts(engine) == (0, 0, 0)


def test_renaming_an_existing_intent_is_refused(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    renamed = CleanDataset({0: "salutation", 1: "farewell"}, [Row("x", 0, Split.TRAIN)])
    with pytest.raises(EtlError, match="refusing to rename"):
        load_dataset(engine, renamed, **SOURCE)


def test_an_already_loaded_version_is_checked_against_the_intent_names_too(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    with session_scope(engine) as session:
        session.execute(update(Intent).where(Intent.id == 0).values(name="tampered"))
    with pytest.raises(EtlError, match="refusing to rename"):
        load_dataset(engine, _dataset(), **SOURCE)


def _corrupt(engine: Engine, statement) -> None:
    with session_scope(engine) as session:
        session.execute(statement)


@pytest.mark.parametrize(
    ("corruption", "expected"),
    [
        (delete(Sample).where(Sample.text == "bye"), r"1 missing, 0 unexpected.*'bye'"),
        (
            update(Sample).where(Sample.text == "bye").values(text="byte"),
            r"1 missing, 1 unexpected",
        ),
        (
            update(Sample).where(Sample.text == "bye").values(split="train"),
            r"1 missing, 1 unexpected",
        ),
        (
            update(Sample).where(Sample.text == "bye").values(intent_id=0),
            r"1 missing, 1 unexpected",
        ),
    ],
    ids=["deleted-row", "changed-text", "changed-split", "changed-label"],
)
def test_a_stored_version_whose_content_no_longer_matches_its_hash_is_rejected(
    engine: Engine, corruption, expected: str
):
    load_dataset(engine, _dataset(), **SOURCE)
    _corrupt(engine, corruption)
    with pytest.raises(EtlError, match=rf"differ from its content.*{expected}.*corrupted"):
        load_dataset(engine, _dataset(), **SOURCE)


def test_an_extra_stored_sample_is_rejected(engine: Engine):
    result = load_dataset(engine, _dataset(), **SOURCE)
    with session_scope(engine) as session:
        session.add(
            Sample(dataset_version_id=result.version_id, text="rogue", intent_id=0, split="train")
        )
    with pytest.raises(EtlError, match=r"0 missing, 1 unexpected.*'rogue'"):
        load_dataset(engine, _dataset(), **SOURCE)


def test_a_wrong_recorded_row_count_is_rejected(engine: Engine):
    load_dataset(engine, _dataset(), **SOURCE)
    _corrupt(engine, update(DatasetVersion).values(row_count=99))
    with pytest.raises(EtlError, match=r"row_count=99 but the dataset has 3 rows"):
        load_dataset(engine, _dataset(), **SOURCE)


def test_identical_content_from_a_new_revision_is_skipped_with_a_provenance_warning(
    engine: Engine, caplog: pytest.LogCaptureFixture
):
    load_dataset(engine, _dataset(), source_name="banking77", source_revision="rev1")
    caplog.set_level(logging.WARNING)

    result = load_dataset(engine, _dataset(), source_name="banking77", source_revision="rev2")

    assert not result.inserted
    assert "first stored from banking77@rev1" in caplog.text
    assert "banking77@rev2" in caplog.text
    with session_scope(engine) as session:
        # the row keeps the provenance of the run that first produced this content
        assert session.scalars(select(DatasetVersion.source_revision)).one() == "rev1"


def test_concurrent_loads_of_the_same_dataset_queue_instead_of_failing(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
):
    inserting, release = threading.Event(), threading.Event()
    insert_version = load._insert_version

    def paused_insert(*args, **kwargs):
        inserting.set()  # the first run now holds the write lock...
        assert release.wait(timeout=10)  # ...and keeps it until the test lets go
        return insert_version(*args, **kwargs)

    monkeypatch.setattr(load, "_insert_version", paused_insert)
    other_engine = create_db_engine(get_settings().database.path)
    outcomes: dict[str, LoadResult | BaseException] = {}

    def run(name: str, eng: Engine) -> None:
        try:
            outcomes[name] = load_dataset(eng, _dataset(), **SOURCE)
        except BaseException as exc:
            outcomes[name] = exc

    first = threading.Thread(target=run, args=("first", engine))
    first.start()
    assert inserting.wait(timeout=10)
    second = threading.Thread(target=run, args=("second", other_engine))
    second.start()
    time.sleep(0.3)  # long enough for the second run to be waiting on the write lock
    release.set()
    first.join(timeout=15)
    second.join(timeout=15)
    other_engine.dispose()

    first_result, second_result = outcomes["first"], outcomes["second"]
    assert isinstance(first_result, LoadResult), first_result
    assert isinstance(second_result, LoadResult), second_result
    assert first_result.inserted
    assert not second_result.inserted  # it waited, then found the committed version
    assert _table_counts(engine) == (1, 2, 3)
