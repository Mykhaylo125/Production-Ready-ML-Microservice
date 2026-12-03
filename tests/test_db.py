from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError

from ml_service.config import get_settings
from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.repository import latest_dataset_version
from ml_service.db.session import create_db_engine, session_scope

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TABLES = {"dataset_versions", "intents", "samples", "predictions"}


@pytest.fixture
def alembic_cfg(config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    # fresh DB file per test; env.py reads the URL from settings, so point settings at it
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE__PATH", str(tmp_path / "data" / "test.db"))
    get_settings.cache_clear()
    return Config(str(REPO_ROOT / "alembic.ini"))


@pytest.fixture
def engine(alembic_cfg: Config) -> Iterator[Engine]:
    command.upgrade(alembic_cfg, "head")
    eng = create_db_engine(get_settings())
    yield eng
    eng.dispose()
    get_settings.cache_clear()


def _add_version(session, version_hash: str = "a" * 64) -> DatasetVersion:
    version = DatasetVersion(
        version_hash=version_hash, source_name="banking77", source_revision="rev1", row_count=1
    )
    session.add_all([version, Intent(id=0, name="card_arrival")])
    session.flush()
    return version


def test_upgrade_creates_expected_tables(engine: Engine):
    assert set(inspect(engine).get_table_names()) - {"alembic_version"} == EXPECTED_TABLES


def test_models_and_migrations_have_not_drifted(engine: Engine, alembic_cfg: Config):
    # raises CommandError if autogenerate would still produce operations
    command.check(alembic_cfg)


def test_downgrade_removes_all_tables(engine: Engine, alembic_cfg: Config):
    command.downgrade(alembic_cfg, "base")
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}


def test_connection_pragmas(engine: Engine):
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_foreign_key_is_enforced(engine: Engine):
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(Sample(dataset_version_id=999, text="x", intent_id=0, split=Split.TRAIN))


def test_duplicate_version_hash_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        _add_version(session)
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(
            DatasetVersion(version_hash="a" * 64, source_name="s", source_revision="r", row_count=0)
        )


def test_invalid_split_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        version_id = _add_version(session).id
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(Sample(dataset_version_id=version_id, text="x", intent_id=0, split="dev"))


def test_duplicate_text_within_a_version_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        version_id = _add_version(session).id
    samples = [
        Sample(dataset_version_id=version_id, text="same", intent_id=0, split=Split.TRAIN)
        for _ in range(2)
    ]
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add_all(samples)


def test_latest_dataset_version(engine: Engine):
    with session_scope(engine) as session:
        assert latest_dataset_version(session) is None
        _add_version(session, "a" * 64)
        session.add(
            DatasetVersion(version_hash="b" * 64, source_name="s", source_revision="r", row_count=2)
        )
        session.flush()
        latest = latest_dataset_version(session)
        assert latest is not None
        assert latest.version_hash == "b" * 64
