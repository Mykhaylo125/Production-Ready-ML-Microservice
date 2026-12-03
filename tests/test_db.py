import io
import shutil
import textwrap
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ml_service.config import get_settings
from ml_service.db.models import DatasetVersion, Intent, Prediction, Sample, Split
from ml_service.db.repository import current_dataset_version, mark_dataset_version_loaded
from ml_service.db.session import BUSY_TIMEOUT_MS, create_db_engine, session_scope
from ml_service.db.types import UTCDateTime

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TABLES = {"dataset_versions", "intents", "samples", "predictions"}
INITIAL_REVISION = "3635f5be6825"


@pytest.fixture
def alembic_cfg(config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    # fresh DB file per test; env.py reads the URL from settings, so point settings at it
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE__PATH", str(tmp_path / "data" / "test.db"))
    get_settings.cache_clear()
    return Config(str(REPO_ROOT / "alembic.ini"))


@pytest.fixture
def raw_engine(alembic_cfg: Config) -> Iterator[Engine]:
    # engine on a database that has no schema yet; tests decide which revision to migrate to
    eng = create_db_engine(get_settings().database.path)
    yield eng
    eng.dispose()
    get_settings.cache_clear()


@pytest.fixture
def engine(alembic_cfg: Config, raw_engine: Engine) -> Engine:
    command.upgrade(alembic_cfg, "head")
    return raw_engine


def _version(version_hash: str = "a" * 64, row_count: int = 1) -> DatasetVersion:
    return DatasetVersion(
        version_hash=version_hash,
        source_name="banking77",
        source_revision="rev1",
        row_count=row_count,
    )


def _add_version_with_intent(session: Session) -> DatasetVersion:
    version = _version()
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
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == BUSY_TIMEOUT_MS


def test_foreign_key_is_enforced(engine: Engine):
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(Sample(dataset_version_id=999, text="x", intent_id=0, split=Split.TRAIN))


def test_duplicate_version_hash_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        session.add(_version())
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(_version())


def test_invalid_split_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        version_id = _add_version_with_intent(session).id
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(Sample(dataset_version_id=version_id, text="x", intent_id=0, split="dev"))


def test_duplicate_text_within_a_version_is_rejected(engine: Engine):
    with session_scope(engine) as session:
        version_id = _add_version_with_intent(session).id
    samples = [
        Sample(dataset_version_id=version_id, text="same", intent_id=0, split=Split.TRAIN)
        for _ in range(2)
    ]
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add_all(samples)


def _insert_then_fail(engine: Engine) -> None:
    with session_scope(engine) as session:
        session.add(_version())
        session.flush()  # the row exists inside the transaction before the error
        raise ValueError("boom")


def test_session_scope_rolls_back_on_error(engine: Engine):
    with pytest.raises(ValueError, match="boom"):
        _insert_then_fail(engine)
    with session_scope(engine) as session:
        assert current_dataset_version(session) is None


def test_deleting_a_version_cascades_to_its_samples(engine: Engine):
    _populate(engine)
    with session_scope(engine) as session:
        session.delete(current_dataset_version(session))
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM samples")).scalar() == 0
        # intents are shared across versions and must survive
        assert conn.execute(text("SELECT count(*) FROM intents")).scalar() == 1


def test_prediction_below_threshold_has_no_intent(engine: Engine):
    with session_scope(engine) as session:
        session.add(
            Prediction(
                request_id="r", input_text="t", intent_id=None, confidence=0.2, model_version="1"
            )
        )
    with engine.connect() as conn:
        assert conn.execute(text("SELECT intent_id FROM predictions")).scalar() is None


def test_offline_mode_emits_sql_without_touching_the_database(alembic_cfg: Config, tmp_path: Path):
    # only up to the first revision: later ones rebuild tables, which needs a live connection
    alembic_cfg.output_buffer = io.StringIO()
    command.upgrade(alembic_cfg, INITIAL_REVISION, sql=True)
    sql = alembic_cfg.output_buffer.getvalue()
    assert "CREATE TABLE samples" in sql
    assert not (tmp_path / "data" / "test.db").exists()


def test_current_dataset_version_is_none_when_empty(engine: Engine):
    with session_scope(engine) as session:
        assert current_dataset_version(session) is None


def test_current_dataset_version_follows_loaded_at_not_id(engine: Engine):
    old, new = _version("a" * 64), _version("b" * 64)
    with session_scope(engine) as session:
        session.add_all([old, new])
        session.flush()
        assert current_dataset_version(session) is new  # inserted last

        # re-ingesting the older data (rollback) must make it current again
        mark_dataset_version_loaded(old)
        session.flush()
        assert current_dataset_version(session) is old


def test_current_dataset_version_breaks_ties_by_insertion_order(engine: Engine):
    same_moment = datetime(2026, 1, 1, tzinfo=UTC)
    first, second = _version("a" * 64), _version("b" * 64)
    first.loaded_at = second.loaded_at = same_moment
    with session_scope(engine) as session:
        session.add_all([first, second])
        session.flush()
        assert current_dataset_version(session) is second


def test_timestamps_are_read_back_as_aware_utc(engine: Engine):
    # an offset value is normalised to UTC on write, and tzinfo comes back on read
    plus_two = datetime(2026, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))
    version = _version()
    version.loaded_at = plus_two
    with session_scope(engine) as session:
        session.add(version)
    with session_scope(engine) as session:
        stored = current_dataset_version(session)
        assert stored is not None
        assert stored.loaded_at == plus_two
        assert stored.loaded_at.tzinfo is UTC
        assert stored.loaded_at.hour == 10
        assert stored.created_at.tzinfo is UTC  # the application default, also aware


def test_naive_datetime_is_rejected():
    with pytest.raises(ValueError, match="Naive datetime"):
        UTCDateTime().process_bind_param(datetime(2026, 1, 1), dialect=None)  # pyright: ignore[reportArgumentType]


def _seed_initial_schema(engine: Engine) -> None:
    """Rows written the way revision 1 did: SQLite fills created_at through its default."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO dataset_versions (id, version_hash, source_name, source_revision,"
                " row_count) VALUES (1, :h, 'banking77', 'rev1', 3)"
            ),
            {"h": "a" * 64},
        )
        conn.execute(text("INSERT INTO intents (id, name) VALUES (0, 'card_arrival')"))
        conn.execute(
            text(
                "INSERT INTO samples (dataset_version_id, text, intent_id, split)"
                " VALUES (1, 'a', 0, 'train'), (1, 'b', 0, 'train'), (1, 'c', 0, 'val')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO predictions (request_id, input_text, intent_id, confidence,"
                " model_version) VALUES ('r', 't', 0, 0.9, '1')"
            )
        )


def test_timestamp_migration_upgrades_a_populated_database(raw_engine: Engine, alembic_cfg: Config):
    command.upgrade(alembic_cfg, INITIAL_REVISION)
    _seed_initial_schema(raw_engine)

    command.upgrade(alembic_cfg, "head")

    with raw_engine.connect() as conn:
        # the child rows of the rebuilt parent table survive
        assert conn.execute(text("SELECT count(*) FROM samples")).scalar() == 3
        assert conn.execute(text("SELECT count(*) FROM predictions")).scalar() == 1
        assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
        # an existing version counts as loaded when it was created
        created, loaded = conn.execute(
            text("SELECT created_at, loaded_at FROM dataset_versions")
        ).one()
        assert loaded == created
    inspector = inspect(raw_engine)
    for table in ("dataset_versions", "predictions"):
        created_col = next(c for c in inspector.get_columns(table) if c["name"] == "created_at")
        assert created_col["default"] is None  # timestamps are now set by the application
    loaded_col = next(
        c for c in inspector.get_columns("dataset_versions") if c["name"] == "loaded_at"
    )
    assert loaded_col["nullable"] is False


def test_timestamp_migration_downgrade_keeps_rows(raw_engine: Engine, alembic_cfg: Config):
    command.upgrade(alembic_cfg, INITIAL_REVISION)
    _seed_initial_schema(raw_engine)
    command.upgrade(alembic_cfg, "head")

    command.downgrade(alembic_cfg, INITIAL_REVISION)

    with raw_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM samples")).scalar() == 3
        assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
    columns = {c["name"] for c in inspect(raw_engine).get_columns("dataset_versions")}
    assert "loaded_at" not in columns


def _config_with_extra_migration(alembic_cfg: Config, tmp_path: Path, upgrade_body: str) -> Config:
    """Copy of the real migrations plus one throwaway revision on top, to exercise env.py."""
    scripts = tmp_path / "migrations_copy"
    shutil.copytree(REPO_ROOT / "migrations", scripts)
    head = ScriptDirectory.from_config(alembic_cfg).get_current_head()
    body = textwrap.indent(textwrap.dedent(upgrade_body).strip("\n"), "    ")
    revision_file = (
        "import sqlalchemy as sa\n"
        "from alembic import op\n\n"
        f'revision = "extra"\ndown_revision = "{head}"\n\n\n'
        f"def upgrade():\n{body}\n\n\n"
        "def downgrade():\n    pass\n"
    )
    (scripts / "versions" / "extra.py").write_text(revision_file)
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(scripts))
    return cfg


def _populate(engine: Engine) -> None:
    with session_scope(engine) as session:
        version = _add_version_with_intent(session)
        session.add_all(
            Sample(dataset_version_id=version.id, text=f"t{i}", intent_id=0, split=Split.TRAIN)
            for i in range(3)
        )
        session.add(
            Prediction(
                request_id="r", input_text="t", intent_id=0, confidence=0.9, model_version="1"
            )
        )


def test_batch_rebuild_of_parent_tables_keeps_child_rows(
    engine: Engine, alembic_cfg: Config, tmp_path: Path
):
    # recreate="always" forces the drop-and-rename rebuild that cascades when FKs are enforced
    body = """
    for table in ("dataset_versions", "intents"):
        with op.batch_alter_table(table, recreate="always") as batch_op:
            batch_op.add_column(sa.Column("note", sa.String(), nullable=True))
    """
    _populate(engine)
    cfg = _config_with_extra_migration(alembic_cfg, tmp_path, body)

    command.upgrade(cfg, "head")

    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM samples")).scalar() == 3
        assert conn.execute(text("SELECT count(*) FROM predictions")).scalar() == 1
        assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
    assert "note" in {c["name"] for c in inspect(engine).get_columns("dataset_versions")}


def test_migration_leaving_orphans_fails(engine: Engine, alembic_cfg: Config, tmp_path: Path):
    _populate(engine)
    cfg = _config_with_extra_migration(alembic_cfg, tmp_path, 'op.execute("DELETE FROM intents")')

    with pytest.raises(RuntimeError, match="foreign key violations"):
        command.upgrade(cfg, "head")
