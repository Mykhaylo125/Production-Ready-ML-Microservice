import io
import shutil
import textwrap
from collections.abc import Iterator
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
from ml_service.db.repository import latest_dataset_version
from ml_service.db.session import BUSY_TIMEOUT_MS, create_db_engine, session_scope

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
    eng = create_db_engine(get_settings().database.path)
    yield eng
    eng.dispose()
    get_settings.cache_clear()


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
        assert latest_dataset_version(session) is None


def test_deleting_a_version_cascades_to_its_samples(engine: Engine):
    _populate(engine)
    with session_scope(engine) as session:
        session.delete(latest_dataset_version(session))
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
    alembic_cfg.output_buffer = io.StringIO()
    command.upgrade(alembic_cfg, "head", sql=True)
    sql = alembic_cfg.output_buffer.getvalue()
    assert "CREATE TABLE samples" in sql
    assert not (tmp_path / "data" / "test.db").exists()


def test_latest_dataset_version(engine: Engine):
    with session_scope(engine) as session:
        assert latest_dataset_version(session) is None
        session.add_all([_version("a" * 64), _version("b" * 64)])
        session.flush()
        latest = latest_dataset_version(session)
        assert latest is not None
        assert latest.version_hash == "b" * 64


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
