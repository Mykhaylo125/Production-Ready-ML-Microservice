import logging

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, func, select

from ml_service.config import get_settings
from ml_service.db.models import DatasetVersion, Sample
from ml_service.db.session import session_scope
from ml_service.etl import __main__ as etl_main
from ml_service.etl import pipeline
from ml_service.etl.errors import EtlError
from ml_service.etl.extract import RawDataset


def _tiny_raw() -> RawDataset:
    train = [(f"train a {i}", 0) for i in range(10)] + [(f"train b {i}", 1) for i in range(10)]
    test = [("test a", 0), ("test b", 1)]
    return RawDataset(["Label_A", "label_b?"], train, test)


@pytest.fixture
def fake_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    # no network: the pipeline sees a tiny in-memory dataset instead of the Hugging Face download
    monkeypatch.setattr(pipeline, "extract_dataset", lambda _settings: _tiny_raw())


@pytest.mark.usefixtures("fake_extract")
def test_run_etl_is_idempotent_end_to_end(engine: Engine):
    settings = get_settings()

    first = pipeline.run_etl(settings)
    second = pipeline.run_etl(settings)

    assert first.inserted
    assert not second.inserted
    assert first.version_hash == second.version_hash
    assert len(first.version_hash) == 64
    with session_scope(engine) as session:
        assert session.scalar(select(func.count()).select_from(DatasetVersion)) == 1
        assert session.scalar(select(func.count()).select_from(Sample)) == first.row_count == 22


@pytest.mark.usefixtures("fake_extract")
def test_run_etl_logs_counts_balance_timing_and_outcome(
    engine: Engine, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO)
    pipeline.run_etl(get_settings())
    pipeline.run_etl(get_settings())

    text = caplog.text
    assert "Extracted train=20 test=2 labels=2" in text
    assert "drop empty" in text
    assert "imbalance=1.00" in text
    for stage in ("extract", "transform", "load"):
        assert f"Stage {stage} took" in text
    assert "action=loaded" in text
    assert "action=skipped (already loaded)" in text


def test_run_etl_fails_clearly_when_migrations_were_not_applied(raw_engine: Engine):
    with pytest.raises(
        EtlError, match=r"missing or outdated \(dataset_versions, intents, samples\)"
    ):
        pipeline.run_etl(get_settings())


def test_run_etl_detects_a_partially_migrated_schema(alembic_cfg: Config, raw_engine: Engine):
    # the initial revision has every table but not dataset_versions.loaded_at (added afterwards)
    command.upgrade(alembic_cfg, "3635f5be6825")
    with pytest.raises(EtlError, match=r"dataset_versions\.loaded_at.*alembic upgrade head"):
        pipeline.run_etl(get_settings())


@pytest.mark.usefixtures("restore_root_logger")
def test_main_returns_nonzero_when_the_run_fails(
    raw_engine: Engine, capsys: pytest.CaptureFixture[str]
):
    # raw_engine = database without a schema, so the run must fail; Compose keys off this code
    assert etl_main.main() == 1
    # stderr, not caplog: configure_logging(force=True) replaces pytest's capture handler
    assert "ETL failed" in capsys.readouterr().err


@pytest.mark.usefixtures("fake_extract", "restore_root_logger")
def test_main_returns_zero_on_success(engine: Engine):
    assert etl_main.main() == 0
