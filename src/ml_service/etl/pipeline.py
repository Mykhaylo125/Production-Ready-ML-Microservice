"""Orchestration: extract -> transform -> load, with row counts and timings logged."""

import time
from collections.abc import Generator
from contextlib import contextmanager
from logging import getLogger

from sqlalchemy import Engine, inspect

from ml_service.config import EtlSettings, Settings
from ml_service.db.models import Base, DatasetVersion, Intent, Sample, Split
from ml_service.db.session import create_db_engine
from ml_service.etl.errors import EtlError
from ml_service.etl.extract import extract_dataset
from ml_service.etl.load import LoadResult, load_dataset
from ml_service.etl.transform import (
    CleanDataset,
    StepStats,
    class_counts,
    imbalance_ratio,
    transform_dataset,
)

logger = getLogger(__name__)


@contextmanager
def _timed(stage: str) -> Generator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("Stage %s took %.2fs", stage, time.perf_counter() - start)


def run_etl(settings: Settings) -> LoadResult:
    started = time.perf_counter()
    engine = create_db_engine(settings.database.path)
    try:
        result = _run_stages(engine, settings.etl)
    finally:
        engine.dispose()
    logger.info(
        "ETL done in %.2fs: version=%s rows=%d action=%s",
        time.perf_counter() - started,
        result.version_hash,
        result.row_count,
        "loaded" if result.inserted else "skipped (already loaded)",
    )
    return result


def _run_stages(engine: Engine, cfg: EtlSettings) -> LoadResult:
    _require_schema(engine)
    logger.info("ETL start: dataset=%s revision=%s", cfg.dataset_name, cfg.dataset_revision)

    with _timed("extract"):
        raw = extract_dataset(cfg)
    logger.info(
        "Extracted train=%d test=%d labels=%d", len(raw.train), len(raw.test), len(raw.label_names)
    )

    with _timed("transform"):
        transformed = transform_dataset(raw, val_fraction=cfg.val_fraction, seed=cfg.seed)
    _log_steps(transformed.steps)
    _log_class_balance(transformed.dataset)

    with _timed("load"):
        return load_dataset(
            engine,
            transformed.dataset,
            source_name=cfg.dataset_name,
            source_revision=cfg.dataset_revision,
        )


def _require_schema(engine: Engine) -> None:
    """Every table and column ETL writes must exist, so a partly applied migration is caught here.

    ETL never creates tables itself: the schema belongs to Alembic. Derived from the ORM models
    rather than hard-coded, so it cannot drift from them.
    """
    inspector = inspect(engine)
    missing: list[str] = []
    for model in (DatasetVersion, Intent, Sample):
        table = Base.metadata.tables[model.__tablename__]
        if not inspector.has_table(table.name):
            missing.append(table.name)
            continue
        present = {column["name"] for column in inspector.get_columns(table.name)}
        missing += [
            f"{table.name}.{column.name}" for column in table.columns if column.name not in present
        ]
    if missing:
        raise EtlError(
            f"Database schema is missing or outdated ({', '.join(missing)}): "
            "run `alembic upgrade head` before the ETL"
        )


def _log_steps(steps: list[StepStats]) -> None:
    for step in steps:
        logger.info(
            "Step %-32s in=%-6d out=%-6d dropped=%d",
            step.step,
            step.rows_in,
            step.rows_out,
            step.dropped,
        )


def _log_class_balance(dataset: CleanDataset) -> None:
    for split in Split:
        counts = class_counts(dataset.rows, split)
        logger.info(
            "Split %-5s rows=%-6d classes=%d min=%d max=%d imbalance=%.2f",
            split.value,
            sum(counts.values()),
            len(counts),
            min(counts.values()),
            max(counts.values()),
            imbalance_ratio(counts),
        )
        if split is Split.TRAIN:  # the imbalance that matters for fine-tuning; val/test mirror it
            logger.debug(
                "Per-class counts train: %s",
                {dataset.label_names[i]: n for i, n in sorted(counts.items())},
            )
