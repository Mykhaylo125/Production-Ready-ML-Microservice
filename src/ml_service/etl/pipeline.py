"""Orchestration: extract -> transform -> version -> load, with row counts and timings logged."""

import time
from collections.abc import Generator
from contextlib import contextmanager
from logging import getLogger

from sqlalchemy import Engine, inspect

from ml_service.config import Settings
from ml_service.db.models import DatasetVersion, Split
from ml_service.db.session import create_db_engine
from ml_service.etl.errors import EtlError
from ml_service.etl.extract import extract
from ml_service.etl.load import LoadResult, load_dataset
from ml_service.etl.transform import (
    CleanDataset,
    StepStats,
    class_counts,
    imbalance_ratio,
    transform,
)
from ml_service.etl.versioning import compute_version_hash

logger = getLogger(__name__)


@contextmanager
def _timed(stage: str) -> Generator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("Stage %s took %.2fs", stage, time.perf_counter() - start)


def run_etl(settings: Settings) -> LoadResult:
    run_start = time.perf_counter()
    etl = settings.etl
    engine = create_db_engine(settings.database.path)
    try:
        _require_schema(engine)
        logger.info("ETL start: dataset=%s revision=%s", etl.dataset_name, etl.dataset_revision)

        with _timed("extract"):
            raw = extract(etl)
        logger.info(
            "Extracted train=%d test=%d labels=%d",
            len(raw.train),
            len(raw.test),
            len(raw.label_names),
        )

        with _timed("transform"):
            result = transform(raw, val_fraction=etl.val_fraction, seed=etl.seed)
        _log_transform(result.steps, result.dataset)

        version_hash = compute_version_hash(result.dataset)
        with _timed("load"):
            loaded = load_dataset(
                engine,
                result.dataset,
                version_hash,
                source_name=etl.dataset_name,
                source_revision=etl.dataset_revision,
            )
    finally:
        engine.dispose()

    logger.info(
        "ETL done in %.2fs: version=%s rows=%d action=%s",
        time.perf_counter() - run_start,
        loaded.version_hash,
        loaded.row_count,
        "loaded" if loaded.inserted else "skipped (already loaded)",
    )
    return loaded


def _require_schema(engine: Engine) -> None:
    # ETL never creates tables itself: the schema belongs to Alembic
    if not inspect(engine).has_table(DatasetVersion.__tablename__):
        raise EtlError("Database schema is missing: run `alembic upgrade head` before the ETL")


def _log_transform(steps: list[StepStats], dataset: CleanDataset) -> None:
    for step in steps:
        logger.info(
            "Step %-32s in=%-6d out=%-6d dropped=%d",
            step.step,
            step.rows_in,
            step.rows_out,
            step.dropped,
        )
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
