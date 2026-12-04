"""Pick the best run, register it, evaluate it once on test, export it for serving."""

import json
import shutil
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.transformers as mlflow_transformers
import numpy as np
from mlflow import MlflowClient
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from ml_service.config import Settings
from ml_service.db.models import Split
from ml_service.db.session import create_db_engine
from ml_service.train.data import SplitData, TokenizedDataset, load_split_data
from ml_service.train.errors import TrainingError
from ml_service.train.metrics import classification_metrics
from ml_service.train.tracking import BEST_METRIC, MODEL_URI_TAG, configure_mlflow
from ml_service.train.trainer import EVAL_BATCH_SIZE

logger = getLogger(__name__)

CHAMPION_ALIAS = "champion"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class Promotion:
    registered_model: str
    version: str
    run_id: str
    export_path: Path
    val_macro_f1: float
    test_macro_f1: float


def promote(settings: Settings) -> Promotion:
    """Select by validation macro-F1 among comparable runs, then touch the test split once."""
    cfg = settings.training
    configure_mlflow(settings.mlflow)
    engine = create_db_engine(settings.database.path)
    try:
        test = load_split_data(engine, cfg, (Split.TEST,))
    finally:
        engine.dispose()

    client = MlflowClient()
    best = _best_run(client, settings, test.info.version_hash)
    run_id = best.info.run_id
    val_f1 = best.data.metrics[BEST_METRIC]
    logger.info("Best run %s (%s): %s=%.4f", run_id, best.info.run_name, BEST_METRIC, val_f1)

    model_uri = best.data.tags[MODEL_URI_TAG]
    # typed as a Pipeline by the stubs, but return_type="components" gives a dict
    components: dict = mlflow_transformers.load_model(model_uri, return_type="components")  # pyright: ignore[reportAssignmentType]
    model, tokenizer = components["model"], components["tokenizer"]
    test_metrics = _evaluate_on_test(model, tokenizer, test)
    logger.info("Test split (evaluated once): %s", test_metrics)

    name = settings.mlflow.registered_model_name
    registered = mlflow.register_model(
        model_uri,
        name,
        tags={
            "data.version_hash": test.info.version_hash,
            "data.source_revision": test.info.source_revision,
            "base_model.revision": settings.model.revision,
            "run_id": run_id,
            "val_macro_f1": f"{val_f1:.4f}",
            "test_macro_f1": f"{test_metrics['macro_f1']:.4f}",
        },
    )
    version = str(registered.version)  # an int in the returned object
    client.set_registered_model_alias(name, CHAMPION_ALIAS, version)
    for metric, value in test_metrics.items():
        client.log_metric(run_id, f"test_{metric}", value)

    export_path = cfg.export_dir / name / version
    _export(
        export_path,
        model,
        tokenizer,
        manifest={
            "registered_model": name,
            "version": version,
            "alias": CHAMPION_ALIAS,
            "run_id": run_id,
            "run_name": best.info.run_name,
            "data_version": test.info.version_hash,
            "base_model": settings.model.name,
            "base_model_revision": settings.model.revision,
            "val_macro_f1": val_f1,
            "test_metrics": test_metrics,
            "intent_names": test.intent_names,
        },
    )
    logger.info(
        "Registered %s v%s (alias %s), exported to %s",
        name,
        version,
        CHAMPION_ALIAS,
        export_path,
    )
    return Promotion(name, version, run_id, export_path, val_f1, test_metrics["macro_f1"])


def _best_run(client: MlflowClient, settings: Settings, data_version: str):
    """Highest validation macro-F1 among finished runs that used the same data and sample cap."""
    experiment = client.get_experiment_by_name(settings.mlflow.experiment_name)
    if experiment is None:
        raise TrainingError(f"MLflow experiment {settings.mlflow.experiment_name!r} does not exist")
    cap = settings.training.max_samples_per_split
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED'"
            f" and tags.`data.version_hash` = '{data_version}'"
            f" and params.max_samples_per_split = '{cap}'"
        ),
        order_by=[f"metrics.{BEST_METRIC} DESC"],
        max_results=1,
    )
    if not runs:
        raise TrainingError(
            f"No finished run for data version {data_version} with max_samples_per_split={cap}: "
            "run the experiments first"
        )
    return runs[0]


def _evaluate_on_test(model, tokenizer, test: SplitData) -> dict[str, float]:
    dataset = TokenizedDataset(test.splits[Split.TEST], tokenizer)
    with TemporaryDirectory(prefix="evaluation-") as tmp:
        args = TrainingArguments(
            output_dir=tmp,
            per_device_eval_batch_size=EVAL_BATCH_SIZE,
            report_to="none",
            disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tokenizer))
        predictions = trainer.predict(dataset).predictions
    labels = np.array([item["labels"] for item in dataset])
    return classification_metrics(np.argmax(predictions, axis=-1), labels)


def _export(target: Path, model, tokenizer, manifest: dict) -> None:
    """Write a self-contained model directory; serving loads it without MLflow.

    Built next to the target and renamed into place, so a reader never sees a half-written model.
    """
    staging = target.with_name(f"{target.name}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    model.save_pretrained(staging)
    tokenizer.save_pretrained(staging)
    (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
