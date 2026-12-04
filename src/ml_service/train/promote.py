"""Pick the best run, register it, evaluate it once on test, export it for serving."""

import json
import shutil
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import mlflow.transformers as mlflow_transformers
from mlflow import MlflowClient
from mlflow.entities import Run
from transformers import (
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from ml_service.config import Settings
from ml_service.db.models import Split
from ml_service.manifest import MANIFEST_NAME, Manifest
from ml_service.train.data import DatasetInfo, SplitData, TokenizedDataset, read_split_data
from ml_service.train.errors import TrainingError
from ml_service.train.metrics import SELECTION_METRIC, classification_metrics
from ml_service.train.tracking import BEST_METRIC, MODEL_URI_TAG, configure_mlflow
from ml_service.train.trainer import EVAL_BATCH_SIZE, predict_classes

logger = getLogger(__name__)

CHAMPION_ALIAS = "champion"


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
    configure_mlflow(settings.mlflow)
    test_data = read_split_data(settings, (Split.TEST,))
    client = MlflowClient()

    best = _best_run(client, settings, test_data.info.version_hash)
    val_f1 = _val_macro_f1(best)
    logger.info(
        "Best run %s (%s): %s=%.4f", best.info.run_id, best.info.run_name, BEST_METRIC, val_f1
    )
    model_uri = _model_uri(best)
    model, tokenizer = _load_model(model_uri)
    test_metrics = _evaluate_on_test(model, tokenizer, test_data)
    logger.info("Test split (evaluated once): %s", test_metrics)

    version = _register(settings, best, model_uri, test_data.info, test_metrics)
    name = settings.mlflow.registered_model_name
    export_path = settings.training.export_dir / name / version
    manifest = Manifest(
        registered_model=name,
        version=version,
        run_id=best.info.run_id,
        run_name=best.info.run_name,
        data_version=test_data.info.version_hash,
        base_model=settings.model.name,
        base_model_revision=settings.model.revision,
        val_macro_f1=val_f1,
        test_metrics=test_metrics,
        intent_names=test_data.intent_names,
    )
    # the artifact must exist before the registry advertises it: the alias moves last
    _export(export_path, model, tokenizer, manifest.model_dump())
    _publish(client, name, version, best.info.run_id, test_metrics)
    logger.info(
        "Registered %s v%s (alias %s), exported to %s", name, version, CHAMPION_ALIAS, export_path
    )
    return Promotion(
        name, version, best.info.run_id, export_path, val_f1, test_metrics[SELECTION_METRIC]
    )


def _best_run(client: MlflowClient, settings: Settings, data_version: str) -> Run:
    """Highest validation macro-F1 among finished runs that used the same data and sample cap."""
    experiment = client.get_experiment_by_name(settings.mlflow.experiment_name)
    if experiment is None:
        raise TrainingError(f"MLflow experiment {settings.mlflow.experiment_name!r} does not exist")
    cap = settings.training.max_samples_per_split
    # data_version is a hex digest from our own database and cap an int or None: nothing here
    # comes from a user, so the f-string filter cannot be injected into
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


def _val_macro_f1(run: Run) -> float:
    value = run.data.metrics.get(BEST_METRIC)
    if value is None:
        raise TrainingError(f"Run {run.info.run_id} has no {BEST_METRIC} metric")
    return value


def _model_uri(run: Run) -> str:
    uri = run.data.tags.get(MODEL_URI_TAG)
    if uri is None:
        raise TrainingError(f"Run {run.info.run_id} has no {MODEL_URI_TAG} tag: no logged model")
    return uri


def _load_model(model_uri: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    # typed as a Pipeline by the stubs, but return_type="components" gives a dict
    components: dict[str, Any] = mlflow_transformers.load_model(  # pyright: ignore[reportAssignmentType]
        model_uri, return_type="components"
    )
    return components["model"], components["tokenizer"]


def _evaluate_on_test(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, test_data: SplitData
) -> dict[str, float]:
    dataset = TokenizedDataset(test_data.splits[Split.TEST], tokenizer)
    with TemporaryDirectory(prefix="evaluation-") as output_dir:
        args = TrainingArguments(
            output_dir=output_dir,
            per_device_eval_batch_size=EVAL_BATCH_SIZE,
            report_to="none",
            disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tokenizer))
        predicted = predict_classes(trainer, dataset)
    return classification_metrics(predicted, dataset.labels)


def _register(
    settings: Settings,
    run: Run,
    model_uri: str,
    dataset: DatasetInfo,
    test_metrics: dict[str, float],
) -> str:
    """New model version tagged with its lineage; it is not the champion yet."""
    name = settings.mlflow.registered_model_name
    registered = mlflow.register_model(
        model_uri,
        name,
        tags={
            "data.version_hash": dataset.version_hash,
            "data.source_revision": dataset.source_revision,
            "base_model.revision": settings.model.revision,
            "run_id": run.info.run_id,
            "val_macro_f1": f"{_val_macro_f1(run):.4f}",
            "test_macro_f1": f"{test_metrics[SELECTION_METRIC]:.4f}",
        },
    )
    return str(registered.version)  # an int in the returned object


def _publish(
    client: MlflowClient, name: str, version: str, run_id: str, test_metrics: dict[str, float]
) -> None:
    """Make the exported version the champion and record its test metrics on the source run."""
    client.set_registered_model_alias(name, CHAMPION_ALIAS, version)
    for metric, value in test_metrics.items():
        client.log_metric(run_id, f"test_{metric}", value)


def _export(
    target: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    manifest: dict[str, Any],
) -> None:
    """Write a self-contained, immutable model directory; serving loads it without MLflow.

    A version's directory is never replaced: serving pins an exact version, so changing its bytes
    would silently change what that pin means. Built next to the target and renamed into place
    (atomic on one filesystem), so a reader never sees a half-written model.
    """
    if target.exists():
        raise TrainingError(
            f"Export directory {target} already exists and exported versions are immutable; "
            "it is probably left over from an earlier registry, remove it and run promote again"
        )
    staging = target.with_name(f"{target.name}.tmp")
    shutil.rmtree(staging, ignore_errors=True)  # debris of an earlier failed export
    staging.mkdir(parents=True)
    try:
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
