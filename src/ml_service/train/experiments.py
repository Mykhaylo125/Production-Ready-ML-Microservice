"""Run the configured experiments, each as one tracked MLflow run."""

import gc
import time
from dataclasses import dataclass
from logging import getLogger
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerBase, set_seed

from ml_service.config import ExperimentSettings, Settings
from ml_service.db.models import Split
from ml_service.db.session import create_db_engine
from ml_service.train.data import SplitData, TokenizedDataset, class_weights, load_split_data
from ml_service.train.errors import TrainingError
from ml_service.train.metrics import per_class_report_csv
from ml_service.train.model import apply_strategy, count_parameters, load_model
from ml_service.train.tracking import (
    BEST_METRIC,
    MODEL_URI_TAG,
    MlflowMetricsCallback,
    configure_mlflow,
    log_transformers_model,
    run_params,
    run_tags,
)
from ml_service.train.trainer import build_trainer, build_training_args

logger = getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    name: str
    run_id: str
    best_val_macro_f1: float
    best_epoch: int


def select_experiments(settings: Settings, names: list[str] | None) -> list[ExperimentSettings]:
    configured = settings.training.experiments
    if not names:
        return configured
    by_name = {e.name: e for e in configured}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise TrainingError(f"Unknown experiment(s) {unknown}, configured: {list(by_name)}")
    return [by_name[n] for n in names]


def run_experiments(settings: Settings, names: list[str] | None = None) -> list[RunResult]:
    experiments = select_experiments(settings, names)
    engine = create_db_engine(settings.database.path)
    try:
        data = load_split_data(engine, settings.training, (Split.TRAIN, Split.VAL))
    finally:
        engine.dispose()

    model_cfg = settings.model
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.name, revision=model_cfg.revision)
    train_ds = TokenizedDataset(data.splits[Split.TRAIN], tokenizer)
    val_ds = TokenizedDataset(data.splits[Split.VAL], tokenizer)
    logger.info(
        "Tokenized train=%d val=%d, longest sample=%d tokens (model limit %d)",
        len(train_ds),
        len(val_ds),
        max(train_ds.max_token_len, val_ds.max_token_len),
        tokenizer.model_max_length,
    )

    configure_mlflow(settings.mlflow)
    results = []
    for exp in experiments:
        results.append(_run_one(settings, exp, data, tokenizer, train_ds, val_ds))
        gc.collect()  # drop the previous model before the next one is loaded
    return results


def _run_one(
    settings: Settings,
    exp: ExperimentSettings,
    data: SplitData,
    tokenizer: PreTrainedTokenizerBase,
    train_ds: TokenizedDataset,
    val_ds: TokenizedDataset,
) -> RunResult:
    cfg = settings.training
    # seeded right before the head is created, so every experiment starts from identical weights
    set_seed(cfg.seed)
    model = load_model(settings.model, data.intent_names)
    apply_strategy(model, exp.strategy)
    trainable, total = count_parameters(model)
    weights = (
        class_weights(data.splits[Split.TRAIN], len(data.intent_names))
        if exp.imbalance == "weighted_ce"
        else None
    )
    logger.info(
        "Experiment %s: strategy=%s lr=%g imbalance=%s trainable=%d/%d",
        exp.name,
        exp.strategy,
        exp.learning_rate,
        exp.imbalance,
        trainable,
        total,
    )

    with TemporaryDirectory(prefix="checkpoints-") as checkpoint_dir:
        args = build_training_args(exp, cfg, checkpoint_dir)  # pyright: ignore[reportArgumentType]
        trainer = build_trainer(
            model, args, tokenizer, train_ds, val_ds, [MlflowMetricsCallback()], weights
        )
        with mlflow.start_run(run_name=exp.name) as run:
            mlflow.log_params(
                run_params(
                    exp,
                    cfg,
                    settings.model,
                    data.info,
                    trainable_params=trainable,
                    total_params=total,
                    max_token_len=max(train_ds.max_token_len, val_ds.max_token_len),
                    device=str(args.device),
                )
            )
            mlflow.set_tags(run_tags(settings.model, data.info))

            started = time.perf_counter()
            trainer.train()
            train_seconds = time.perf_counter() - started

            result = _log_outcome(run.info.run_id, exp, trainer, tokenizer, val_ds, data)
            mlflow.log_metric("train_seconds", train_seconds)
    logger.info(
        "Experiment %s done in %.0fs: %s=%.4f at epoch %d (run %s)",
        exp.name,
        train_seconds,
        BEST_METRIC,
        result.best_val_macro_f1,
        result.best_epoch,
        result.run_id,
    )
    return result


def _log_outcome(run_id, exp, trainer, tokenizer, val_ds, data) -> RunResult:
    """Summary metrics and artifacts, logged while the run is still active."""
    best_metric = trainer.state.best_metric
    if best_metric is None:
        raise TrainingError(f"Experiment {exp.name} produced no evaluation result")
    evals = [e for e in trainer.state.log_history if "eval_macro_f1" in e]
    best_epoch = round(max(evals, key=lambda e: e["eval_macro_f1"])["epoch"])

    # trainer.model holds the best epoch's weights here (load_best_model_at_end)
    predicted = np.argmax(trainer.predict(val_ds).predictions, axis=-1)
    labels = np.array([item["labels"] for item in val_ds])
    mlflow.log_text(
        per_class_report_csv(predicted, labels, data.intent_names), "val_per_class_report.csv"
    )
    mlflow.log_dict({str(i): n for i, n in enumerate(data.intent_names)}, "label_map.json")
    mlflow.log_metrics({BEST_METRIC: best_metric, "best_epoch": best_epoch})

    model_info = log_transformers_model(trainer.model, tokenizer)
    mlflow.set_tag(MODEL_URI_TAG, model_info.model_uri)
    return RunResult(exp.name, run_id, best_metric, best_epoch)
