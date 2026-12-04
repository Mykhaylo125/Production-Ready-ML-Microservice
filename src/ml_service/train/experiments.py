"""Run the configured experiments, each as one tracked MLflow run."""

import gc
import time
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase, Trainer, set_seed

from ml_service.config import ExperimentSettings, Settings
from ml_service.db.models import Split
from ml_service.train.data import SplitData, TokenizedDataset, class_weights, read_split_data
from ml_service.train.errors import TrainingError
from ml_service.train.metrics import SELECTION_METRIC, per_class_report_csv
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
from ml_service.train.trainer import build_trainer, build_training_args, predict_classes

logger = getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    name: str
    run_id: str
    best_val_macro_f1: float
    best_epoch: int


@dataclass(frozen=True)
class _SharedInputs:
    """What every experiment of one invocation reuses: data, tokenizer, tokenized datasets."""

    settings: Settings
    split_data: SplitData
    tokenizer: PreTrainedTokenizerBase
    train: TokenizedDataset
    val: TokenizedDataset

    @property
    def max_token_len(self) -> int:
        return max(self.train.max_token_len, self.val.max_token_len)


def select_experiments(settings: Settings, names: list[str] | None) -> list[ExperimentSettings]:
    configured = settings.training.experiments
    if not names:
        return configured
    by_name = {experiment.name: experiment for experiment in configured}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise TrainingError(f"Unknown experiment(s) {unknown}, configured: {list(by_name)}")
    return [by_name[name] for name in names]


def run_experiments(settings: Settings, names: list[str] | None = None) -> list[RunResult]:
    experiments = select_experiments(settings, names)
    inputs = _prepare_inputs(settings)
    configure_mlflow(settings.mlflow)
    results = []
    for experiment in experiments:
        results.append(_run_one(inputs, experiment))
        gc.collect()  # drop the previous model before the next one is loaded
    return results


def _prepare_inputs(settings: Settings) -> _SharedInputs:
    split_data = read_split_data(settings, (Split.TRAIN, Split.VAL))
    tokenizer = AutoTokenizer.from_pretrained(settings.model.name, revision=settings.model.revision)
    inputs = _SharedInputs(
        settings=settings,
        split_data=split_data,
        tokenizer=tokenizer,
        train=TokenizedDataset(split_data.splits[Split.TRAIN], tokenizer),
        val=TokenizedDataset(split_data.splits[Split.VAL], tokenizer),
    )
    logger.info(
        "Tokenized train=%d val=%d, longest sample=%d tokens (model limit %d)",
        len(inputs.train),
        len(inputs.val),
        inputs.max_token_len,
        tokenizer.model_max_length,
    )
    return inputs


def _run_one(inputs: _SharedInputs, experiment: ExperimentSettings) -> RunResult:
    settings, split_data = inputs.settings, inputs.split_data
    cfg = settings.training
    # seeded right before the head is created, so every experiment starts from identical weights
    set_seed(cfg.seed)
    model = load_model(settings.model, split_data.intent_names)
    apply_strategy(model, experiment.strategy)
    trainable, total = count_parameters(model)
    weights = (
        class_weights(split_data.splits[Split.TRAIN], len(split_data.intent_names))
        if experiment.imbalance == "weighted_ce"
        else None
    )
    logger.info(
        "Experiment %s: strategy=%s lr=%g imbalance=%s trainable=%d/%d",
        experiment.name,
        experiment.strategy,
        experiment.learning_rate,
        experiment.imbalance,
        trainable,
        total,
    )

    with TemporaryDirectory(prefix="checkpoints-") as checkpoint_dir:
        args = build_training_args(experiment, cfg, Path(checkpoint_dir))
        trainer = build_trainer(
            model,
            args,
            inputs.tokenizer,
            inputs.train,
            inputs.val,
            [MlflowMetricsCallback()],
            weights,
        )
        with mlflow.start_run(run_name=experiment.name) as run:
            mlflow.log_params(
                run_params(
                    experiment,
                    cfg,
                    settings.model,
                    split_data.info,
                    trainable_params=trainable,
                    total_params=total,
                    max_token_len=inputs.max_token_len,
                    device=str(args.device),
                )
            )
            mlflow.set_tags(run_tags(settings.model, split_data.info))

            started = time.perf_counter()
            trainer.train()
            train_seconds = time.perf_counter() - started

            result = _log_outcome(run.info.run_id, experiment, trainer, model, inputs)
            mlflow.log_metric("train_seconds", train_seconds)
    logger.info(
        "Experiment %s done in %.0fs: %s=%.4f at epoch %d (run %s)",
        experiment.name,
        train_seconds,
        BEST_METRIC,
        result.best_val_macro_f1,
        result.best_epoch,
        result.run_id,
    )
    return result


def _log_outcome(
    run_id: str,
    experiment: ExperimentSettings,
    trainer: Trainer,
    model: PreTrainedModel,
    inputs: _SharedInputs,
) -> RunResult:
    """Summary metrics and artifacts, logged while the run is still active."""
    best_metric = trainer.state.best_metric
    if best_metric is None:
        raise TrainingError(f"Experiment {experiment.name} produced no evaluation result")
    eval_key = f"eval_{SELECTION_METRIC}"
    evaluations = [entry for entry in trainer.state.log_history if eval_key in entry]
    best_epoch = round(max(evaluations, key=lambda entry: entry[eval_key])["epoch"])

    intent_names = inputs.split_data.intent_names
    # `model` holds the best epoch's weights here: load_best_model_at_end restores them in place
    predicted = predict_classes(trainer, inputs.val)
    mlflow.log_text(
        per_class_report_csv(predicted, inputs.val.labels, intent_names), "val_per_class_report.csv"
    )
    mlflow.log_dict({str(i): name for i, name in enumerate(intent_names)}, "label_map.json")
    mlflow.log_metrics({BEST_METRIC: best_metric, "best_epoch": best_epoch})

    model_info = log_transformers_model(model, inputs.tokenizer)
    mlflow.set_tag(MODEL_URI_TAG, model_info.model_uri)
    return RunResult(experiment.name, run_id, best_metric, best_epoch)
