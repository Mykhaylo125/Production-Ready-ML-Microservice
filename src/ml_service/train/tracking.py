"""MLflow side of a run: client setup, what gets logged as params/tags, the model artifact."""

from importlib.metadata import version as package_version
from typing import Any

import mlflow
import mlflow.transformers as mlflow_transformers
from mlflow.models.model import ModelInfo
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from ml_service.config import ExperimentSettings, MlflowSettings, ModelSettings, TrainingSettings
from ml_service.train.data import DatasetInfo

MODEL_ARTIFACT_NAME = "model"
MODEL_URI_TAG = "model_uri"
BEST_METRIC = "best_val_macro_f1"


def configure_mlflow(cfg: MlflowSettings) -> None:
    """Point the client at the tracking server explicitly, not through MLFLOW_TRACKING_URI."""
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)


def run_params(
    experiment: ExperimentSettings,
    cfg: TrainingSettings,
    base_model: ModelSettings,
    dataset: DatasetInfo,
    *,
    trainable_params: int,
    total_params: int,
    max_token_len: int,
    device: str,
) -> dict[str, Any]:
    return {
        "strategy": experiment.strategy,
        "learning_rate": experiment.learning_rate,
        "imbalance_method": experiment.imbalance,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "max_grad_norm": cfg.max_grad_norm,
        "seed": cfg.seed,
        "max_samples_per_split": cfg.max_samples_per_split,
        "max_token_len": max_token_len,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "device": device,
        "base_model": base_model.name,
        "base_model_revision": base_model.revision,
        "data_version": dataset.version_hash,
    }


def run_tags(base_model: ModelSettings, dataset: DatasetInfo) -> dict[str, str]:
    """Tags are searchable and shown in the UI; this is the answer to 'what data trained this'."""
    return {
        "stage": "experiment",
        "data.version_hash": dataset.version_hash,
        "data.source_revision": dataset.source_revision,
        "data.rows_train": str(dataset.rows["train"]),
        "data.rows_val": str(dataset.rows["val"]),
        "base_model.revision": base_model.revision,
    }


class MlflowMetricsCallback(TrainerCallback):
    """Streams the Trainer's logs (loss, grad norm, lr, eval metrics) into the active run."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        numeric = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, int | float)}
        if "loss" in numeric:
            numeric["train_loss"] = numeric.pop("loss")
        if numeric:
            mlflow.log_metrics(numeric, step=state.global_step)


def log_transformers_model(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ModelInfo:
    """Log model + tokenizer as an MLflow transformers model; artifacts upload via the server."""
    # .cpu(), not .to(): transformers wraps `to` with functools.wraps, which hides the signature
    model.cpu()  # the saved weights must not depend on the training device
    return mlflow_transformers.log_model(
        transformers_model={"model": model, "tokenizer": tokenizer},
        name=MODEL_ARTIFACT_NAME,
        task="text-classification",
        # given explicitly: MLflow's own inference would demand packages we do not use (torchvision)
        pip_requirements=[
            f"torch=={package_version('torch')}",
            f"transformers=={package_version('transformers')}",
        ],
    )
