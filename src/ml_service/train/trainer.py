"""Hugging Face Trainer setup. The Trainer owns the loop, optimizer, schedule, clipping and
best-epoch selection; this module only maps our config onto it and adds the weighted loss."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import (
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from ml_service.config import ExperimentSettings, TrainingSettings
from ml_service.train.data import TokenizedDataset
from ml_service.train.metrics import SELECTION_METRIC, compute_metrics

LOGGING_STEPS = 20
EVAL_BATCH_SIZE = 64  # evaluation keeps no gradients, so it affords bigger batches than training

LossFunc = Callable[..., torch.Tensor]


def weighted_cross_entropy(weights: torch.Tensor) -> LossFunc:
    """Class-weighted CE, L = sum_i w_{y_i} * -log softmax(z_i)_{y_i} / sum_i w_{y_i}.

    Trainer's `compute_loss_func` hook: called with the model outputs and the labels.
    """

    def loss_func(outputs: Any, labels: torch.Tensor, **_: object) -> torch.Tensor:
        return cross_entropy(outputs.logits, labels, weight=weights.to(outputs.logits.device))

    return loss_func


def build_training_args(
    experiment: ExperimentSettings, cfg: TrainingSettings, output_dir: Path
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=experiment.learning_rate,
        weight_decay=cfg.weight_decay,  # AdamW, applied to weights but not biases/LayerNorm
        lr_scheduler_type="linear",
        warmup_steps=cfg.warmup_ratio,  # a float below 1 means a share of the total steps
        max_grad_norm=cfg.max_grad_norm,
        seed=cfg.seed,
        data_seed=cfg.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,  # restores the best epoch's weights after training
        metric_for_best_model=SELECTION_METRIC,
        greater_is_better=True,
        logging_steps=LOGGING_STEPS,
        report_to="none",  # metrics go to MLflow through MlflowMetricsCallback instead
        disable_tqdm=True,
    )


def build_trainer(
    model: PreTrainedModel,
    args: TrainingArguments,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: TokenizedDataset,
    eval_dataset: TokenizedDataset,
    callbacks: list[TrainerCallback],
    class_weights: torch.Tensor | None,
) -> Trainer:
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),  # pads each batch to its longest item
        compute_metrics=compute_metrics,
        compute_loss_func=None if class_weights is None else weighted_cross_entropy(class_weights),
        callbacks=callbacks,
    )


def predict_classes(trainer: Trainer, dataset: TokenizedDataset) -> np.ndarray:
    """Predicted intent id for every sample (argmax over the logits)."""
    return np.argmax(trainer.predict(dataset).predictions, axis=-1)
