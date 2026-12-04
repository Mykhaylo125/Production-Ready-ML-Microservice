"""Evaluation metrics. Macro-F1 averages per-class F1, so each of the 77 intents counts equally
regardless of its size; accuracy alone would let the big classes hide failures on small ones."""

import csv
import io
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import EvalPrediction

# the metric that picks the best epoch and the best run; Trainer reports it as eval_<name>
SELECTION_METRIC = "macro_f1"


def compute_metrics(prediction: EvalPrediction) -> dict[str, float]:
    """Trainer hook; the keys become eval_accuracy / eval_macro_f1 in the logs."""
    logits = np.asarray(prediction.predictions)
    return classification_metrics(np.argmax(logits, axis=-1), np.asarray(prediction.label_ids))


def classification_metrics(predicted: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        SELECTION_METRIC: float(
            f1_score(labels, predicted, average="macro", zero_division=0)  # pyright: ignore[reportArgumentType]
        ),
    }


def per_class_report_csv(
    predicted: np.ndarray, labels: np.ndarray, intent_names: Sequence[str]
) -> str:
    """Per-intent precision/recall/F1/support as CSV text, for logging as a run artifact."""
    ids = list(range(len(intent_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predicted,
        labels=ids,
        zero_division=0,  # pyright: ignore[reportArgumentType]
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["intent_id", "intent", "precision", "recall", "f1", "support"])
    for i, name in enumerate(intent_names):
        row = [precision[i], recall[i], f1[i]]  # pyright: ignore[reportIndexIssue]
        writer.writerow([i, name, *(f"{v:.4f}" for v in row), support[i]])  # pyright: ignore[reportOptionalSubscript]
    return buffer.getvalue()
