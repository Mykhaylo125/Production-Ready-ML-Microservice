"""Load an exported model directory and run single-text inference on it."""

import gc
import json
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Protocol

import torch
from pydantic import ValidationError
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel
from transformers.utils import logging as hf_logging

from ml_service.api.errors import InferenceError, StartupError
from ml_service.config import DevicePreference
from ml_service.manifest import MANIFEST_NAME, Manifest

logger = getLogger(__name__)

WARMUP_TEXT = "warm up"


@dataclass(frozen=True)
class RawPrediction:
    intent_id: int
    intent: str
    confidence: float


class Classifier(Protocol):
    """What the API needs from a model; tests substitute a fake."""

    manifest: Manifest
    device: str

    def predict(self, text: str) -> RawPrediction: ...

    def close(self) -> None: ...


def resolve_device(preference: DevicePreference) -> str:
    if preference == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if preference == "mps" and not torch.backends.mps.is_available():
        raise StartupError("serving.device is 'mps' but the Apple GPU backend is not available")
    return preference


class IntentClassifier:
    """The fine-tuned model, loaded once and used read-only."""

    def __init__(
        self, model_dir: Path, expected_version: str, device_preference: DevicePreference
    ) -> None:
        self.manifest = _read_manifest(model_dir)
        if self.manifest.version != expected_version:
            raise StartupError(
                f"{model_dir} holds version {self.manifest.version!r} but the config pins "
                f"{expected_version!r}"
            )
        self.device = resolve_device(device_preference)
        # the weight-loading progress bar writes raw text to stderr, which breaks JSON log lines
        hf_logging.disable_progress_bar()
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self._check_head(model, model_dir)
        self._model = model.to(self.device).eval()  # pyright: ignore[reportArgumentType]
        # the model's own limit, not the tokenizer config's: longer input would crash the forward
        self._max_length: int = model.config.max_position_embeddings
        self.predict(WARMUP_TEXT)  # first call pays one-off setup costs (e.g. MPS kernels)
        logger.info(
            "Loaded %s v%s (run %s, data %s, base %s@%s) on %s",
            self.manifest.registered_model,
            self.manifest.version,
            self.manifest.run_id,
            self.manifest.data_version[:12],
            self.manifest.base_model,
            self.manifest.base_model_revision[:12],
            self.device,
        )

    def _check_head(self, model: PreTrainedModel, model_dir: Path) -> None:
        # the base pretrained checkpoint has no 77-way head: matching labels prove this directory
        # holds the fine-tuned classifier that the manifest describes
        names = self.manifest.intent_names
        config = model.config
        if config.num_labels != len(names) or config.id2label != dict(enumerate(names)):
            raise StartupError(
                f"{model_dir}: the model's labels do not match the manifest's {len(names)} intents"
            )

    def predict(self, text: str) -> RawPrediction:
        """Synchronous and CPU/GPU bound: call it from a worker thread, never the event loop."""
        try:
            encoded = self._tokenizer(
                text, truncation=True, max_length=self._max_length, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                logits = self._model(**encoded).logits[0]
            confidence, index = torch.softmax(logits, dim=-1).max(dim=-1)
        except (RuntimeError, ValueError) as exc:
            raise InferenceError("The model failed to process the input") from exc
        return RawPrediction(int(index), self.manifest.intent_names[int(index)], float(confidence))

    def close(self) -> None:
        """Drop the weights and, on the GPU, hand cached memory back to the system."""
        del self._model
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        logger.info("Model released")


def _read_manifest(model_dir: Path) -> Manifest:
    path = model_dir / MANIFEST_NAME
    try:
        return Manifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise StartupError(
            f"No exported model at {model_dir} (missing {MANIFEST_NAME}): run promote first"
        ) from exc
    except (json.JSONDecodeError, ValidationError) as exc:
        raise StartupError(f"Invalid {path}: {exc}") from exc
