"""Shared fakes for the API tests."""

import time

from ml_service.api.classifier import RawPrediction
from ml_service.manifest import Manifest
from tests.helpers.train import INTENT_NAMES

PREDICT = "/api/v1/predict"


def make_manifest(version: str = "2", intent_names: list[str] | None = None) -> Manifest:
    return Manifest(
        registered_model="banking-intent-classifier",
        version=version,
        run_id="run123",
        run_name="full_ft",
        data_version="f" * 64,
        base_model="distilbert/distilbert-base-uncased",
        base_model_revision="a" * 40,
        val_macro_f1=0.9,
        test_metrics={"accuracy": 0.91, "macro_f1": 0.92},
        intent_names=intent_names or list(INTENT_NAMES),
    )


class FakeClassifier:
    """Answers `alpha` with a fixed confidence after an optional delay, or raises `error`."""

    device = "cpu"

    def __init__(
        self, confidence: float = 0.9, delay: float = 0.0, error: Exception | None = None
    ) -> None:
        self.manifest = make_manifest()
        self._confidence = confidence
        self._delay = delay
        self._error = error
        self.closed = False
        self.calls = 0

    def predict(self, text: str) -> RawPrediction:
        self.calls += 1
        time.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return RawPrediction(0, INTENT_NAMES[0], self._confidence)

    def close(self) -> None:
        self.closed = True
