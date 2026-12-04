"""The shared objects handlers use, built at startup and released at shutdown."""

from dataclasses import dataclass

from sqlalchemy import Engine

from ml_service.api.classifier import Classifier
from ml_service.api.inference import InferenceRunner
from ml_service.config import Settings


@dataclass(frozen=True)
class Services:
    settings: Settings
    classifier: Classifier
    runner: InferenceRunner
    engine: Engine
    intent_ids: dict[str, int]
