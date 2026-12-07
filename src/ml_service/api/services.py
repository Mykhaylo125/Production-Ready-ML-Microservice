"""The shared objects handlers use, built at startup and released at shutdown."""

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import Engine

from ml_service.api.classifier import Classifier
from ml_service.api.errors import ModelUnavailableError
from ml_service.api.inference import InferenceRunner
from ml_service.config import Settings


@dataclass(frozen=True)
class Services:
    settings: Settings
    classifier: Classifier
    runner: InferenceRunner
    engine: Engine


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ModelUnavailableError("The service is starting up or shutting down")
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
