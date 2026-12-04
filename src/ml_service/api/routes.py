"""Versioned HTTP routes (/api/v1)."""

from logging import getLogger
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from sqlalchemy.exc import SQLAlchemyError

from ml_service.api.errors import InvalidInputError, ModelUnavailableError
from ml_service.api.request_id import get_request_id
from ml_service.api.schemas import (
    UNKNOWN_INTENT,
    ErrorResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)
from ml_service.api.services import Services
from ml_service.db.repository import save_prediction
from ml_service.db.session import session_scope

logger = getLogger(__name__)

router = APIRouter(prefix="/api/v1")

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Invalid input"},
    503: {"model": ErrorResponse, "description": "Model unavailable or service overloaded"},
    504: {"model": ErrorResponse, "description": "Inference timed out"},
}


def _get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ModelUnavailableError("The service is starting up or shutting down")
    return services


ServicesDep = Annotated[Services, Depends(_get_services)]


@router.post("/predict", response_model=PredictResponse, responses=_ERROR_RESPONSES)
async def predict(
    body: PredictRequest, request: Request, background: BackgroundTasks, services: ServicesDep
) -> PredictResponse:
    serving = services.settings.serving
    if len(body.text) > serving.max_text_chars:
        raise InvalidInputError(f"The text is longer than {serving.max_text_chars} characters")

    result = await services.runner.predict(body.text)

    is_unknown = result.confidence < serving.min_confidence
    request_id = get_request_id(request)
    model_version = services.classifier.manifest.version
    # after the response is sent, so the client does not wait for the database
    background.add_task(
        _store_prediction,
        services,
        request_id=request_id,
        text=body.text,
        intent_id=None if is_unknown else result.intent_id,
        confidence=result.confidence,
        model_version=model_version,
    )
    return PredictResponse(
        intent=UNKNOWN_INTENT if is_unknown else result.intent,
        confidence=result.confidence,
        model_version=model_version,
        request_id=request_id,
    )


@router.get("/model", response_model=ModelInfo)
async def model_info(services: ServicesDep) -> ModelInfo:
    manifest = services.classifier.manifest
    return ModelInfo(
        **manifest.model_dump(exclude={"intent_names"}),
        num_intents=len(manifest.intent_names),
        device=services.classifier.device,
    )


def _store_prediction(
    services: Services,
    *,
    request_id: str,
    text: str,
    intent_id: int | None,
    confidence: float,
    model_version: str,
) -> None:
    """Sync on purpose: Starlette runs it in its thread pool, off the event loop."""
    try:
        with session_scope(services.engine) as session:
            save_prediction(
                session,
                request_id=request_id,
                input_text=text[: services.settings.serving.stored_text_max_chars],
                intent_id=intent_id,
                confidence=confidence,
                model_version=model_version,
            )
    except SQLAlchemyError:
        # the client already has its answer; a failed audit row must not turn into an error
        logger.exception("Could not store the prediction request_id=%s", request_id)
