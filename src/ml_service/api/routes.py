"""Versioned HTTP routes (/api/v1)."""

from logging import getLogger
from time import perf_counter
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Request
from sqlalchemy.exc import SQLAlchemyError

from ml_service.api.classifier import RawPrediction
from ml_service.api.errors import InputTooLargeError
from ml_service.api.request_id import get_request_id
from ml_service.api.schemas import (
    UNKNOWN_INTENT,
    ErrorResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)
from ml_service.api.services import Services, ServicesDep
from ml_service.db.repository import save_prediction
from ml_service.db.session import session_scope

logger = getLogger(__name__)

router = APIRouter(prefix="/api/v1")

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "Text or request body over the input limit"},
    422: {"model": ErrorResponse, "description": "Invalid input"},
    503: {"model": ErrorResponse, "description": "Model unavailable or service overloaded"},
    504: {"model": ErrorResponse, "description": "Inference timed out"},
}


@router.post("/predict", response_model=PredictResponse, responses=_ERROR_RESPONSES)
async def predict(
    body: PredictRequest, request: Request, background: BackgroundTasks, services: ServicesDep
) -> PredictResponse:
    serving = services.settings.serving
    input_chars = len(body.text)
    if input_chars > serving.max_text_chars:
        raise InputTooLargeError(
            f"Request rejected: the text has {input_chars} characters, which exceeds the "
            f"configured input limit of {serving.max_text_chars}"
        )

    started = perf_counter()
    result = await services.runner.predict(body.text)
    latency_ms = round((perf_counter() - started) * 1000, 1)

    is_unknown = result.confidence < serving.min_confidence
    request_id = get_request_id(request)
    model_version = services.classifier.manifest.version
    _log_inference(input_chars, latency_ms, result, is_unknown)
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


def _log_inference(
    input_chars: int, latency_ms: float, result: RawPrediction, is_unknown: bool
) -> None:
    """Sizes and outcome only: the text itself is user data and is never logged."""
    intent = None if is_unknown else result.intent
    logger.info(
        "Inference: %d chars, %.1f ms, %s (%.2f)",
        input_chars,
        latency_ms,
        intent or UNKNOWN_INTENT,
        result.confidence,
        extra={
            "input_chars": input_chars,
            "latency_ms": latency_ms,
            "intent": intent,
            "confidence": round(result.confidence, 4),
            "unknown": is_unknown,
        },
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
        logger.exception("Could not store the prediction")
