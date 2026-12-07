"""Probe endpoints for orchestrators: unversioned and outside /api/v1, they are not the model API.

/health  liveness: the process answers. No dependency is checked on purpose; a failing dependency
         must not make the orchestrator restart a process that restarting cannot fix.
/ready   readiness: the model is loaded and the service is not shutting down, i.e. it can take
         inference traffic right now.
"""

from fastapi import APIRouter, Request

from ml_service.api.errors import ModelUnavailableError
from ml_service.api.schemas import ErrorResponse, HealthResponse, ReadyResponse
from ml_service.api.services import get_services

PROBE_PATHS = frozenset({"/health", "/ready"})  # logged at DEBUG: probes poll every few seconds

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ErrorResponse, "description": "Not ready for inference"}},
)
async def ready(request: Request) -> ReadyResponse:
    if getattr(request.app.state, "shutting_down", False):
        raise ModelUnavailableError("The service is shutting down")
    services = get_services(request)  # raises while the model is not loaded
    return ReadyResponse(status="ready", model_version=services.classifier.manifest.version)
