"""Request and response models of the public API (also what the OpenAPI docs are built from)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from ml_service.manifest import ModelLineage

# returned instead of an intent when the model is not confident enough (closed-set classifier)
UNKNOWN_INTENT = "unknown"


class PredictRequest(BaseModel):
    # the upper length bound is configurable, so the route enforces it (serving.max_text_chars)
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PredictResponse(BaseModel):
    intent: str = Field(description=f'Predicted intent, or "{UNKNOWN_INTENT}" if not confident')
    confidence: float = Field(ge=0, le=1, description="Softmax probability of the top class")
    model_version: str
    request_id: str


class ModelInfo(ModelLineage):
    """Lineage of the loaded artifact: proof that fine-tuned weights, not the base model, serve."""

    num_intents: int
    device: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error identifier")
    message: str
    request_id: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
