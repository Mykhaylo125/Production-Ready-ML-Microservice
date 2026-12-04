"""Request and response models of the public API (also what the OpenAPI docs are built from)."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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


class ModelInfo(BaseModel):
    """Lineage of the loaded artifact: proof that fine-tuned weights, not the base model, serve."""

    registered_model: str
    version: str
    run_id: str
    run_name: str
    data_version: str
    base_model: str
    base_model_revision: str
    val_macro_f1: float
    test_metrics: dict[str, float]
    num_intents: int
    device: str


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error identifier")
    message: str
    request_id: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    model_config = ConfigDict(title="ErrorResponse")

    error: ErrorBody
