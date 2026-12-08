"""Domain errors and the handlers that turn every failure into one stable response shape.

Clients always get {"error": {"code", "message", "request_id", "details"}} with a meaningful status
code, whichever internal exception was raised. `code` is the machine-readable part and is part of
the API contract; `message` is for humans and may change.
"""

from http import HTTPStatus
from logging import getLogger

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ml_service.api.request_id import REQUEST_ID_HEADER, get_request_id
from ml_service.api.schemas import ErrorBody, ErrorDetail, ErrorResponse

logger = getLogger(__name__)


class ApiError(Exception):
    """Base of the errors the API raises on purpose; subclasses fix status and code."""

    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    code = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InputTooLargeError(ApiError):
    """The text is longer than serving.max_text_chars; rejected before any inference."""

    status_code = HTTPStatus.CONTENT_TOO_LARGE
    code = "input_too_long"


class RequestTooLargeError(ApiError):
    """The request body is larger than api.max_body_bytes; rejected before it is read."""

    status_code = HTTPStatus.CONTENT_TOO_LARGE
    code = "request_too_large"


class ModelUnavailableError(ApiError):
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    code = "model_unavailable"


class ServiceOverloadedError(ApiError):
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    code = "service_overloaded"


class InferenceTimeoutError(ApiError):
    status_code = HTTPStatus.GATEWAY_TIMEOUT
    code = "inference_timeout"


class InferenceError(ApiError):
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    code = "inference_failed"


class StartupError(Exception):
    """The service cannot start: the model artifact or the database does not match the config."""


def _error_response(
    request: Request,
    status: HTTPStatus,
    code: str,
    message: str,
    details: list[ErrorDetail] | None = None,
) -> JSONResponse:
    request_id = get_request_id(request)
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, details=details)
    )
    # the header is set here too: responses built by the outermost error middleware (the 500
    # handler) or by our middleware itself skip the header step of the middleware
    return JSONResponse(
        jsonable_encoder(body),
        status_code=status,
        headers={REQUEST_ID_HEADER: request_id},
    )


async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    """Log an ApiError and turn it into the stable response (also used by the middleware)."""
    # the request id is added to every record by the logging filter
    if exc.status_code == HTTPStatus.INTERNAL_SERVER_ERROR:
        # a server-side fault: keep the traceback, including the chained cause behind the message
        logger.error("%s: %s", exc.code, exc.message, exc_info=exc)
    else:
        # expected conditions (bad input, overload, timeout): no traceback needed
        logger.warning("%s: %s", exc.code, exc.message)
    return _error_response(request, exc.status_code, exc.code, exc.message)


async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        ErrorDetail(field=".".join(str(part) for part in error["loc"]), message=error["msg"])
        for error in exc.errors()
    ]
    # the field names, never the submitted values: those can hold user text
    logger.warning("validation_error: %s", [d.field for d in details])
    return _error_response(
        request,
        HTTPStatus.UNPROCESSABLE_CONTENT,
        "validation_error",
        "The request is not valid",
        details,
    )


async def _handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # 404 for an unknown path, 405 for a wrong method, ...: same shape as our own errors
    status = HTTPStatus(exc.status_code)
    code = status.phrase.lower().replace(" ", "_")
    logger.warning("%s: %s", code, exc.detail)
    return _error_response(request, status, code, str(exc.detail))


async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # last-resort safety net at the app boundary: log everything, tell the client nothing internal
    logger.error("Unhandled error", exc_info=exc)
    return _error_response(
        request, HTTPStatus.INTERNAL_SERVER_ERROR, "internal_error", "Internal server error"
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, handle_api_error)  # pyright: ignore[reportArgumentType]
    app.add_exception_handler(RequestValidationError, _handle_validation_error)  # pyright: ignore[reportArgumentType]
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)  # pyright: ignore[reportArgumentType]
    app.add_exception_handler(Exception, _handle_unexpected_error)
