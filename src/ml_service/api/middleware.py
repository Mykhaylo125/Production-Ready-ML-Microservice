"""The one HTTP middleware: request id, oversized-body guard and the per-request log line."""

from collections.abc import Awaitable, Callable
from http import HTTPStatus
from logging import DEBUG, INFO, getLogger
from time import perf_counter

from fastapi import Request, Response

from ml_service.api.errors import error_response
from ml_service.api.health import PROBE_PATHS
from ml_service.api.request_id import REQUEST_ID_HEADER, resolve_request_id
from ml_service.config import get_settings
from ml_service.logging_setup import request_id_var

logger = getLogger(__name__)


def _reject_if_too_large(request: Request) -> Response | None:
    """Refuse on the declared size, before the body is read or parsed."""
    limit = get_settings().api.max_body_bytes
    declared = request.headers.get("content-length", "")
    # a missing or malformed header falls through: the text-length check still bounds the input
    if declared.isascii() and declared.isdecimal() and int(declared) > limit:
        message = (
            f"Request rejected: the body is {declared} bytes, which exceeds the configured "
            f"request size limit of {limit} bytes"
        )
        logger.warning("request_too_large: %s", message)
        return error_response(request, HTTPStatus.CONTENT_TOO_LARGE, "request_too_large", message)
    return None


async def request_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = resolve_request_id(request)
    request.state.request_id = request_id
    # not reset afterwards: every request runs in its own task, and the outermost 500 handler
    # (which runs after this function was left by an exception) should still log with the id
    request_id_var.set(request_id)
    started = perf_counter()
    status = HTTPStatus.INTERNAL_SERVER_ERROR  # what the outer handler answers if call_next raises
    try:
        response = _reject_if_too_large(request) or await call_next(request)
        status = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        duration_ms = round((perf_counter() - started) * 1000, 1)
        logger.log(
            DEBUG if request.url.path in PROBE_PATHS else INFO,
            "%s %s -> %d in %.1f ms",
            request.method,
            request.url.path,
            status,
            duration_ms,
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": int(status),
                "duration_ms": duration_ms,
            },
        )
