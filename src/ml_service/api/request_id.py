"""One id per request: echoed to the client, stored with the prediction, logged with errors."""

import re
from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import Request, Response

REQUEST_ID_HEADER = "X-Request-ID"
NO_REQUEST_ID = "-"  # an error raised before the middleware ran

# a client-supplied id is echoed into logs and headers, so only a conservative shape is accepted
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", NO_REQUEST_ID)


async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    supplied = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = supplied if _VALID_REQUEST_ID.fullmatch(supplied) else uuid4().hex
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request_id
    return response
