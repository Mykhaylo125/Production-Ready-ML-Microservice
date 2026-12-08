"""One id per request: echoed to the client, stored with the prediction, logged on every record."""

import re
from uuid import uuid4

from fastapi import Request

from ml_service.logging_setup import NO_REQUEST_ID

REQUEST_ID_HEADER = "X-Request-ID"

# a client-supplied id is echoed into logs and headers, so only a conservative shape is accepted
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", NO_REQUEST_ID)


def resolve_request_id(request: Request) -> str:
    """The client's id if it is well-formed, else a fresh one."""
    supplied = request.headers.get(REQUEST_ID_HEADER, "")
    return supplied if _VALID_REQUEST_ID.fullmatch(supplied) else uuid4().hex
