"""Process-wide logging setup, called once by each entrypoint (ETL, training, API).

`format: json` writes one JSON object per line (what log aggregators ingest); `text` is for reading
in a terminal. Both carry the current request id, which the API middleware stores in a context
variable, so every record logged while a request is handled is traceable to it.
"""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from ml_service.config import LoggingSettings

NO_REQUEST_ID = "-"  # outside a request (startup, ETL, training) or before the middleware ran
request_id_var: ContextVar[str] = ContextVar("request_id", default=NO_REQUEST_ID)

TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s"

# attributes every LogRecord has: anything else on a record came from `extra=` and is emitted;
# "color_message" is uvicorn's copy of the message with ANSI colour codes
_STANDARD_ATTRS = frozenset(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "request_id",
    "color_message",
}


class RequestIdFilter(logging.Filter):
    """Stamps the current request id on every record that passes through the handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", NO_REQUEST_ID)
        if request_id != NO_REQUEST_ID:
            entry["request_id"] = request_id
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS:
                entry.setdefault(key, value)  # an extra named like a core field never wins
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        # default=str: a stray non-serializable extra must never make logging itself raise
        return json.dumps(entry, default=str, ensure_ascii=False)


def configure_logging(settings: LoggingSettings) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(
        JsonFormatter() if settings.format == "json" else logging.Formatter(TEXT_FORMAT)
    )
    # force=True replaces earlier handlers, so calling this twice never duplicates log lines
    logging.basicConfig(level=settings.level, handlers=[handler], force=True)
