"""Process-wide logging setup, called once by each entrypoint (ETL now, API later)."""

import logging

from ml_service.config import LoggingSettings

TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(settings: LoggingSettings) -> None:
    # format="json" is accepted by the config already but only text is implemented here; the
    # JSON formatter lands with the logging & observability stage
    logging.basicConfig(level=settings.level, format=TEXT_FORMAT, force=True)
