import logging

import pytest

from ml_service.config import LoggingSettings
from ml_service.logging_setup import configure_logging


@pytest.mark.usefixtures("restore_root_logger")
def test_configure_logging_applies_the_configured_level_and_replaces_old_handlers():
    configure_logging(LoggingSettings(level="WARNING", format="text"))
    configure_logging(LoggingSettings(level="DEBUG", format="text"))

    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1  # force=True: calling twice must not duplicate every log line
