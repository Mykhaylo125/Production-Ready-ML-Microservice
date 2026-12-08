import json
import logging
import sys
from pathlib import Path

import pytest

from ml_service.config import LoggingSettings
from ml_service.logging_setup import JsonFormatter, configure_logging, request_id_var


@pytest.mark.usefixtures("restore_root_logger")
def test_configure_logging_applies_the_configured_level_and_replaces_old_handlers():
    configure_logging(LoggingSettings(level="WARNING", format="text"))
    configure_logging(LoggingSettings(level="DEBUG", format="text"))

    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1  # force=True: calling twice must not duplicate every log line


def make_record(message: str = "hello %s", args: tuple = ("world",), **extra: object):
    record = logging.LogRecord("app.module", logging.WARNING, __file__, 1, message, args, None)
    record.__dict__.update(extra)
    return record


def test_json_formatter_writes_one_json_object_with_the_standard_fields():
    line = JsonFormatter().format(make_record())

    entry = json.loads(line)
    assert "\n" not in line
    assert (entry["level"], entry["logger"], entry["message"]) == (
        "WARNING",
        "app.module",
        "hello world",
    )
    assert entry["timestamp"].endswith("+00:00")  # aware UTC
    assert "request_id" not in entry  # not in a request


def test_json_formatter_includes_the_request_id_and_extra_fields():
    entry = json.loads(JsonFormatter().format(make_record(request_id="abc", status=200, path="/x")))

    assert (entry["request_id"], entry["status"], entry["path"]) == ("abc", 200, "/x")


def test_an_extra_named_like_a_core_field_does_not_overwrite_it():
    entry = json.loads(JsonFormatter().format(make_record(level="FORGED", logger="forged")))

    assert (entry["level"], entry["logger"]) == ("WARNING", "app.module")


def test_json_formatter_puts_the_traceback_in_one_field():
    try:
        raise ValueError("boom")
    except ValueError:
        record = make_record()
        record.exc_info = sys.exc_info()

    entry = json.loads(JsonFormatter().format(record))

    assert entry["exception"].startswith("Traceback")
    assert entry["exception"].endswith("ValueError: boom")


def test_json_formatter_survives_a_value_that_is_not_json_serializable():
    entry = json.loads(JsonFormatter().format(make_record(path=Path("/x"))))

    assert entry["path"] == "/x"


@pytest.mark.usefixtures("restore_root_logger")
def test_the_request_id_of_the_current_context_is_stamped_on_every_record(
    capsys: pytest.CaptureFixture[str],
):
    configure_logging(LoggingSettings(level="INFO", format="json"))
    token = request_id_var.set("req-7")
    try:
        logging.getLogger("t").info("inside")
    finally:
        request_id_var.reset(token)
    logging.getLogger("t").info("outside")

    inside, outside = (json.loads(line) for line in capsys.readouterr().err.splitlines())
    assert inside["request_id"] == "req-7"
    assert "request_id" not in outside


@pytest.mark.usefixtures("restore_root_logger")
def test_the_text_format_shows_the_request_id(capsys: pytest.CaptureFixture[str]):
    configure_logging(LoggingSettings(level="INFO", format="text"))
    token = request_id_var.set("req-7")
    try:
        logging.getLogger("t").info("inside")
    finally:
        request_id_var.reset(token)

    assert "[req-7]: inside" in capsys.readouterr().err
