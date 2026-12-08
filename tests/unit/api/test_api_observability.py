"""Logs, probes and input limits of the API, checked through the real JSON log output."""

import io
import json
import logging
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from ml_service.api import app as app_module
from ml_service.api.app import create_app
from ml_service.config import LoggingSettings
from ml_service.logging_setup import configure_logging
from tests.helpers.api import PREDICT, FakeClassifier

LogReader = Callable[[], list[dict[str, Any]]]


@pytest.fixture
def json_logs(restore_root_logger: None) -> LogReader:
    """Configure the real JSON logging at DEBUG and return a reader of what was written."""
    configure_logging(LoggingSettings(level="DEBUG", format="json"))
    buffer = io.StringIO()
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(buffer)  # the formatter and filter under test stay in place

    def read() -> list[dict[str, Any]]:
        return [json.loads(line) for line in buffer.getvalue().splitlines()]

    return read


def request_lines(json_logs: LogReader) -> list[dict[str, Any]]:
    return [r for r in json_logs() if r["logger"] == "ml_service.api.middleware"]


def test_one_request_id_ties_the_request_inference_and_error_records_together(
    make_client, json_logs: LogReader, monkeypatch: pytest.MonkeyPatch
):
    def broken(*_: object, **__: object) -> None:
        raise OperationalError("insert", {}, Exception("database is locked"))

    monkeypatch.setattr("ml_service.api.routes.save_prediction", broken)
    client = make_client()

    response = client.post(
        PREDICT, json={"text": "my card is lost"}, headers={"X-Request-ID": "t-1"}
    )

    assert response.json()["request_id"] == "t-1"
    traced = {
        r["message"].split(":")[0].split(" ->")[0]
        for r in json_logs()
        if r.get("request_id") == "t-1"
    }
    # the background task (a worker thread, after the response) still carries the id
    assert {"Inference", "POST /api/v1/predict", "Could not store the prediction"} <= traced


def test_the_request_line_has_method_path_status_and_duration(make_client, json_logs: LogReader):
    client = make_client()

    client.post(PREDICT, json={"text": "x"})

    [line] = request_lines(json_logs)
    assert (line["method"], line["path"], line["status"]) == ("POST", PREDICT, 200)
    assert line["level"] == "INFO"
    assert line["duration_ms"] >= 0


@pytest.mark.parametrize(
    ("confidence", "intent", "unknown"), [(0.9, "alpha", False), (0.1, None, True)]
)
def test_the_inference_line_has_size_latency_and_outcome_but_not_the_text(
    make_client, json_logs: LogReader, confidence: float, intent: str | None, unknown: bool
):
    make_client(FakeClassifier(confidence=confidence)).post(PREDICT, json={"text": "hello there"})

    [line] = [r for r in json_logs() if r["message"].startswith("Inference")]
    assert (line["input_chars"], line["intent"], line["unknown"]) == (11, intent, unknown)
    assert line["latency_ms"] >= 0
    assert line["confidence"] == confidence
    assert "hello there" not in json.dumps(line)


def test_an_unhandled_error_is_logged_with_traceback_and_request_id(
    make_client, json_logs: LogReader
):
    client = make_client(
        FakeClassifier(error=ZeroDivisionError("boom")), raise_server_exceptions=False
    )

    response = client.post(PREDICT, json={"text": "x"})

    [error] = [r for r in json_logs() if r["level"] == "ERROR"]
    assert error["message"] == "Unhandled error"
    assert "ZeroDivisionError: boom" in error["exception"]
    assert error["request_id"] == response.headers["X-Request-ID"]
    [line] = request_lines(json_logs)
    assert line["status"] == 500


def test_handled_errors_are_logged_as_warnings_without_the_submitted_values(
    make_client, json_logs: LogReader
):
    client = make_client(SERVING__MAX_TEXT_CHARS=10)

    client.post(PREDICT, json={"text": 5})  # validation error
    client.get("/api/v1/nope")  # 404

    warnings = [r["message"] for r in json_logs() if r["level"] == "WARNING"]
    assert warnings == ["validation_error: ['body.text']", "not_found: Not Found"]


def test_user_text_never_reaches_the_logs_even_at_debug(make_client, json_logs: LogReader):
    marker = "zq-private-marker-9137"
    client = make_client(SERVING__MAX_TEXT_CHARS=40)

    client.post(PREDICT, json={"text": f"please help {marker}"})  # served
    client.post(PREDICT, json={"text": f"{marker} " * 10})  # over the limit
    client.post(PREDICT, json={"text": [marker]})  # invalid

    records = json_logs()
    assert len(records) > 3
    assert marker not in json.dumps(records)


def test_probes_log_at_debug_only(make_client, json_logs: LogReader):
    client = make_client()

    client.get("/health")
    client.get("/ready")

    probe_lines = request_lines(json_logs)
    assert [(r["path"], r["level"]) for r in probe_lines] == [
        ("/health", "DEBUG"),
        ("/ready", "DEBUG"),
    ]


def test_startup_model_load_and_shutdown_are_logged(
    make_client, running_clients: ExitStack, json_logs: LogReader, monkeypatch: pytest.MonkeyPatch
):
    make_client()  # seeds the intents table; the test then builds its own app
    monkeypatch.setattr(app_module, "IntentClassifier", lambda *_: FakeClassifier())

    with TestClient(create_app()):
        pass

    records = [r for r in json_logs() if r["logger"] == "ml_service.api.app"]
    own = records[[r["message"].startswith("Model loaded") for r in records].index(True) :]
    assert own[0]["load_seconds"] >= 0
    assert [r["message"].split(":")[0] for r in own[1:]] == [
        "Service ready",
        "Shutting down",
        "Service stopped",
    ]


def test_health_is_always_ok(make_client):
    response = make_client().get("/health")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_ready_reports_the_model_version_once_the_model_is_loaded(make_client):
    response = make_client().get("/ready")

    assert (response.status_code, response.json()) == (
        200,
        {"status": "ready", "model_version": "2"},
    )


def test_ready_fails_while_the_model_is_not_loaded(engine: Engine):
    client = TestClient(create_app(FakeClassifier()))  # no `with`: the lifespan has not run

    assert client.get("/health").status_code == 200
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_ready_flips_during_the_drain_while_predictions_are_still_served(make_client):
    client = make_client()
    app: Any = client.app

    app.state.shutting_down = True  # what the drain does on SIGTERM

    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200
    assert client.post(PREDICT, json={"text": "x"}).status_code == 200


def test_ready_flips_when_the_lifespan_starts_shutting_down(
    make_client, running_clients: ExitStack
):
    client = make_client()
    app: Any = client.app

    running_clients.close()

    assert app.state.shutting_down is True


def test_a_body_over_the_size_limit_is_refused_before_it_is_parsed(make_client):
    fake = FakeClassifier()
    client = make_client(fake, API__MAX_BODY_BYTES=100)
    calls_after_warmup = fake.calls

    response = client.post(PREDICT, json={"text": "x" * 500})

    error = response.json()["error"]
    assert response.status_code == 413
    assert error["code"] == "request_too_large"
    assert "limit of 100 bytes" in error["message"]
    assert response.headers["X-Request-ID"] == error["request_id"]
    assert fake.calls == calls_after_warmup


def test_a_body_exactly_at_the_size_limit_is_accepted(make_client):
    body = '{"text": "x"}'
    client = make_client(API__MAX_BODY_BYTES=len(body))

    response = client.post(PREDICT, content=body, headers={"content-type": "application/json"})

    assert response.status_code == 200


def test_a_malformed_content_length_does_not_trip_the_size_guard(make_client):
    # the guard needs a number; anything else falls through to the text-length check
    client = make_client(API__MAX_BODY_BYTES=5)

    response = client.get("/health", headers={"content-length": "12abc"})

    assert response.status_code == 200
