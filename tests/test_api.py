import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
from api_helpers import FakeClassifier
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.exc import OperationalError
from train_helpers import INTENT_NAMES

from ml_service.api.app import create_app
from ml_service.api.errors import InferenceError, StartupError
from ml_service.config import get_settings
from ml_service.db.models import Intent, Prediction
from ml_service.db.session import session_scope

PREDICT = "/api/v1/predict"
ClientFactory = Callable[..., TestClient]


@pytest.fixture
def running_clients() -> Iterator[ExitStack]:
    """Owns the running clients: closing it triggers their shutdown (a repeat close is a no-op)."""
    with ExitStack() as exit_stack:
        yield exit_stack


@pytest.fixture
def make_client(
    engine: Engine,
    running_clients: ExitStack,
    monkeypatch: pytest.MonkeyPatch,
    restore_root_logger: None,
) -> ClientFactory:
    """Client for an app wired to a fake classifier and the migrated test database."""
    with session_scope(engine) as session:
        session.add_all(Intent(id=i, name=n) for i, n in enumerate(INTENT_NAMES))

    def factory(
        classifier: FakeClassifier | None = None,
        *,
        raise_server_exceptions: bool = True,
        **env: object,
    ) -> TestClient:
        for key, value in env.items():
            monkeypatch.setenv(key, str(value))
        get_settings.cache_clear()
        app = create_app(classifier or FakeClassifier())
        client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
        return running_clients.enter_context(
            client
        )  # runs the lifespan (startup now, shutdown on close)

    return factory


def stored(engine: Engine) -> list[Prediction]:
    with session_scope(engine) as session:
        rows = list(session.scalars(select(Prediction).order_by(Prediction.id)))
        session.expunge_all()
    return rows


def test_predict_returns_the_intent_and_stores_the_prediction(make_client, engine: Engine):
    client = make_client(FakeClassifier(confidence=0.9))

    response = client.post(PREDICT, json={"text": "my card is lost"})

    body = response.json()
    assert response.status_code == 200
    assert (body["intent"], body["confidence"], body["model_version"]) == ("alpha", 0.9, "2")
    assert response.headers["X-Request-ID"] == body["request_id"]
    [row] = stored(engine)
    assert (row.request_id, row.intent_id, row.model_version) == (body["request_id"], 0, "2")


def test_low_confidence_is_answered_as_unknown_and_stored_without_an_intent(
    make_client, engine: Engine
):
    client = make_client(FakeClassifier(confidence=0.3))

    body = client.post(PREDICT, json={"text": "what is the weather"}).json()

    assert (body["intent"], body["confidence"]) == ("unknown", 0.3)
    assert stored(engine)[0].intent_id is None


def test_stored_text_is_truncated(make_client, engine: Engine):
    client = make_client(SERVING__STORED_TEXT_MAX_CHARS=5)

    client.post(PREDICT, json={"text": "  a very long message  "})

    assert stored(engine)[0].input_text == "a ver"  # stripped by validation, then cut


def test_a_valid_request_id_is_echoed_and_a_malformed_one_replaced(make_client):
    client = make_client()

    good = client.post(PREDICT, json={"text": "x"}, headers={"X-Request-ID": "abc-123"})
    bad = client.post(PREDICT, json={"text": "x"}, headers={"X-Request-ID": "bad id\twith space"})

    assert good.headers["X-Request-ID"] == good.json()["request_id"] == "abc-123"
    assert bad.headers["X-Request-ID"] != "bad id\twith space"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": 5}])
def test_invalid_bodies_get_the_stable_validation_error(make_client, payload):
    response = make_client().post(PREDICT, json=payload)

    error = response.json()["error"]
    assert response.status_code == 422
    assert error["code"] == "validation_error"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert error["details"][0]["field"].startswith("body")


def test_text_over_the_configured_limit_is_a_domain_error(make_client):
    client = make_client(SERVING__MAX_TEXT_CHARS=10)

    response = client.post(PREDICT, json={"text": "x" * 11})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"


def test_unknown_routes_and_methods_use_the_same_error_shape(make_client):
    client = make_client()

    missing = client.get("/api/v1/nope")
    wrong_method = client.get(PREDICT)

    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_found")
    assert (wrong_method.status_code, wrong_method.json()["error"]["code"]) == (
        405,
        "method_not_allowed",
    )


def test_a_slow_model_times_out_with_a_504(make_client):
    client = make_client(FakeClassifier(delay=0.3), API__REQUEST_TIMEOUT_SECONDS=0.05)

    response = client.post(PREDICT, json={"text": "x"})

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "inference_timeout"


def test_requests_beyond_the_pending_cap_are_rejected_with_a_503(make_client):
    client = make_client(FakeClassifier(delay=0.4), SERVING__MAX_PENDING_REQUESTS=1)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(client.post, PREDICT, json={"text": "x"}) for _ in range(2)]
        responses = [f.result() for f in futures]

    assert sorted(r.status_code for r in responses) == [200, 503]
    rejected = next(r for r in responses if r.status_code == 503)
    assert rejected.json()["error"]["code"] == "service_overloaded"


def test_the_event_loop_stays_responsive_during_a_slow_inference(make_client):
    client = make_client(FakeClassifier(delay=0.6))
    slow = threading.Thread(target=client.post, args=(PREDICT,), kwargs={"json": {"text": "x"}})
    slow.start()
    time.sleep(0.1)  # let the slow request reach the model

    start = time.perf_counter()
    response = client.get("/api/v1/model")
    elapsed = time.perf_counter() - start
    slow.join()

    assert response.status_code == 200
    assert elapsed < 0.3  # would be ~0.5 s if inference blocked the loop


def test_model_info_exposes_the_lineage_without_the_label_list(make_client):
    body = make_client().get("/api/v1/model").json()

    assert body["version"] == "2"
    assert body["run_id"] == "run123"
    assert body["num_intents"] == len(INTENT_NAMES)
    assert "intent_names" not in body


def test_a_failing_audit_write_does_not_fail_the_prediction(
    make_client, monkeypatch: pytest.MonkeyPatch, engine: Engine
):
    def broken(*_: object, **__: object) -> None:
        raise OperationalError("insert", {}, Exception("database is locked"))

    logged: list[str] = []
    monkeypatch.setattr("ml_service.api.routes.save_prediction", broken)
    # the app reconfigures logging at startup (dropping caplog's handler), so spy on the call

    def spy(msg: str, *_: object) -> None:
        logged.append(msg)

    monkeypatch.setattr("ml_service.api.routes.logger.exception", spy)

    response = make_client().post(PREDICT, json={"text": "x"})

    assert response.status_code == 200
    assert stored(engine) == []
    assert logged == ["Could not store the prediction request_id=%s"]


def test_a_model_failure_is_a_domain_error(make_client):
    client = make_client(FakeClassifier(error=InferenceError("bad input")))

    response = client.post(PREDICT, json={"text": "x"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "inference_failed"


def test_an_unexpected_error_is_a_generic_500_that_leaks_nothing(make_client):
    client = make_client(
        FakeClassifier(error=ZeroDivisionError("secret internals")), raise_server_exceptions=False
    )

    response = client.post(PREDICT, json={"text": "x"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text
    assert response.headers["X-Request-ID"] == response.json()["error"]["request_id"]


def test_requests_before_startup_get_a_503(engine: Engine):
    # no `with`: the lifespan has not run, so nothing is loaded
    client = TestClient(create_app(FakeClassifier()))

    response = client.post(PREDICT, json={"text": "x"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_shutdown_releases_the_model_and_the_database(
    make_client, running_clients: ExitStack, monkeypatch: pytest.MonkeyPatch
):
    disposed: list[Engine] = []
    original = Engine.dispose
    monkeypatch.setattr(
        Engine, "dispose", lambda self, *a, **k: (disposed.append(self), original(self, *a, **k))
    )
    fake = FakeClassifier()
    client = make_client(fake)
    services = client.app.state.services  # pyright: ignore[reportAttributeAccessIssue]

    running_clients.close()  # shutdown, as uvicorn triggers it on SIGTERM

    assert fake.closed
    assert services.engine in disposed
    with pytest.raises(RuntimeError, match="after shutdown"):  # the worker thread is stopped
        asyncio.run(services.runner.predict("x"))


def test_a_server_side_error_is_logged_with_the_cause_behind_its_message(
    make_client, monkeypatch: pytest.MonkeyPatch
):
    failure = InferenceError("The model failed to process the input")
    failure.__cause__ = RuntimeError("tensor shape mismatch")
    logged: list[BaseException] = []
    monkeypatch.setattr(
        "ml_service.api.errors.logger.error", lambda *_, exc_info: logged.append(exc_info)
    )

    make_client(FakeClassifier(error=failure)).post(PREDICT, json={"text": "x"})

    assert [str(e.__cause__) for e in logged] == ["tensor shape mismatch"]


def test_work_abandoned_after_a_timeout_still_counts_against_the_pending_cap(make_client):
    # the caller gave up after 0.05 s, but the forward pass runs for 0.4 s
    client = make_client(
        FakeClassifier(delay=0.4),
        SERVING__MAX_PENDING_REQUESTS=1,
        API__REQUEST_TIMEOUT_SECONDS=0.05,
    )

    timed_out = client.post(PREDICT, json={"text": "x"})
    while_still_running = client.post(PREDICT, json={"text": "x"})
    time.sleep(0.5)
    after_it_finished = client.post(PREDICT, json={"text": "x"})

    assert timed_out.status_code == 504
    assert while_still_running.json()["error"]["code"] == "service_overloaded"
    assert after_it_finished.status_code == 504  # slot is free again (it times out, not overloaded)
    assert after_it_finished.json()["error"]["code"] == "inference_timeout"


def test_text_exactly_at_the_limit_is_accepted(make_client):
    client = make_client(SERVING__MAX_TEXT_CHARS=10)

    assert client.post(PREDICT, json={"text": "x" * 10}).status_code == 200


def test_startup_fails_clearly_when_the_database_has_no_schema(raw_engine: Engine):
    # raw_engine: a database file without any migration applied
    get_settings.cache_clear()

    with (
        pytest.raises(StartupError, match="Cannot read the intents table"),
        TestClient(create_app(FakeClassifier())),
    ):
        pass


def test_startup_fails_and_cleans_up_when_database_and_model_disagree(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
):
    # the database has no intents at all, as if ETL loaded a different dataset
    get_settings.cache_clear()
    fake = FakeClassifier()

    with pytest.raises(StartupError, match="do not match"), TestClient(create_app(fake)):
        pass

    assert fake.closed
