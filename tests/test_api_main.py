import asyncio

import pytest
import uvicorn
from fastapi import FastAPI

from ml_service.api import __main__ as api_main
from ml_service.config import get_settings


def test_uvicorn_gets_host_port_grace_period_and_our_own_logging(
    config_dir, monkeypatch: pytest.MonkeyPatch, restore_root_logger: None
):
    get_settings.cache_clear()
    captured: list[DrainingServerStub] = []

    class DrainingServerStub(api_main.DrainingServer):
        def run(self, sockets=None) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
            captured.append(self)

    monkeypatch.setattr(api_main, "DrainingServer", DrainingServerStub)
    monkeypatch.setattr(api_main, "create_app", FastAPI)
    api = get_settings().api

    api_main.main()

    [server] = captured
    config = server.config
    assert (config.host, config.port) == (api.host, api.port)
    assert config.timeout_graceful_shutdown == api.shutdown_timeout_seconds
    assert config.log_config is None  # uvicorn's default config would bypass the JSON formatter
    assert config.access_log is False  # the middleware writes the request line instead
    assert server.drain_seconds == api.shutdown_drain_seconds
    assert isinstance(server.app, FastAPI)


def test_shutdown_marks_the_app_not_ready_and_waits_before_closing_the_socket(
    monkeypatch: pytest.MonkeyPatch,
):
    app = FastAPI()
    app.state.shutting_down = False
    events: list[object] = []

    async def fake_sleep(seconds: float) -> None:
        events.append(("sleep", seconds, app.state.shutting_down))

    async def fake_shutdown(self, sockets=None) -> None:
        events.append("socket closed")

    monkeypatch.setattr(api_main.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(uvicorn.Server, "shutdown", fake_shutdown)
    server = api_main.DrainingServer(uvicorn.Config(app), app, drain_seconds=3)

    asyncio.run(server.shutdown())

    # already not ready while it waits, and only afterwards does uvicorn stop listening
    assert events == [("sleep", 3, True), "socket closed"]
