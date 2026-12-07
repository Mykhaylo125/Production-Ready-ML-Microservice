import pytest

from ml_service.api import __main__ as api_main
from ml_service.config import get_settings


def test_uvicorn_gets_host_port_and_the_configured_shutdown_grace_period(
    config_dir, monkeypatch: pytest.MonkeyPatch
):
    get_settings.cache_clear()
    captured: dict[str, object] = {}
    monkeypatch.setattr(api_main.uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(api_main, "create_app", lambda: object())
    api = get_settings().api

    api_main.main()

    assert captured == {
        "host": api.host,
        "port": api.port,
        "timeout_graceful_shutdown": api.shutdown_timeout_seconds,
    }
