"""`python -m ml_service.api`: run the service with uvicorn.

Equivalent to `uvicorn --factory ml_service.api.app:create_app --timeout-graceful-shutdown N`, but
host, port and the grace period come from the config like everything else, logging goes through our
own setup (uvicorn's default config would bypass the JSON formatter) and shutdown starts with a
drain window.
"""

import asyncio
import socket
from logging import getLogger

import uvicorn
from fastapi import FastAPI

from ml_service.api.app import create_app
from ml_service.config import get_settings
from ml_service.logging_setup import configure_logging

logger = getLogger(__name__)


class DrainingServer(uvicorn.Server):
    """On SIGTERM uvicorn closes its socket at once, so a probe never sees /ready turn 503.

    The drain keeps the socket open for `drain_seconds` with /ready already answering 503, which
    gives a load balancer time to stop routing here before connections start being refused;
    requests that still arrive are served normally.
    """

    def __init__(self, config: uvicorn.Config, app: FastAPI, drain_seconds: int) -> None:
        super().__init__(config)
        self._app = app
        self._drain_seconds = drain_seconds

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._app.state.shutting_down = True
        logger.info("Draining: /ready now answers 503, %d s before closing", self._drain_seconds)
        await asyncio.sleep(self._drain_seconds)
        await super().shutdown(sockets)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.logging)
    api = settings.api
    app = create_app()
    config = uvicorn.Config(
        app,
        host=api.host,
        port=api.port,
        timeout_graceful_shutdown=api.shutdown_timeout_seconds,
        log_config=None,  # uvicorn's loggers propagate to the root handler set up above
        access_log=False,  # replaced by the request log line of the middleware
    )
    DrainingServer(config, app, api.shutdown_drain_seconds).run()


if __name__ == "__main__":
    main()
