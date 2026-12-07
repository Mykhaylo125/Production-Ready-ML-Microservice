"""`python -m ml_service.api`: run the service with uvicorn.

Equivalent to `uvicorn --factory ml_service.api.app:create_app --timeout-graceful-shutdown N`, but
host, port and the grace period come from the config like everything else.
"""

import uvicorn

from ml_service.api.app import create_app
from ml_service.config import get_settings


def main() -> None:
    api = get_settings().api
    uvicorn.run(
        create_app(),
        host=api.host,
        port=api.port,
        timeout_graceful_shutdown=api.shutdown_timeout_seconds,
    )


if __name__ == "__main__":
    main()
