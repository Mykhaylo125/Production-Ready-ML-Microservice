"""`python -m ml_service.etl`: run the ETL once; exit code 0 only if it succeeded."""

import logging

from ml_service.config import get_settings
from ml_service.etl.pipeline import run_etl
from ml_service.logging_setup import configure_logging


def main() -> int:
    try:
        settings = get_settings()
        configure_logging(settings.logging)
        run_etl(settings)
    except Exception:
        # process boundary: whatever went wrong must end as a logged traceback and a non-zero exit
        # code, which is what Compose's service_completed_successfully relies on
        logging.getLogger(__name__).exception("ETL failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
