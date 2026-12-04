"""`python -m ml_service.train {run,promote,all}`: exit code 0 only if everything succeeded.

run      the configured experiments (or only --experiment NAME, repeatable), one MLflow run each
promote  register the best run, evaluate it on test once, export it for serving
all      run, then promote: what the Compose train service executes
"""

import argparse
import logging
import sys

from ml_service.config import Settings, get_settings
from ml_service.logging_setup import configure_logging
from ml_service.train.experiments import run_experiments
from ml_service.train.promote import promote


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ml_service.train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "all"):
        sub = commands.add_parser(name)
        sub.add_argument("--experiment", action="append", metavar="NAME", help="limit to this one")
    commands.add_parser("promote")
    return parser.parse_args(argv)


def _execute(command: str, settings: Settings, experiments: list[str] | None) -> None:
    if command in ("run", "all"):
        run_experiments(settings, experiments)
    if command in ("promote", "all"):
        promote(settings)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        settings = get_settings()
        configure_logging(settings.logging)
        _execute(args.command, settings, getattr(args, "experiment", None))
    except Exception:
        # process boundary: end as a logged traceback and a non-zero exit code, which is what
        # Compose's service_completed_successfully relies on
        logging.getLogger(__name__).exception("Training %s failed", args.command)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
