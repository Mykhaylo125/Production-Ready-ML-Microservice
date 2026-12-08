import logging
import shutil
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from ml_service.api.app import create_app
from ml_service.config import get_settings
from ml_service.db.models import Intent
from ml_service.db.session import create_db_engine, session_scope
from tests.helpers.api import FakeClassifier
from tests.helpers.train import INTENT_NAMES

ClientFactory = Callable[..., TestClient]

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_CONFIGS = REPO_ROOT / "configs"


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # copy of the real configs that tests can modify or break on purpose
    target = tmp_path / "configs"
    shutil.copytree(REPO_CONFIGS, target)
    monkeypatch.setenv("CONFIG_DIR", str(target))
    return target


@pytest.fixture
def alembic_cfg(config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    # fresh DB file per test; env.py reads the URL from settings, so point settings at it
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE__PATH", str(tmp_path / "data" / "test.db"))
    get_settings.cache_clear()
    return Config(str(REPO_ROOT / "alembic.ini"))


@pytest.fixture
def raw_engine(alembic_cfg: Config) -> Iterator[Engine]:
    # engine on a database that has no schema yet; tests decide which revision to migrate to
    eng = create_db_engine(get_settings().database.path)
    yield eng
    eng.dispose()
    get_settings.cache_clear()


@pytest.fixture
def engine(alembic_cfg: Config, raw_engine: Engine) -> Engine:
    command.upgrade(alembic_cfg, "head")
    return raw_engine


@pytest.fixture
def restore_root_logger() -> Iterator[None]:
    # configure_logging(force=True) swaps the root handlers; undo it so later tests are unaffected
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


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
