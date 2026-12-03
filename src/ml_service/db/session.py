"""Engine and session plumbing shared by ETL, training and the API."""

from collections.abc import Iterator
from contextlib import contextmanager
from logging import getLogger
from sqlite3 import Connection as SQLiteConnection
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session

from ml_service.config import Settings

logger = getLogger(__name__)

BUSY_TIMEOUT_MS = 5000


def _set_sqlite_pragmas(dbapi_connection: SQLiteConnection, _record: Any) -> None:
    cursor = dbapi_connection.cursor()
    # SQLite ignores foreign keys unless enabled on every connection
    cursor.execute("PRAGMA foreign_keys=ON")
    # WAL: readers do not block the single writer; the mode persists in the db file
    cursor.execute("PRAGMA journal_mode=WAL")
    # wait for a competing writer instead of failing at once with "database is locked"
    cursor.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    # safe in WAL mode and avoids an fsync per commit
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def create_db_engine(settings: Settings) -> Engine:
    path = settings.database.path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Opening SQLite database at %s", path)
    engine = create_engine(f"sqlite:///{path}")
    event.listen(engine, "connect", _set_sqlite_pragmas)
    return engine


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Unit of work: commit on success, roll back on any error."""
    with Session(engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
