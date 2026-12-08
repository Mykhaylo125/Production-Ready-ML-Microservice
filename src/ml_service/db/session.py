"""Engine and session plumbing shared by ETL, training and the API."""

from collections.abc import Generator
from contextlib import contextmanager
from logging import getLogger
from pathlib import Path
from sqlite3 import Connection as SQLiteConnection
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session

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


def sqlite_url(db_path: Path) -> str:
    return f"sqlite:///{db_path}"


def create_db_engine(db_path: Path) -> Engine:
    """Engine for the SQLite file, creating its directory; every connection gets the pragmas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Opening SQLite database at %s", db_path)
    engine = create_engine(sqlite_url(db_path))
    event.listen(engine, "connect", _set_sqlite_pragmas)
    return engine


@contextmanager
def session_scope(engine: Engine) -> Generator[Session]:
    """Unit of work: Session.begin() commits if the block ends normally, rolls back if it raises.

    Do not call session.commit() inside the block; the transaction is already managed here.
    """
    with Session(engine) as session, session.begin():
        yield session
