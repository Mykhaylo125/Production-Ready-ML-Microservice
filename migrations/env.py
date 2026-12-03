"""Alembic environment. The database URL comes from the application settings, not alembic.ini."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

from ml_service.config import get_settings
from ml_service.db.models import Base
from ml_service.db.session import create_db_engine, sqlite_url
from ml_service.db.types import UTCDateTime

config = context.config
if config.config_file_name is not None:
    # keep loggers the application already configured (matters when run in-process, e.g. tests)
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

# batch mode: SQLite cannot ALTER most things, so Alembic rebuilds the table (copy and rename).
# The rebuild does DROP TABLE on the old one, which with foreign keys enforced first deletes its
# rows and so cascades into child tables (or fails). run_migrations_online() therefore turns
# enforcement off and verifies integrity afterwards instead.


def render_item(type_: str, obj: object, autogen_context: object) -> str | bool:
    # UTCDateTime only converts in Python; migrations should say what the column is in the database
    if type_ == "type" and isinstance(obj, UTCDateTime):
        return "sa.DateTime()"
    return False  # default rendering for everything else


COMMON_OPTS = {
    "target_metadata": target_metadata,
    "render_as_batch": True,
    "compare_type": True,
    "render_item": render_item,
}


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting (alembic upgrade <rev> --sql).

    Limited on SQLite: a migration that rebuilds a table (batch mode) must reflect it from a
    live database, so it cannot be rendered offline. Rehearse those on a copy of the database.
    """
    context.configure(
        url=sqlite_url(get_settings().database.path),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **COMMON_OPTS,
    )
    with context.begin_transaction():
        context.run_migrations()


def _assert_no_foreign_key_violations(connection: Connection) -> None:
    # with enforcement off during the migration, this is the only integrity check left
    violations = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if violations:
        # rows are (child table, child rowid, parent table, fk id); show a few, not thousands
        sample = [
            f"{table} rowid {rowid} -> missing {parent}"
            for table, rowid, parent, _ in violations[:5]
        ]
        raise RuntimeError(
            f"Migration left {len(violations)} foreign key violations, e.g. {sample}"
        )


def run_migrations_online() -> None:
    engine = create_db_engine(get_settings().database.path)
    try:
        with engine.connect() as connection:
            # SQLite ignores this pragma inside a transaction, so it must come first. The
            # connection is discarded afterwards, so enforcement never leaks to the app.
            connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
            # end the transaction SQLAlchemy auto-began, or Alembic treats it as external and
            # never commits its own version bookkeeping
            connection.commit()
            context.configure(connection=connection, **COMMON_OPTS)
            with context.begin_transaction():
                context.run_migrations()
                _assert_no_foreign_key_violations(connection)
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
