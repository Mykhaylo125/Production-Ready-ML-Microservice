"""Alembic environment. The database URL comes from the application settings, not alembic.ini."""

from logging.config import fileConfig

from alembic import context

from ml_service.config import get_settings
from ml_service.db.models import Base
from ml_service.db.session import create_db_engine

config = context.config
if config.config_file_name is not None:
    # keep loggers the application already configured (matters when run in-process, e.g. tests)
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

# batch mode: SQLite cannot ALTER most things, so Alembic rebuilds the table (copy and rename).
# Note for future batch migrations on tables referenced by foreign keys: SQLite then needs
# PRAGMA foreign_keys=OFF for the duration, which the app engine turns ON by default.
COMMON_OPTS = {"target_metadata": target_metadata, "render_as_batch": True, "compare_type": True}


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting (alembic upgrade head --sql)."""
    context.configure(
        url=f"sqlite:///{get_settings().database.path}",
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **COMMON_OPTS,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_db_engine(get_settings())
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, **COMMON_OPTS)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
