# Data layer

> Detail page of the [project README](../README.md).

One SQLite database (`database.path`, default `data/app.db`) through SQLAlchemy 2.0. The schema exists only as Alembic migrations; nothing calls `create_all()`.

```bash
uv run alembic upgrade head                        # create / update the schema
uv run alembic revision --autogenerate -m "add x"  # draft a migration after editing db/models.py, then review it
uv run alembic downgrade -1                        # undo the last migration
uv run alembic check                               # fails if models and migrations disagree
```

| Table | Written by | Purpose |
|---|---|---|
| `dataset_versions` | ETL | One row per distinct cleaned dataset: `version_hash` (SHA-256, unique), source name and revision, `row_count`, `created_at` (first load), `loaded_at` (last load, also on idempotent re-runs). The **current** version is the one with the newest `loaded_at` (ties: highest `id`). |
| `intents` | ETL | The 77 labels. `id` is the dataset's label id, so a model output index maps straight to a row. |
| `samples` | ETL | Cleaned examples: `dataset_version_id`, `text`, `intent_id`, `split` (`train`/`val`/`test`, CHECK constraint). `(dataset_version_id, text)` is unique. |
| `predictions` | API | One row per served prediction: `request_id`, `input_text` (truncated), `intent_id` (NULL for `unknown`), `confidence`, `model_version`, `created_at`. |

```text
dataset_versions 1 --- * samples * --- 1 intents 1 --- * predictions
```

- **Migrations** run in SQLite batch mode (copy and rename). `migrations/env.py` turns foreign keys off during a migration, so dropping the old table cannot cascade-delete rows, and then fails if `PRAGMA foreign_key_check` finds a violation.
- **Timestamps** are set by the application as timezone-aware UTC and stored as naive UTC (SQLite has no zone type). The `UTCDateTime` type returns aware values and rejects naive ones on write.
- **Pragmas** on every connection: `foreign_keys=ON`, `journal_mode=WAL`, `busy_timeout=5000`, `synchronous=NORMAL`.
- **Concurrency:** the writers are split by table (ETL and API), WAL lets readers run during a write, and transactions are short. The migration runs before any of them.
- **Persistence:** in Compose the file lives in the `app-data` named volume. Use a named volume, not a bind mount: WAL needs shared memory that network and virtualized host filesystems do not provide reliably. Deleting the volume deletes the data; rebuild it with the migration and the ETL job.
