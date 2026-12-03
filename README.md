# Production-Ready ML Microservice

A small NLP classification model taken from raw data to a reproducible, tested, containerized service.

Planned pipeline: ETL -> SQLite (SQLAlchemy + Alembic) -> fine-tuning tracked in MLflow -> FastAPI serving, orchestrated with Docker Compose.

> Status: project skeleton only. The sections below are filled in as each stage lands.

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (manages Python and dependencies)
- Python 3.14 (uv downloads it automatically if missing)

## Setup

```bash
git clone <repo-url>
cd Production-Ready-ML-Microservice
uv sync --locked   # creates .venv from uv.lock; fails if the lock is stale
```

Check the install:

```bash
uv run python -c "import ml_service; print(ml_service.__file__)"
```

Copy `.env.example` to `.env` and fill in values when configuration lands (stage 3).

## Project layout

```text
src/ml_service/   application code (src layout: imports always hit the installed package)
  config.py       typed settings    db/    ORM models, sessions, queries    etl/   extract, transform, load
configs/          YAML runtime configuration (default + per-profile overrides)
migrations/       Alembic migrations: the only place the database schema is defined
alembic.ini       Alembic settings (the database URL comes from the app config, not from here)
tests/            test suite
.pre-commit-config.yaml  commit-time checks (ruff, pyright)
.github/pull_request_template.md  PR description structure
pyproject.toml    project metadata, dependencies, tooling config
uv.lock           pinned, cross-platform dependency resolution (commit it)
.env.example      documented environment variables (the real .env is never committed)
```

Configuration split: `pyproject.toml` describes the project itself; YAML files (added with the config stage) describe how the application runs.

## Development

```bash
uv sync                           # install runtime + dev tools from uv.lock
uv run pre-commit install         # enable the git hook (once per clone)
```

Tools (ruff and pyright are configured in `pyproject.toml`):

```bash
uv run ruff check                 # lint (add --fix to apply safe fixes)
uv run ruff format --diff         # preview formatting; `ruff format --check` for CI-style check
uv run pyright                    # static typing, "standard" mode
uv run pytest                     # tests
uv run pre-commit run --all-files # run every hook on the whole repo
```

The pre-commit hooks run ruff check, ruff format and pyright through `uv run --locked`, so they use the
versions pinned in `uv.lock`. If a hook rewrites a file, the commit fails: review, `git add` the changes and
commit again. Do not bypass with `--no-verify`; the hook is a local safety net, not a replacement for review.

## Configuration

All settings are loaded once by `ml_service.config.get_settings()` (typed with pydantic-settings); nothing else reads the environment.

```text
configs/default.yaml   shared, non-secret settings (api, model, logging, database, mlflow, etl)
configs/dev.yaml       overrides for the dev profile (e.g. DEBUG logging)
configs/prod.yaml      overrides for the prod profile (e.g. JSON logs, listen on 0.0.0.0)
.env                   local, never committed: APP_ENV and (later) secrets; see .env.example
```

- **Profile:** set `APP_ENV=dev|prod` (default `dev`). The profile file is deep-merged on top of `default.yaml`.
- **Precedence (highest first):** environment variables > `.env` > YAML. Override any value with a double-underscore path, e.g. `API__PORT=9000 LOGGING__LEVEL=WARNING`.
- **Paths, one rule:** committed defaults do not depend on the working directory; anything you set explicitly is relative to where you are, like any shell argument.
  - The default config directory is `<project root>/configs`, and a relative `database.path` written in YAML (`data/app.db`) is anchored to the project root, so it is the same file whichever directory you run from.
  - `CONFIG_DIR`, `DATABASE__PATH` (and any other override) and `.env` are taken as given: a relative value is relative to the current directory.
  - Containers should set absolute values (`CONFIG_DIR`, `DATABASE__PATH`) instead of relying on where the package is installed.
- **Fail fast:** a missing file, unknown key, wrong type or unknown profile raises `ConfigError` at startup naming the offending field.
- **Secrets** (API keys, credentials) go only in `.env`, never in `configs/`. Unknown keys in YAML are rejected, so a pasted secret fails startup.
- These application profiles are unrelated to Docker Compose profiles, which only choose which services start.

```bash
cp .env.example .env
APP_ENV=prod uv run python -c "from ml_service.config import get_settings; print(get_settings())"
```

## Data layer

One SQLite database (`database.path` in the config, default `data/app.db`) accessed through SQLAlchemy 2.0. The schema exists only as Alembic migrations in `migrations/`; nothing calls `create_all()`.

```bash
uv run alembic upgrade head                            # create / update the schema
uv run alembic revision --autogenerate -m "add x"      # draft a migration after editing db/models.py, then review it
uv run alembic downgrade -1                            # undo the last migration
uv run alembic check                                   # fails if models and migrations disagree
```

| Table | Written by | Purpose |
|---|---|---|
| `dataset_versions` | ETL | One row per distinct cleaned dataset: `version_hash` (SHA-256, unique), source name and revision, row count, `created_at` (first ingest) and `loaded_at` (last time ETL loaded it, including idempotent re-runs). Fine-tuning references the hash. The **current** version is the one with the newest `loaded_at` (ties: highest `id`), not simply the highest `id`, so re-loading an older version makes it current again. |
| `intents` | ETL | The 77 intent labels. `id` is the dataset's label id, so a model output index maps straight to a row. |
| `samples` | ETL | Cleaned examples: `dataset_version_id`, `text`, `intent_id`, `split` (`train`, `val` or `test`, enforced by a CHECK constraint). `(dataset_version_id, text)` is unique, so duplicates are impossible even if the transform misses one. |
| `predictions` | API | One row per served prediction: `request_id`, `input_text`, `intent_id` (NULL when the answer was `unknown`), `confidence`, `model_version`, `created_at`. |

```text
dataset_versions 1 --- * samples * --- 1 intents 1 --- * predictions
```

Migrations run in SQLite batch mode (the table is rebuilt by copy-and-rename). `migrations/env.py` turns foreign-key enforcement off during a migration, because dropping the old table would otherwise cascade-delete child rows, and then fails the migration if `PRAGMA foreign_key_check` finds any violation. Tests cover this with populated tables.

**Timestamps** are set by the application as timezone-aware UTC (not SQLite's `CURRENT_TIMESTAMP`). They are stored as naive UTC because SQLite has no zone type, and the `UTCDateTime` column type returns them as aware UTC and rejects naive values on write, so local time can never be stored by accident.

Every connection sets `foreign_keys=ON` (SQLite ignores foreign keys by default), `journal_mode=WAL`, `busy_timeout=5000` and `synchronous=NORMAL`.

**Who accesses the database.** ETL is the only writer of `dataset_versions`, `intents` and `samples`; the API is the only writer of `predictions`; training only reads. WAL lets readers run while one writer commits, but SQLite still has a single writer at a time, so transactions stay short. The migration step runs before any of them.

**Persistence.** Under Docker Compose the database file lives in a named volume mounted into the containers that need it, so it survives container re-creation. Use a named volume, not a bind mount from the host: WAL needs shared memory between processes and does not work reliably on network or virtualized host filesystems. Deleting the volume deletes the data; rebuild it with `alembic upgrade head` and the ETL job.

**Database location.** `database.path` in `configs/default.yaml` (`data/app.db`) is anchored to the project root, so the same file is used whichever directory you run `alembic` from. Override it with an absolute `DATABASE__PATH` (containers should); a relative override is relative to the current directory (see Configuration).

## ETL

Standalone batch job, independent of the API: it downloads the raw dataset, cleans it, and loads it into the SQLite data layer under a deterministic version. It never creates tables (the schema belongs to Alembic), so migrate first; at start it checks that every table and column it writes exists and fails with the list of what is missing if a migration was only partly applied.

```bash
uv run alembic upgrade head      # once, or after pulling new migrations
uv run python -m ml_service.etl  # exit code 0 = success, 1 = failure (logged with a traceback)
```

Settings live in the `etl` section of `configs/default.yaml`: `dataset_name`, `dataset_revision`, `val_fraction`, `seed`. Optionally export `HF_TOKEN` for higher Hugging Face rate limits; the dataset is public, so it is not required.

**Extract.** `PolyAI/banking77` (CC BY 4.0, 77 banking intents) is plain parquet on the Hugging Face Hub, read with `huggingface_hub` + `pyarrow` (no heavy `datasets` dependency). The download is pinned to a commit SHA (`etl.dataset_revision`), not a branch, so the same config always yields the same bytes; the Hub client caches it locally. To move to a newer revision, change the SHA and re-run: new content produces a new dataset version.

**Transform** (pure functions in `etl/transform.py`; order matters):

1. Normalize label names to lowercase snake_case. Two upstream names are inconsistent (`Refund_not_showing_up`, `reverted_card_payment?`).
2. Clean text with [`ftfy`](https://ftfy.readthedocs.io) (repairs mojibake and HTML entities, removes control characters, applies Unicode NFKC), then lowercase and collapse whitespace. Punctuation is kept on purpose, `?` carries intent signal. There is deliberately no stemming, lemmatization or stop-word removal (so no NLTK): the DistilBERT tokenizer needs the raw words, and words like "not" or "my" carry intent. ftfy leaves zero-width characters (U+200B/C/D, U+2060, U+FEFF) in place and they are not whitespace, so the ETL removes them itself; otherwise two visually identical texts would count as different rows. (Joiners matter in some scripts, but the dataset is English.)
3. Drop empty rows, exact duplicates, and texts that appear with conflicting labels (all their rows are dropped).
4. Drop train rows whose cleaned text also appears in the test split (leakage). The test split is the official benchmark, so train shrinks, not test. The database requires unique texts per version, so this step is also a hard constraint.
5. Split off validation (default 20%) from the cleaned train set with `sklearn.model_selection.train_test_split` (stratified by class, fixed seed). Splitting last means a duplicate can never land on both sides. sklearn refuses a class with fewer than 2 rows, which would mean broken input.

**Dataset version.** `SHA-256` over a canonical serialization of the cleaned data: a header `{"format": 1, "labels": [[id, name], ...]}` (sorted pairs), then one `[split, label_id, text]` JSON line per row, sorted. `format` is `HASH_FORMAT_VERSION` in `etl/versioning.py`: bump it if the serialization ever changes, so old and new hashes cannot match by accident (a pinned-digest test fails first). The same cleaned data gives the same hash on any machine, regardless of row order. The seed and `val_fraction` influence it through the split, and so does the sklearn version (pinned in `uv.lock`): a different split algorithm yields a new version hash instead of silently different data. It is stored in `dataset_versions.version_hash`, and every MLflow run will log it (fine-tuning stage).

**Idempotency.** The load runs in one transaction that starts with `BEGIN IMMEDIATE`, so it holds SQLite's write lock before it looks anything up. If the hash is new, the version, any missing intents and all samples are inserted together; a crash leaves no half-loaded version. If the hash already exists, nothing is inserted and only `loaded_at` is refreshed (which keeps that version "current"), but first the stored rows are compared with the dataset being loaded: a missing, extra or altered sample (text, split or label), a wrong `row_count`, or an intent whose name changed fails the run with an `EtlError` that says what differs. Running it twice therefore changes nothing but `loaded_at`.

- **Concurrent runs** queue for the write lock (up to the 5 s busy timeout); the second one then finds the committed version and skips. Both exit 0, one logs "loaded", the other "skipped". Without the lock, the loser got a raw `UNIQUE` violation. A database error that still happens (a dataset that violates the schema, or a lock held past the timeout) is reported as an `EtlError` naming the cause.
- **Provenance:** `dataset_versions.source_name` / `source_revision` record the run that *first* stored a version. Identical cleaned content read from a different upstream revision is, by definition, the same version, so it is skipped with a WARNING that shows both revisions; it is not an error.
- **Safety nets:** `version_hash` and `(dataset_version_id, text)` are UNIQUE in the schema.

**Logging.** Rows extracted; per step rows in / out / dropped (per split); per-split row counts, class count, smallest/largest class and imbalance ratio (max/min; per-class counts at DEBUG); time per stage and in total; a final line with the version hash and whether the run loaded or skipped. With the pinned revision the train set has an imbalance ratio of about 5.3 (28 to 149 rows per class), which is what the class-imbalance experiment in the fine-tuning stage starts from.

## Dependencies

Dependencies are added per stage with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling), which updates `pyproject.toml` and `uv.lock` together.

## Data attribution

The training data is **Banking77** by PolyAI, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

- Source: <https://huggingface.co/datasets/PolyAI/banking77>, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (pinned in `configs/default.yaml`).
- Changes made by this project (ETL stage): text repaired and lowercased, label names normalized, empty rows, duplicates and conflicting labels removed, train rows overlapping the test split removed, and a validation split created from train.
- The raw data is not committed here; the ETL downloads it at run time. The cleaned rows are stored in the local SQLite database, so anyone who shares that database (for example in a Docker image or volume) or model weights fine-tuned on it should keep this attribution with it. The project's own code is MIT-licensed (see below); the data keeps its own licence.

Please cite the dataset paper:

```bibtex
@inproceedings{Casanueva2020,
    author      = {I{\~{n}}igo Casanueva and Tadas Temcinas and Daniela Gerz and Matthew Henderson and Ivan Vulic},
    title       = {Efficient Intent Detection with Dual Sentence Encoders},
    year        = {2020},
    month       = {mar},
    note        = {Data available at https://github.com/PolyAI-LDN/task-specific-datasets},
    url         = {https://arxiv.org/abs/2003.04807},
    booktitle   = {Proceedings of the 2nd Workshop on NLP for ConvAI - ACL 2020}
}
```

## License

MIT, see [LICENSE](LICENSE).
