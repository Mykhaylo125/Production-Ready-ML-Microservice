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
configs/          YAML runtime configuration (default + per-profile overrides)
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
configs/default.yaml   shared, non-secret settings (api, model, logging, database, mlflow)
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

## Dependencies

Dependencies are added per stage with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling), which updates `pyproject.toml` and `uv.lock` together.

## License

MIT, see [LICENSE](LICENSE).
