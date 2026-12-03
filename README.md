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
tests/            test suite
pyproject.toml    project metadata, dependencies, tooling config
uv.lock           pinned, cross-platform dependency resolution (commit it)
.env.example      documented environment variables (the real .env is never committed)
```

Configuration split: `pyproject.toml` describes the project itself; YAML files (added with the config stage) describe how the application runs.

## Dependencies

Dependencies are added per stage with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling), which updates `pyproject.toml` and `uv.lock` together.

## License

MIT, see [LICENSE](LICENSE).
