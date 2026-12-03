# Production-Ready ML Microservice

SoftServe lab assignment: take a small NLP classification model from raw data to a reproducible, tested, containerized service. The pipeline is ETL -> SQLite (SQLAlchemy + Alembic) -> fine-tuning tracked in MLflow -> FastAPI serving, orchestrated with Docker Compose. The engineering around the model (config, data lineage, logging, health checks, tests, docs) matters more than model quality.

Stack: Python managed by uv (`src/` layout), pydantic-settings + YAML config, SQLite, MLflow, FastAPI, Docker Compose, pytest, ruff, pre-commit.

Requirements and progress tracking live in `context/` (gitignored); see `CLAUDE.local.md` for workflow details.
