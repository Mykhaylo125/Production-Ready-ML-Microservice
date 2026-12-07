# Configuration

> Detail page of the [project README](../README.md).

`ml_service.config.get_settings()` loads all settings once (typed with pydantic-settings). Nothing else reads the environment.

```text
configs/default.yaml   shared, non-secret settings (api, model, serving, logging, database, mlflow, etl, training)
configs/dev.yaml       dev overrides (DEBUG logs, no shutdown drain)
configs/prod.yaml      prod overrides (JSON logs, listen on 0.0.0.0, MLflow at http://mlflow:5000)
.env                   local only, never committed; see .env.example
```

- **Profile:** `APP_ENV=dev|prod` (default `dev`). The profile file is deep-merged over `default.yaml`. These are unrelated to Docker Compose profiles, which only choose which services start.
- **Precedence (highest first):** environment variables > `.env` > YAML. Override any value with a double-underscore path: `API__PORT=9000 LOGGING__LEVEL=WARNING`.
- **Paths:** committed defaults do not depend on the working directory (the config directory and a relative `database.path` are anchored to the project root). Anything you set yourself is taken as given, relative to the current directory. Containers set absolute values.
- **Empty means none:** `TRAINING__MAX_SAMPLES_PER_SPLIT=` is read as `None`. On a field that cannot be null it fails validation.
- **Fail fast:** a missing file, unknown key, wrong type or unknown profile raises `ConfigError` at startup and names the field.
- **Secrets** belong in `.env` only. Unknown YAML keys are rejected, so a pasted secret fails startup. There are no secret fields yet.
