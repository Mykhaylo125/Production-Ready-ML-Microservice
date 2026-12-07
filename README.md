# Production-Ready ML Microservice

A small NLP classification model taken from raw data to a reproducible, tested, containerized service.

Planned pipeline: ETL -> SQLite (SQLAlchemy + Alembic) -> fine-tuning tracked in MLflow -> FastAPI serving, orchestrated with Docker Compose.

> Status: work in progress. Done: data layer, ETL, fine-tuning, serving, observability, containerization. Still to come: the test suite write-up (behavioral tests) and the final documentation pass.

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
  train/          fine-tuning: data, model, trainer, MLflow tracking, promote
  api/            FastAPI service: app factory, routes, health probes, middleware, schemas, errors, classifier, inference runner
configs/          YAML runtime configuration (default + per-profile overrides)
migrations/       Alembic migrations: the only place the database schema is defined
alembic.ini       Alembic settings (the database URL comes from the app config, not from here)
tests/            test suite
.pre-commit-config.yaml  commit-time checks (gitleaks, ruff, pyright)
.github/pull_request_template.md  PR description structure
Dockerfile.mlflow / .etl / .train / .serve, compose.yaml   one image per concern + the Compose orchestration (see Containerization)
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
uv run pytest                     # unit tests
uv run pytest -m behavioral       # model behavior tests (need models/, see Testing)
uv run pre-commit run --all-files # run every hook on the whole repo
```

The pre-commit hooks run ruff check, ruff format and pyright through `uv run --locked`, so they use the
versions pinned in `uv.lock`. If a hook rewrites a file, the commit fails: review, `git add` the changes and
commit again. Do not bypass with `--no-verify`; the hook is a local safety net, not a replacement for review.

## Configuration

All settings are loaded once by `ml_service.config.get_settings()` (typed with pydantic-settings); nothing else reads the environment.

```text
configs/default.yaml   shared, non-secret settings (api, model, serving, logging, database, mlflow, etl, training)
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
- **Empty means none:** an empty override such as `TRAINING__MAX_SAMPLES_PER_SPLIT=` is read as `None` (clears the sample cap); on a field that cannot be null it fails validation.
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

## Fine-tuning

`distilbert/distilbert-base-uncased` (pinned to a commit SHA in `model.revision`) is fine-tuned for 77-way intent classification on the dataset version ETL loaded. Training reads its rows from SQLite (`db/repository.py: load_samples`), never from a raw file. It is fully driven by the `training` section of `configs/default.yaml` and tracked in MLflow, which is the system of record for hyperparameters, metrics, the data version and the model versions.

```bash
docker compose up -d mlflow                                   # tracking server, UI at http://localhost:5000
uv sync                                                        # dev + train + mlflow groups (see [tool.uv] default-groups)
uv run python -m ml_service.train run                          # every experiment in training.experiments
uv run python -m ml_service.train run --experiment full_ft     # just one (repeatable)
uv run python -m ml_service.train promote                      # register + test once + export the best run
uv run python -m ml_service.train all                          # run, then promote (what the container executes)
```

Exit code 0 means success; a failure is logged with its traceback and exits 1. Quick/CPU run: `TRAINING__MAX_SAMPLES_PER_SPLIT=256 TRAINING__EPOCHS=1 uv run python -m ml_service.train all` (the cap applies to train, val and test alike).

### Method

The Hugging Face `Trainer` owns the loop; the project only adds what it has no switch for.

| Concern | Choice |
|---|---|
| Loss | Cross-entropy over the 77 logits, `L = -log softmax(z)_y`, in fp32. With `imbalance: weighted_ce`, class weights `w_c = N / (K * n_c)` (inverse frequency; all ones when balanced) via `compute_loss_func`, normalized by the sum of the weights in the batch. One imbalance correction at a time. |
| Optimizer | AdamW with decoupled weight decay 0.01, not applied to biases and LayerNorm (Trainer default). Frozen parameters get no gradient. |
| Schedule | Linear warmup over 6% of the steps, then linear decay to 0 (`warmup_steps` as a float is a ratio in Transformers 5). |
| Regularization | Gradient clipping at global L2 norm 1.0. Dropout stays as in the pretrained config; it also stays active in frozen blocks, because `Trainer` calls `model.train()` on the whole model (harmless noise, noted, not fixed). |
| Batching | Dynamic padding (`DataCollatorWithPadding`): each batch is padded to its longest sample. Tokenization truncates only at the model's own limit (512 positions), so nothing is cut earlier. The longest sample is logged as `max_token_len`. |
| Attention | `attn_implementation="eager"`: PyTorch's fused attention rejects attention dropout on MPS (`NotImplementedError`). Same math, short inputs. |
| Selection | Evaluated on the validation split every epoch; the epoch with the best **macro-F1** is restored (`load_best_model_at_end`). Macro-F1 weights all 77 intents equally; accuracy would let the large classes hide failures on small ones. |
| Test split | Used once, in `promote`, for the chosen model only. It never influences selection. |
| Reproducibility | One seed drives the head initialization, shuffling and the optional subsample. The head is seeded right before creation, so every experiment starts from identical weights. MPS is not bit-for-bit deterministic, so expect small metric differences between runs on the same data. |

**Experiments (axis 1: how much of the network is trained).** Same seed, epochs, batch size and data version; only the strategy and its learning rate differ.

| Name | Trainable | Learning rate |
|---|---|---|
| `head_only` | `pre_classifier` + `classifier` (encoder frozen: feature extraction baseline) | 1e-3 |
| `partial_ft` | last 2 of 6 transformer blocks + head | 5e-5 |
| `full_ft` | everything | 5e-5 |
| `full_ft_weighted_ce` | everything, class-weighted cross-entropy (axis 2, on the best axis-1 strategy) | 5e-5 |

The learning rates differ on purpose: a randomly initialized head on frozen features needs a much larger step than a pretrained encoder being nudged, so the head-only comparison has a learning-rate confound. Treat it as a baseline, not a controlled ablation. The class-imbalance axis (`imbalance: none | weighted_ce`) is configured per experiment; `full_ft_weighted_ce` repeats the winning `full_ft` with only the loss changed. Because it is listed here, a plain `train run` / `train all` runs all four experiments (about 35 minutes on CPU on the full data); use `--experiment NAME` to run a subset.

### Results: experiment comparison

Run in Docker on CPU through Compose (`TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4`): all rows of data version `7cc353ac1950` (7993 train, 1999 val), seed 42, batch size 32, 4 epochs, longest sample 98 tokens. Validation macro-F1 per epoch is the selection metric; all three runs are in the MLflow experiment `ml-service`.

| Run | Trainable parameters | LR | Val macro-F1 per epoch (1-4) | Best val macro-F1 | Val accuracy | Train time (CPU) |
|---|---|---|---|---|---|---|
| `head_only` | 0.65M | 1e-3 | 0.272, 0.501, 0.596, 0.624 | 0.624 | 0.646 | 268 s |
| `partial_ft` | 14.8M | 5e-5 | 0.571, 0.772, 0.842, 0.853 | 0.853 | 0.867 | 407 s |
| `full_ft` | 67.0M | 5e-5 | 0.713, 0.854, 0.886, 0.894 | 0.894 | 0.900 | 679 s |
| `full_ft_weighted_ce` | 67.0M | 5e-5 | 0.730, 0.857, 0.889, 0.901 | **0.901** | 0.904 | 714 s |

**What changed and why.** The only thing that differed between runs is how much of DistilBERT is allowed to learn (and the learning rate that suits it). `head_only` is the baseline: the pretrained encoder is frozen and only the classification head is trained, which tests whether the pretrained features already separate 77 banking intents. They do not: the head alone reaches 0.62 macro-F1. Unfreezing the last two transformer blocks (`partial_ft`) adds 14M trainable parameters and gains 23 points, because the top blocks can now re-purpose general language features for intent distinctions such as `card_arrival` against `card_delivery_estimate`. Training everything (`full_ft`) gains a further 4 points at 1.7x the training time, so the returns diminish: most of the benefit comes from adapting the upper layers. `full_ft` was selected because it has the best validation macro-F1; its extra training time is the price of those last points. The head-only learning rate (1e-3) is deliberately 20x higher than the others, so that comparison has a learning-rate confound, and every model was still improving at epoch 4 (the best epoch was the last one for all three), so the absolute numbers are under-trained rather than converged. With a single seed, differences below about one point should not be read as real; the gaps here are much larger than that.

**Axis 2: class imbalance.** `full_ft_weighted_ce` repeats the winning `full_ft` with one change, inverse-frequency class weights in the cross-entropy (`w_c = N / (K * n_c)`, so a class with a fifth of the average size counts five times as much per example). The train split has a max/min class ratio of 5.3, so rare intents contribute little to the plain loss, and macro-F1 is exactly the metric that exposes that. Result: best validation macro-F1 rose from 0.894 to 0.901 (+0.7 points) and validation accuracy from 0.900 to 0.904, at 5% more training time. That is a small effect, and it comes from a single seed, so it is evidence that weighting does not hurt and probably helps slightly, not proof of a gain. The imbalance here is mild, and the other candidates (weighted sampling, downsampling) were not run.

**Selected model.** By the rule "highest validation macro-F1", `promote` picked `full_ft_weighted_ce` and registered it as `banking-intent-classifier` version 2 (alias `champion`), evaluated once on the test split: **macro-F1 0.915, accuracy 0.915**. Version 1 is the earlier `full_ft` selection (test macro-F1 0.912, accuracy 0.912); it stays in the registry, only the alias moved. The 0.3-point test difference confirms the direction but is within what a different seed could change. The test set is the official, almost perfectly balanced split (39-40 rows per class), while the validation split inherits the training imbalance (7-38 rows per class), which is why test macro-F1 is higher and validation macro-F1 is the noisier of the two. Both versions were scored on the test split, but selection used validation only; the test numbers never decided anything.

### What MLflow records

Each experiment is one run (`mlflow.set_tracking_uri(settings.mlflow.tracking_uri)`, passed explicitly, never through `MLFLOW_TRACKING_URI`; under Compose the URI is `http://mlflow:5000`, the service name).

- **Params:** strategy, learning rate, imbalance method, epochs, batch size, weight decay, warmup ratio, clip norm, seed, sample cap, longest token length, trainable/total parameter counts, device, base model + revision, and `data_version` (the ETL hash).
- **Tags:** `data.version_hash`, `data.source_revision`, `data.rows_train/val`, `base_model.revision`, `stage` and `model_uri`. MLflow adds the git commit itself.
- **Metrics:** per logging step `train_loss`, `grad_norm`, `learning_rate`; per epoch `eval_loss`, `eval_accuracy`, `eval_macro_f1`; summary `best_val_macro_f1`, `best_epoch`, `train_seconds`.
- **Artifacts:** the model and tokenizer (`mlflow.transformers.log_model`, best-epoch weights), `val_per_class_report.csv`, `label_map.json`.

The model is named by a pinned `pip_requirements` list because MLflow's own inference wants packages this project does not use (`torchvision`). MLflow 3 no longer supports the file store, so the server uses SQLite.

**Artifacts go through the tracking server.** The server runs with `--serve-artifacts --artifacts-destination /mlflow/artifacts`, so clients upload over HTTP (`/api/2.0/mlflow-artifacts/...`) and never need a path that exists only inside the training container. Runs are created with the artifact root `mlflow-artifacts:/`. After a run there is no `mlruns/` directory next to the code; the files are in the `mlflow-data` volume. MLflow 3 rejects unknown `Host` headers, so `Dockerfile.mlflow` lists `mlflow:5000` in `--allowed-hosts`.

### Choosing and registering the best run

`promote` selects, among finished runs with the same data version and sample cap, the one with the highest `best_val_macro_f1`, loads its model, evaluates it once on the test split, registers it as a new version of `mlflow.registered_model_name`, exports it, and only then gives it the `champion` alias (aliases replace the deprecated registry stages), so the registry never advertises a version whose export does not exist. The model version carries the tags `data.version_hash`, `data.source_revision`, `base_model.revision`, `run_id`, `val_macro_f1` and `test_macro_f1`, so for any version the question "exactly what data trained this?" is answered by its tags. Running `promote` again registers another version.

### How the model is loaded at serving time

`promote` also exports the registered version to `training.export_dir/<registered_model>/<version>/` (default `models/banking-intent-classifier/1/`): a standard Hugging Face directory (`model.safetensors`, `config.json`, tokenizer files) plus `manifest.json` (registered version, run id, data version, base model and revision, validation and test metrics, intent names). Serving loads exactly that directory, named in its configuration, with `AutoModelForSequenceClassification.from_pretrained(path)`, from a shared volume. It does not contact MLflow and does not need the training container. The directory is written to a temporary name and renamed into place, so a reader never sees a half-written model. Exported versions are immutable: if the target directory already exists (for example left over after resetting the MLflow volume but not the model store), `promote` fails with an explanation instead of replacing it. `manifest.json` is the proof that the API serves the fine-tuned weights and not the pretrained base model.

### Docker

`Dockerfile.mlflow` (tracking server) and `Dockerfile.train` (the job) are multi-stage uv builds with a non-root user and the dependency layer before the code. The train image uses CPU-only PyTorch (a `[tool.uv.sources]` rule applies to Linux only; macOS resolves from PyPI) and runs `python -m ml_service.train all`. Docker on macOS cannot use the Apple GPU, so container runs are CPU and use a small sample by default (`TRAIN_MAX_SAMPLES=1000`, `TRAIN_EPOCHS=2`; `TRAIN_MAX_SAMPLES=` set empty trains on all rows, the same as `TRAINING__MAX_SAMPLES_PER_SPLIT=` outside Compose); a native run on MPS is faster against the same MLflow container. Measured on a 15-CPU Docker VM, full fine-tuning ran at about 42 training samples/s (head-only about 78), i.e. roughly 3 minutes per epoch on the full train split.

```bash
docker compose --profile '*' config -q   # validate the Compose file (every service sits behind a profile)
docker compose up -d mlflow         # tracking server (healthcheck on /health)
docker compose run --rm train       # ETL (must exit 0) -> MLflow healthy -> train + promote
TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4 docker compose run --rm train   # all rows, 4 epochs
```

`train` depends on `etl` (`service_completed_successfully`) and on `mlflow` (`service_healthy`), so `docker compose run --rm train` starts whatever is missing, in order. The `etl` service applies the migrations and loads the data into the `app-data` volume (idempotent, so re-running it is a no-op); `train` reads that volume and writes the export to `model-store`. Profiles, the three workflows and the proofs that the ordering holds are in [Containerization](#containerization).

## Model serving

FastAPI service under `src/ml_service/api/`, started with `python -m ml_service.api` (host, port and grace period come from the config). OpenAPI docs: `http://localhost:8000/docs`.

```bash
uv run python -m ml_service.api       # needs data/app.db (alembic upgrade head + ETL) and the exported model
curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' \
     -d '{"text": "my card has not arrived yet"}'
# {"intent":"card_arrival","confidence":0.90,"model_version":"2","request_id":"..."}
curl -s localhost:8000/api/v1/model   # lineage of the loaded artifact
```

| Route | Purpose |
| --- | --- |
| `POST /api/v1/predict` | `{"text": ...}` -> `{intent, confidence, model_version, request_id}` |
| `GET /api/v1/model` | version, run id, data version, base model + revision, validation/test metrics, device |
| `GET /health` | liveness: `{"status": "ok"}` while the process answers (see [Observability](#logging-health-checks-and-input-limits)) |
| `GET /ready` | readiness: 200 `{"status": "ready", "model_version": ...}` when the model is loaded and the service is not shutting down, else 503 |

### Which model is served

The configuration names one exact artifact: `serving.model_root` (default `models/`) plus `serving.model_version` (an explicit number, never "latest"), resolved to `<model_root>/<mlflow.registered_model_name>/<version>/`, the directory `promote` exported. The service reads nothing from MLflow and does not need the training container.

- **Delivery mechanism:** the `model-store` named volume. The train service writes to it; the `api` service mounts it **read-only** at `/models`. Outside Compose it is just the `models/` directory.
- **It is the fine-tuned model, not the base one.** Startup refuses to run unless the directory's `manifest.json` has the pinned version, and the model's head has exactly the manifest's intents with matching `id2label` (the pretrained base checkpoint has no 77-way head). It also checks the database's `intents` table against the manifest, so ids mean the same thing in the model and the data layer. `GET /api/v1/model` and the startup log return the lineage that proves it: registered version, MLflow run id, data version hash, base model revision, validation and test macro-F1.
- **One schema for both sides:** `ml_service/manifest.py` defines the manifest (and `MANIFEST_NAME`) once; `promote` builds its manifest from it and the API validates against it, so the two cannot drift apart. Extra keys in a manifest are tolerated.
- **No prompt template:** this is a classifier, not an LLM, so there is nothing to version-control beyond the model and tokenizer files.
- Compose: the pin lives in `configs/default.yaml` (`"2"`, the champion of the recorded experiments). A model trained inside Compose on the small CPU sample is version 1 in a fresh registry, so run it with `SERVING__MODEL_VERSION=1 docker compose up api`.

### Concurrency and timeouts

Model inference is synchronous, CPU/GPU-bound work, so it must not run on the event loop. Alternatives considered:

| Option | Why not |
| --- | --- |
| model call inside an `async def` handler | freezes every other request while it runs |
| plain `def` handler | runs in Starlette's shared ~40-thread pool: many parallel forward passes fight over the same cores, and nothing bounds the wait |
| process pool | one model copy per worker plus serialization, no gain for a 67M-parameter model |

Chosen: one dedicated worker thread (`InferenceRunner`, `inference.py`). Torch releases the GIL, so the loop keeps serving other requests, and forward passes run one at a time. Requests queue for the worker up to `serving.max_pending_requests`; beyond that they fail at once with a 503 instead of building an unbounded queue. Each prediction is awaited with `api.request_timeout_seconds` (default 5 s, queue wait included); on expiry the client gets a 504. A warm single prediction takes about 8 ms on the M-series GPU, so 5 s is generous but not infinite.

Known limitation: asyncio can stop waiting for a thread but cannot kill it, so a timed-out forward pass still finishes in the background. The single worker and the cap on pending work bound how much of it can pile up, and the cap counts work until it really ends, not until the caller gave up.

Prediction logging (`predictions` table) is also synchronous SQLite, so it runs as a background task after the response, off the loop. A failed write is logged and never turns a successful prediction into an error.

### Errors

Every failure has one body shape, whichever internal exception caused it:

```json
{"error": {"code": "inference_timeout", "message": "...", "request_id": "...", "details": null}}
```

| Status | `code` | When |
| --- | --- | --- |
| 422 | `validation_error` | body is not valid (`details` lists the fields) |
| 413 | `input_too_long` | text longer than `serving.max_text_chars` (the message states the size and the limit) |
| 413 | `request_too_large` | `Content-Length` above `api.max_body_bytes`, refused before the body is read |
| 404 / 405 | `not_found` / `method_not_allowed` | unknown route or method |
| 500 | `inference_failed` | the model raised on this input |
| 500 | `internal_error` | anything unexpected; details are logged, never returned |
| 503 | `service_overloaded` | pending cap reached |
| 503 | `model_unavailable` | request arrived while the service is not running |
| 504 | `inference_timeout` | no answer within `api.request_timeout_seconds` |

Domain errors are `ApiError` subclasses (`errors.py`); handlers translate them. The one catch-all handler is an app-boundary safety net that logs the traceback and returns a generic 500. Each response carries an `X-Request-ID` header: the client's own id if it is a short `[A-Za-z0-9._-]` string, otherwise a generated one. The same id is stored with the prediction. Every handled error is logged: expected conditions (bad input, oversized input, overload, timeout, unknown route) as warnings, with the field names but never the submitted values; a 500 is logged as an error with its traceback, including the chained cause behind the generic client message.

### Unknown intents

The classifier is closed-set (77 intents), so out-of-domain text still gets some intent. When the top softmax probability is below `serving.min_confidence` (0.6) the API answers `unknown` and stores the prediction without an intent. The value was chosen from the validation split (1,999 rows, accuracy 0.903) of the served model:

| threshold | predictions kept | accuracy of kept | correct predictions rejected | 12 hand-written off-topic sentences rejected |
| --- | --- | --- | --- | --- |
| 0.4 | 96.6 % | 0.923 | 1.2 % | 75 % |
| 0.5 | 93.0 % | 0.945 | 2.8 % | 83 % |
| **0.6** | **89.9 %** | **0.956** | **4.9 %** | **100 %** |
| 0.7 | 85.1 % | 0.967 | 8.9 % | 100 % |
| 0.8 | 77.5 % | 0.981 | 15.9 % | 100 % |

0.6 is the first value that rejects every off-topic sentence while losing under 5 % of correct predictions; 0.7 doubles that loss for no gain on this set. The off-topic set is only a sanity check (twelve sentences), not a benchmark, and softmax confidence is uncalibrated, so treat the threshold as a heuristic.

### One intent per message

The model gives one label per message. If a message holds two requests, for example `I lost my card and also want to change my pin`, the answer covers only one of them (`change_pin` here, with 0.95 confidence), and the response does not say that the other was ignored. Clients should treat the intent as "the main request", not as a full reading of the message. See bug 3 in the [bug report](#bug-report-what-accuracy-hid).

### Stored predictions and privacy

Each served prediction is stored (request id, intent, confidence, model version, time). Raw user text can be sensitive, so only the first `serving.stored_text_max_chars` (200) characters are kept; set it to 0 to store none.

### Lifespan and graceful shutdown

Startup and cleanup live in FastAPI's lifespan. On start it opens the database, loads and warms up the model and checks that both agree; any failure aborts startup with a message (and releases what was already opened). On SIGTERM the service first drains (see [Observability](#logging-health-checks-and-input-limits)), then uvicorn stops accepting connections and waits up to `api.shutdown_timeout_seconds` (10 s, the same setting as `--timeout-graceful-shutdown`) for in-flight requests, which is far more than the few milliseconds a prediction takes; then the lifespan stops the inference worker, disposes the database engine and releases the model (and the GPU cache). In Compose `stop_grace_period` is 15 s, deliberately longer than the 2 s drain plus the 10 s grace period, otherwise Docker would SIGKILL the process while it drains.

### Logging, health checks and input limits

**Logs** go through Python's `logging`, configured once per entrypoint (`logging_setup.py`; ETL, training and the API share it). `logging.format` is `text` in dev and `json` in prod: one JSON object per line, so any log aggregator can ingest it. uvicorn's own loggers are routed through the same handler and its access log is replaced by the request line below, so nothing on stdout is in another format. A line looks like this (`jq -c .` over the container output parses every line):

```json
{"timestamp": "2026-12-07T10:15:02.314+00:00", "level": "INFO", "logger": "ml_service.api.routes", "message": "Inference: 17 chars, 8.2 ms, card_arrival (0.97)", "request_id": "5f0c...", "input_chars": 17, "latency_ms": 8.2, "intent": "card_arrival", "confidence": 0.9712, "unknown": false}
```

| Field | Meaning |
| --- | --- |
| `timestamp`, `level`, `logger`, `message` | always present; the timestamp is UTC with millisecond precision |
| `request_id` | present on every record written while a request is handled (also in the background task that stores the prediction), absent at startup and in ETL/training |
| `exception` | the full traceback, on every error record that has one |
| other keys | structured fields of that event (`method`, `path`, `status`, `duration_ms`, `input_chars`, `latency_ms`, `load_seconds`, ...) |

What is logged, and at which level:

| Event | Level | Content |
| --- | --- | --- |
| startup, model load, ready, drain, shutdown, stopped | INFO | model load time in `load_seconds` (includes the warm-up pass), model lineage, device, profile |
| every request | INFO | `Request` line: method, path, status, `duration_ms` (probes `/health` and `/ready` only at DEBUG: orchestrators poll them every few seconds) |
| every prediction | INFO | `Inference` line: `input_chars`, `latency_ms`, intent (or `unknown`), confidence |
| handled errors (4xx/5xx from domain errors, validation, 404...) | WARNING | code and message; a server-side fault (500) is ERROR with the traceback and its chained cause |
| unhandled exceptions | ERROR | traceback; the client only gets a generic 500 with the request id |

**Request id.** The `X-Request-ID` header (the client's, if it matches `[A-Za-z0-9._-]{1,64}`, else a generated one) is set by the middleware, echoed in the response header and in the error body, stored in `predictions.request_id`, and stamped on every log record through a context variable. To trace one request: `grep <request_id>` the logs, or look the id up in the table.

**Privacy.** The user's text is never logged, at any level: the `Inference` line has its length only, and validation errors log field names, not values. The `predictions` table keeps a truncated copy (`serving.stored_text_max_chars`). This is covered by a test that sends a marker string through a successful, an oversized and an invalid request at DEBUG and searches every record.

**`/health` and `/ready`** are unversioned probes, outside `/api/v1`.

| Endpoint | Answers 200 when | Does not check |
| --- | --- | --- |
| `/health` (liveness) | the process responds | any dependency: restarting the process would not fix a database problem, so it must not trigger one |
| `/ready` (readiness) | the model is loaded and the service is not shutting down | the database: a failed audit write never fails a prediction, so it does not make the service unable to serve |

Two limits of what a probe can observe, because of how uvicorn works:

- uvicorn starts listening only after startup (the model load) finished, so before that a probe sees "connection refused", not a 503. The not-loaded state is still modelled (an app whose lifespan has not run answers 503 on `/ready`, which is tested), and a failed load makes the process exit instead of serving half-ready.
- on SIGTERM uvicorn closes its socket immediately, so a flag set in the lifespan shutdown could never be seen. `DrainingServer` (`api/__main__.py`) therefore flips `/ready` to 503 first and keeps serving for `api.shutdown_drain_seconds` (2 s in the default config, 0 in dev), so a load balancer can stop routing here before connections are refused. Requests that still arrive during the drain are answered normally. Try it: `docker compose up -d api`, `docker compose kill -s SIGTERM api` and `curl -i localhost:8000/ready` within two seconds: 503, then connection refused.

**Input limits** are enforced before any inference:

- `serving.max_text_chars` (1000, an order of magnitude above the longest banking77 message; the model itself takes at most 512 tokens and truncates beyond that): longer text is rejected with 413 `input_too_long`, e.g. "Request rejected: the text has 1203 characters, which exceeds the configured input limit of 1000".
- `api.max_body_bytes` (16384): a request declaring a larger `Content-Length` is refused with 413 `request_too_large` before its body is read or parsed. A chunked upload without a length header is not caught by this one (only by the text limit, after parsing); a reverse proxy in front of the service should cap it too.

**Secret scanning.** [Gitleaks](https://github.com/gitleaks/gitleaks) runs as a pre-commit hook on every commit (`.pre-commit-config.yaml`, pinned release; pre-commit fetches the Go toolchain itself), so a staged secret blocks the commit. `.env` is gitignored and `.env.example` documents the contract. The hook only sees staged changes, so the whole history is scanned separately, with the official image from GHCR (the Docker Hub mirror `zricethezav/gitleaks` can be blocked by organisation policy; the repository is mounted read-only):

```bash
docker run --rm -v "$PWD:/repo:ro" ghcr.io/gitleaks/gitleaks:v8.30.1 git /repo --redact
```

Scan record (2026-12-07, Gitleaks v8.30.1, default ruleset, all branches): **52 commits scanned (every non-merge commit; merges carry no diff), about 850 KB, no leaks found**. `git log --all -- .env` is empty, so `.env` was never committed. Re-run the scan before the final `dev` -> `main` PR.

Hook check (2026-12-07): a staged file containing a random, GitHub-token-shaped string made `pre-commit run gitleaks` fail with exit code 1 (`RuleID: github-pat`, file and line reported, the secret redacted); pre-commit aborts a commit on that exit code. The file was removed afterwards. To repeat it: `echo 'GITHUB_TOKEN=ghp_<36 random letters and digits>' > scratch_secret.txt && git add scratch_secret.txt && uv run pre-commit run gitleaks`, then `git reset -q scratch_secret.txt && rm scratch_secret.txt`.

### Docker

`Dockerfile.serve` is a multi-stage uv build (only the `serve` dependency group: no MLflow) with CPU-only PyTorch and a non-root user (uid 10001, like the ETL and train images, so it can write to the shared `app-data` volume). How it is started, alone or after training, is described in [Containerization](#containerization).

## Containerization

One image per concern, because each has its own dependencies and lifecycle:

| Image (Dockerfile) | Compose service | Kind | Installs (uv group) | Lifecycle |
|---|---|---|---|---|
| `Dockerfile.mlflow` | `mlflow` | long-running service, UI on `:5000` | `mlflow` | runs until stopped; healthcheck on `/health` |
| `Dockerfile.etl` | `etl` | batch job | base dependencies only (no torch, no MLflow) | migrates, loads the data, exits 0 |
| `Dockerfile.train` | `train` | batch job | `train` (CPU-only torch, `mlflow-skinny`) | fine-tunes, promotes, exits 0 |
| `Dockerfile.serve` | `api` / `api-full` (same definition, see Ordering) | long-running service, `:8000` | `serve` (CPU-only torch, FastAPI; no MLflow) | runs until stopped; healthcheck on `/ready` |

Every image is a multi-stage uv build (a builder stage installs the locked dependencies, the slim `python:3.14-slim` runtime stage only gets the finished virtualenv), runs as a non-root user (uid 10001) and copies `pyproject.toml` + `uv.lock` and installs the dependencies *before* copying `src/`, so a code change does not reinstall them. `.dockerignore` keeps `.git`, `.env`, `tests/`, local data and models out of the build context. MLflow is built from `python:3.14-slim` with the locked `mlflow` group instead of the official image, so it is installed the same way, from the same lockfile, as everything else.

### Workflows

Compose profiles (unrelated to the `APP_ENV` application profiles) decide which services take part: `full` = `mlflow`, `etl`, `train`, `api-full` (raw data to a running API); `pipeline` = `mlflow`, `etl`, `train` (produces the model); `serve` = `api` (consumes an existing one).

```bash
# 1. Full run, raw data -> running API (first run on empty volumes: ETL, train on the small CPU sample, serve)
SERVING__MODEL_VERSION=1 docker compose --profile full up -d --build --wait

# 2. Retraining only: etl (exit 0) + mlflow (healthy) come up first, then train; no API involved
docker compose run --rm train

# 3. Serving only, from an existing model: never starts etl, train or mlflow
docker compose up -d api

# stop everything (services behind a profile are only stopped when the profile is selected)
docker compose --profile '*' down
```

No `--profile` flag is needed for commands 2 and 3: naming a service on the command line activates its profiles and starts its dependencies (see proof 5). Only a bare `docker compose up` needs profiles, because without them nothing is selected.

Validate the file before relying on it: `docker compose --profile '*' config -q` (silent when valid; the plain `docker compose config -q` renders an empty project, because every service sits behind a profile). The `api` and `api-full` services publish the same port, so run one or the other.

**Ordering** (encoded in `compose.yaml`, two different mechanisms on purpose):

```text
etl   --(service_completed_successfully)--> train --(service_completed_successfully)--> api-full
mlflow --(service_healthy)----------------> train
```

- A batch job is waited for with `service_completed_successfully` (it must *exit 0*; "started" or "healthy" would be meaningless for a container that is supposed to exit). A long-running service is waited for with `service_healthy`, which only works because `mlflow` defines a `healthcheck`.
- **Two API services, one definition.** "Serving waits for training" must hold in the full run, but serving alone must not wait for (or start) anything, and a single service cannot be both. Compose starts the dependencies of any service you target, even from a profile that is off, so a hard `depends_on: train` on a shared `api` would make `docker compose up api` rerun ETL and training. `required: false` does not solve it either: it makes the dependency optional, and an optional dependency that *fails* is tolerated, so the API started right after a failed training run (observed, see the proofs). The shared settings therefore live once in an `x-api` block; `api` (profile `serve`) adds nothing, `api-full` (profile `full`) adds the hard dependency on `train`.

**Model version.** The API serves the exact version pinned in `configs/default.yaml` (`serving.model_version: "2"`, the champion of the recorded experiments), never "latest". On empty volumes the first training run exports version `1`, so the full-run command overrides the pin with `SERVING__MODEL_VERSION=1`. On a store that already has versions, use the number `train` logs at the end (`models/banking-intent-classifier/<n>/`). A wrong or missing version makes the API exit at startup with a message naming it, instead of serving some other model.

**Serving-only prerequisites.** Serving does not rerun ETL or training, so the volumes must already be populated: `model-store` with the pinned version, and `app-data` with the migrated database (the API cross-checks the `intents` table against the model manifest). Both are named volumes that survive `docker compose down`; `down -v` deletes them.

**Volumes.** `app-data` (SQLite, written by ETL, predictions written by the API), `model-store` (exported model: written by `train`, mounted read-only into `api`), `mlflow-data` (MLflow backend store and artifacts), `hf-cache` (dataset and base-model downloads).

### Ordering proofs

Each rule was broken on purpose and the result observed (2026-12-07, Docker Compose 5.8). Everything ran in a throwaway project (`-p ml-service-proof`, its own containers and volumes), with a small override piped to `-f -` so no file changes. `ports: !reset []` lets it coexist with a running stack. Remove the project with `docker compose -p ml-service-proof down -v`.

**1. ETL fails, so training never starts.** A dataset revision that does not exist makes `etl` exit 1:

```bash
cat <<'EOF' | docker compose -p ml-service-proof -f compose.yaml -f - --profile pipeline up train; echo "up exit code: $?"
services:
  mlflow: {ports: !reset []}
  etl:
    environment: {ETL__DATASET_REVISION: "0000000000000000000000000000000000000000"}
EOF
```

Result: `etl` `Exited (1)`; `up` exit code 1 with `service "etl" didn't complete successfully: exit 1`; `train` stayed `Created` (`StartedAt` 0001-01-01, empty log). MLflow had started in parallel and was healthy; Compose logged `mlflow ... Skipped: ... interrupted by the unmet condition ... of service "etl"`, i.e. it stops waiting as soon as one dependency can never be met.

**2. Training waits until MLflow is healthy, not merely started.** MLflow is delayed by 30 s. An overridden `entrypoint` also clears the image's `CMD`, so the real command has to be repeated (without it the container exits 0 after the sleep):

```bash
cat <<'EOF' | TRAIN_MAX_SAMPLES=256 TRAIN_EPOCHS=1 docker compose -p ml-service-proof -f compose.yaml -f - --profile pipeline up train
services:
  mlflow:
    ports: !reset []
    entrypoint: ["sh", "-c", "sleep 30; exec \"$@\"", "--"]
    command: ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
              "--backend-store-uri", "sqlite:////mlflow/db/mlflow.db",
              "--serve-artifacts", "--artifacts-destination", "/mlflow/artifacts",
              "--allowed-hosts", "localhost:5000,127.0.0.1:5000,mlflow:5000"]
EOF
docker events --since 15m --until "$(date +%s)" --filter event=start --filter event=die --filter event=health_status \
  --format '{{.TimeNano}} {{.Actor.Attributes.name}} {{.Action}}' | sort
```

Result (event log, UTC):

```text
13:10:34.660  mlflow  start
13:10:34.707  etl     start
13:10:36.302  etl     die exit=0
13:11:10.457  mlflow  health_status: healthy      # 36 s after start
13:11:10.795  train   start                       # 0.34 s after healthy
13:12:15.410  train   die exit=0
```

`etl` was done after 2 s, yet `train` only started once MLflow was healthy. The run then trained and exported version 1 for real (256 rows, 1 epoch).

**3a. Full run: serving never starts after a failed training.** `train` is replaced by a command that fails after 20 s:

```bash
OVR='services:
  mlflow: {ports: !reset []}
  api-full: {ports: !reset []}
  train:
    command: ["sh", "-c", "echo simulated training failure; sleep 20; exit 1"]'
docker compose -p ml-service-proof -f compose.yaml -f - --profile full up -d api-full <<<"$OVR"
```

Result: `train` `Exited (1)`; `up` exit code 1 with `api-full not started: condition "service_completed_successfully" of service "train" not met`; `api-full` stayed `Created` (`StartedAt` 0001-01-01) while `train` ran and after it failed.

**Finding while doing this.** The first design gave one `api` service `depends_on: train` with `required: false` (so that serving alone would skip it). Proof 3a showed that Compose then logs `Skipped: optional dependency "train" didn't complete successfully: exit 1` and starts the API anyway. The API only stopped because the pinned version happened to be missing from the volume; with the right version present it would have served a stale model after a failed retraining. That is why there are two services sharing one `x-api` definition (see Ordering).

**3b. Full run, success: serving starts after training has finished.** Same override with `train` replaced by `sleep 15; echo train finished`, and `SERVING__MODEL_VERSION=1`:

```bash
SERVING__MODEL_VERSION=1 docker compose -p ml-service-proof -f compose.yaml -f - --profile full up -d --wait api-full <<<"$OVR"
```

Result: `up` exit code 0 (`--wait` accepts the exited-0 batch jobs); event order `mlflow healthy` -> `train start` -> `train die exit=0` (...36.887) -> `api-full start` (...37.387, 0.5 s later) -> `api-full Healthy`.

**4a. Serving alone, model missing.** The proof volume only holds version 1 and the default pin is `"2"`:

```bash
docker compose -p ml-service-proof down      # volumes are kept
docker compose -p ml-service-proof -f compose.yaml -f - --profile serve up -d --wait api <<<'services: {api: {ports: !reset []}}'
```

Result: `up` exit code 1, `api` `Exited (3)`, the only container of the project (no etl, train or mlflow), and the log ends with `StartupError: No exported model at /models/banking-intent-classifier/2 (missing manifest.json): run promote first` and `Application startup failed. Exiting.`

**4b. Serving alone, model present.** Same command with `SERVING__MODEL_VERSION=1`.

Result: `up` exit code 0, `api` `Up (healthy)` as the only container, 0 log lines mentioning ETL, Alembic or training, `/ready` -> `{"status":"ready","model_version":"1"}`.

**5. The retraining command needs no profile flag.** `train` is behind the `pipeline` and `full` profiles, yet the documented command passes no `--profile`. Checked in an isolated project with `train` replaced by an `echo`:

```bash
docker compose -p ml-service-proof -f compose.yaml -f - run --rm train <<<'services: {mlflow: {ports: !reset []}, train: {command: ["sh", "-c", "echo TRAIN-RAN-AFTER-DEPENDENCIES"]}}'
```

Result: `etl` started and exited 0, `mlflow` became healthy, and only then did `train` run (exit code 0). The same holds for `docker compose up -d api` (profile `serve`).

**Image checks.**

- Non-root: `docker run --rm --entrypoint id ml-service-<name>` reports `uid=10001` for `mlflow`, `etl`, `train` and `api`.
- Slim runtime: `command -v uv gcc cc make git pip` finds nothing inside any of the four images (the builder stage is not shipped). Sizes: `etl` 910 MB, `mlflow` 1.34 GB, `api` 2.22 GB, `train` 2.46 GB (torch dominates the last two).
- Cache layering: after appending a comment to a file under `src/`, rebuilding `Dockerfile.serve` reused the dependency layer (`uv sync --locked ... --no-install-project`, `CACHED`) and re-ran only the steps from `COPY src` onward.

## Testing

There are two kinds of tests. Unit tests check that the code does what we wrote. Behavioral tests check how the trained model behaves on inputs that an accuracy score never looks at.

### Running the tests

```bash
uv run pytest                  # unit tests: about 20 seconds, no model weights needed
uv run pytest -m behavioral    # behavioral tests: need the exported model in models/
BEHAVIORAL_MODEL_VERSION=1 uv run pytest -m behavioral    # the same tests on another model version
uv run pytest -m behavioral -o log_cli=true --log-cli-level=INFO    # also print every failure rate
```

- A plain `uv run pytest` skips the behavioral tests. The `behavioral` marker and this default are set in `pyproject.toml`. Naming the file (`pytest tests/test_behavioral.py`) is not enough: you still need `-m behavioral`, otherwise all its tests are deselected.
- The behavioral tests use the version in `serving.model_version` (currently `2`) unless `BEHAVIORAL_MODEL_VERSION` says otherwise. They run on the CPU, which removes differences between GPUs.
- They do not need Docker or a running service. Each test run starts the real FastAPI app inside the test process (`TestClient`), with the real model and a temporary SQLite file. Nothing is written to `data/app.db` or to the Docker volumes.
- If `models/banking-intent-classifier/<version>/` does not exist, the behavioral tests are skipped with a message that names the missing folder. They never download anything.

### What the unit tests cover

There are more than 240 unit tests. None of them loads real model weights or touches the network.

| Area | Test files | What is checked |
|---|---|---|
| API endpoints | `test_api.py`, `test_api_observability.py`, `test_api_main.py` | Valid and invalid requests, the error body, the 504 timeout, the cap on pending requests, request ids, health and readiness, input limits, graceful shutdown, and that user text never appears in logs |
| Model loading | `test_api_classifier.py` | The checks at startup (manifest, version, labels) and device choice |
| ETL transform and load | `test_etl_transform.py`, `test_etl_extract.py`, `test_etl_load.py`, `test_etl_pipeline.py` | Cleaning rules, deduplication, leakage removal, stable dataset version hash, and a second run that changes nothing |
| Database layer | `test_db.py` | Migrations (also with data in the tables), constraints, UTC timestamps, current dataset version |
| Configuration | `test_config.py` | Profiles, overrides from the environment, and clear errors for broken YAML |
| Logging | `test_logging_setup.py` | JSON format and request id in every line |
| Training and promotion | `test_train_unit.py`, `test_train_end_to_end.py`, `test_train_promote.py` | Freezing strategies, class-weighted loss, metrics, MLflow runs, registry alias and model export, using a tiny model built inside the test |
| Containers | `test_containers.py` | Dockerfile, Compose and `.dockerignore` rules |
| Behavioral test helpers | `test_behavioral_helpers.py` | The typo and filler functions and the failure-budget check that the behavioral tests rely on (no model needed) |

The model is replaced by a fake in the API tests (`FakeClassifier` in `tests/api_helpers.py`), so the tests check how the API behaves and not what the model knows. The fake can answer slowly or fail on demand, which is how the timeout and error paths are tested.

### Behavioral tests

Accuracy is one number for the whole test set. It cannot tell you that the model fails on a certain kind of input. The behavioral tests follow the CheckList method ([Ribeiro et al., ACL 2020](https://arxiv.org/abs/2005.04118)): pick one capability the model should have, write inputs for it, and count how many fail. There are three test types:

- **MFT (minimum functionality test):** a simple input with a known right answer.
- **INV (invariance test):** change the input in a way that keeps its meaning. The answer must stay the same.
- **DIR (directional expectation test):** change the input in a way that must move the answer in a known direction.

The tests live in `tests/test_behavioral.py`. The inputs are in `tests/behavioral_cases.py` and are written by hand, not taken from Banking77, so they cannot overlap with the training or test data. The helpers (failure counting, typo and filler functions) are in `tests/behavioral_helpers.py`. Every test sends its text to `POST /api/v1/predict` and checks the intent in the response. This is what a client would receive, including the `unknown` answer when the confidence is below `serving.min_confidence` (0.6). The tests do not repeat that rule: the API applies it.

Each test has a **budget**: the share of cases that may fail. A budget of zero would make a test fail on one unlucky sentence, so each budget is the measured failure rate plus some room. Two tests describe weaknesses that exist today. They are marked `xfail(strict=True)`: the suite stays green now, and it turns red on the day a better model passes them, which is the signal to remove the mark and update the bug report below.

| Capability | Type | What the test does | Why the expectation is fair | Budget | v2 (served) | v1 |
|---|---|---|---|---|---|---|
| Vocabulary | MFT | 10 intents, 3 own phrasings each (30 cases): the right intent must come back | These are clear, plain requests | 25 % | 20 % | 17 % |
| Robustness: filler words | INV | Add a greeting or a thank-you | They add no banking meaning | 10 % | 4 % | 4 % |
| Robustness: punctuation | INV | End with `?`, `!!!`, `.` or `...` | People write this in many ways, the request is the same | 10 % | 2 % | 1 % |
| Robustness: typos, wrong intent | INV | Swap or drop one letter in a long word. `unknown` is accepted, another intent is not | A person reads `chnage` as `change`. Saying "I am not sure" is fine, a confident wrong answer is not | 15 % | 9 % | 9 % |
| Robustness: typos, any change | INV | Same inputs, but the answer must not change at all | Same reason, stricter | 15 % | **66 %** (xfail) | 59 % |
| Negation | DIR | Negate a sentence the model gets right: the old intent must go away | "I did not lose my card" is not a lost-card report | 25 % | **100 %** (xfail) | 88 % |
| Named entity | DIR | Add `Apple Pay`, `Google Pay` or `virtual` to a sentence: the answer must move to the intent of that product | The entity names the product the customer asks about | 20 % | 0 % | 0 % |
| Out-of-domain | MFT | 12 off-topic sentences must be answered `unknown` | The model has no "other" class, so a confident intent is always wrong | 10 % | 0 % | 0 % |

Notes on the choices:

- **Casing is not tested.** The tokenizer lowercases everything, so the test would always pass.
- **Typos have two tests** because the failures are of two very different kinds (see bug 2).
- **The off-topic list is new.** The twelve sentences used for the threshold table in [Unknown intents](#unknown-intents) were not saved. This list is kept in the repository, and all twelve are rejected at 0.6 as well.
- The INV tests start only from sentences the model already answers correctly. A wrong starting answer is a problem for the MFT, and counting it twice would hide which test found it. The negation and entity tests also skip pairs that do not qualify (a wrong affirmative answer, or a base sentence that already gives the target intent).
- A small test checks that every intent name used in the cases exists in the model, because a misspelt name would make cases fail or be skipped without notice.
- The numbers above come from one run on the CPU with the exported models in `models/`: v2 is MLflow run `418c316e6c06`, v1 is run `e2a431405dfa`, both trained on data version `7cc353ac1950` from base model revision `12040accade4`.
- The inputs are identical on every run, because the perturbations use no random numbers. The model's confidence values can still move a little with another PyTorch version or CPU, so read the rates as a baseline for this setup, not as exact values. The most sensitive case is `what time is it in Tokyo` on v2 (0.596 against the 0.6 bar), which is why the off-topic budget allows one flip.

### Bug report: what accuracy hid

The served model (v2) scores **91.5 % accuracy and 0.915 macro-F1** on the Banking77 test split. Those numbers are good, and they say nothing about the four problems below. Each one was found by the behavioral tests or by the probing that came before them.

#### Bug 1: negation is ignored

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "I did not lose my card"}'`
- **Expected:** not `lost_or_stolen_card`. `unknown` or another intent would be acceptable.
- **Actual:** `{"intent":"lost_or_stolen_card","confidence":0.71,...}`
- **How common:** all 8 negated test sentences keep their original intent on v2, and 7 of 8 on v1. Most come back with very high confidence, for example `I do not want to close my account` gives `terminate_account` at 0.96, and `my payment was not declined` gives `declined_card_payment` at 0.90.
- **v1 against v2:** the only negated sentence that v1 did not answer was `I did not lose my card`. v1 had 0.57 confidence, just under the 0.6 bar, so the API said `unknown`. v2 has 0.71 and answers `lost_or_stolen_card`. v1 was not smarter: it was only less sure. The model that wins on validation F1 is therefore worse on this sentence, and the F1 scores (0.894 against 0.901 on validation) show none of it.
- **Impact:** a customer who says they still have their card is handled as a lost-card case.
- **Why accuracy missed it:** 666 of the 3,079 test sentences (22 %) contain a word such as `not`, `no` or `n't`. In the examples we read, the negation is part of the complaint (`my card has not arrived yet`, `I still don't have my card`) and never turns the meaning around. A model can score well by treating `not` as a hint for the same topic, so the test set rewards exactly the habit that causes this bug. We read a handful of sentences, not all 666.
- **Next step (not done here):** add negated sentences with the right labels to the training data, or route sentences with a negation word to a human or to `unknown`.

#### Bug 2: one typo can change the answer

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "how do I chagne my pin"}'`
- **Expected:** `change_pin`, or `unknown`.
- **Actual:** `{"intent":"get_physical_card","confidence":0.81,...}`. The correctly spelled sentence gives `change_pin` at 0.96.
- **How common:** one swapped or missing letter changed the answer in 29 of 44 cases on v2 (66 %, and 59 % on v1). In 25 of the 29 the model fell below 0.6 and the API answered `unknown`. That is annoying but safe. In the other 4 (9 %) the answer was a different intent with high confidence: `how do I chagne my pin` gives `get_physical_card` (0.81), `why was my payment declned` gives `reverted_card_payment` (0.87), and `how do I get a virutal card` gives `order_physical_card` (0.75).
- **Impact:** typing mistakes are normal in a chat box. They often make the service say `unknown`, and sometimes they send the customer to the wrong topic.
- **Why accuracy missed it:** Banking77 sentences are mostly well written. The cause is probably that a misspelled word is cut into word pieces that the model never saw in training. We did not check this.
- **Next step (not done here):** add typo noise to the training data, or run a spell checker before the model.

#### Bug 3: two requests in one message, one is lost

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "I lost my card and also want to change my pin"}'`
- **Expected:** at least a sign that the message has two parts, or `unknown`.
- **Actual:** `{"intent":"change_pin","confidence":0.95,...}`. The urgent part (the lost card) is dropped, and the confidence is high.
- **Impact:** the answer looks certain, but it covers only half of the message.
- **Limit of this finding:** this was found by hand. It has no automated test, because a model with one label per sentence has no single right answer here. It is a design limit (one intent per message), and it is listed so that nobody is surprised by it.

#### Bug 4: the 0.6 bar works, but with very little room

- **Where it shows:** the off-topic sentence `what time is it in Tokyo` gets `card_delivery_estimate` with confidence **0.596** on v2. That is 0.004 under the bar. All twelve off-topic sentences are rejected, but one is almost accepted. The same bar also rejects good answers: 6 of the 30 own paraphrases fail on v2. All 6 have confidence below 0.6, so the client receives `unknown` and never a wrong intent. Two of the six had the right label with 0.47 and 0.48 (`how long does a transfer take`, `I tried to add money to my account but it did not work`).
- **Impact:** after any retraining, one off-topic sentence could slip over 0.6 without any other sign. The softmax confidence is also not calibrated, so 0.6 is a rule of thumb and not a probability.
- **Why accuracy missed it:** accuracy only looks at sentences the model should know. It has nothing to say about inputs it should reject.
- **Next step (not done here):** keep the off-topic list, which is now in `tests/behavioral_cases.py`, and re-run the behavioral tests after each retraining. A calibration step would be a better long-term fix.

**What to take from this:** the test split is made of clean, single-request sentences. A score on it measures how well the model does on that kind of input. It cannot measure what happens when a customer makes a typo, negates a sentence, asks two things, or writes about something else. The behavioral tests keep those cases in the repository, so a future model can be compared on them and not only on accuracy.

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
