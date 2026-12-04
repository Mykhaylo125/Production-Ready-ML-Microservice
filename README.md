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
  train/          fine-tuning: data, model, trainer, MLflow tracking, promote
  api/            FastAPI service: app factory, routes, schemas, errors, classifier, inference runner
configs/          YAML runtime configuration (default + per-profile overrides)
migrations/       Alembic migrations: the only place the database schema is defined
alembic.ini       Alembic settings (the database URL comes from the app config, not from here)
tests/            test suite
.pre-commit-config.yaml  commit-time checks (ruff, pyright)
.github/pull_request_template.md  PR description structure
Dockerfile.mlflow / .train / .api, compose.yaml   MLflow tracking server, the training job, the API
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
docker compose config -q            # validate the Compose file
docker compose up -d mlflow         # tracking server (healthcheck on /health)
docker compose run --rm train       # ETL (must exit 0) -> MLflow healthy -> train + promote
TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4 docker compose run --rm train   # all rows, 4 epochs
```

`train` depends on `etl` (`service_completed_successfully`) and on `mlflow` (`service_healthy`), so `docker compose run --rm train` starts whatever is missing, in order. The `etl` service applies the migrations and loads the data into the `app-data` volume (idempotent, so re-running it is a no-op); `train` reads that volume and writes the export to `model-store`. The `api` service is described under [Model serving](#model-serving); Compose profiles and the proofs that the ordering holds come with the containerization stage.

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
| 422 | `invalid_input` | text longer than `serving.max_text_chars` |
| 404 / 405 | `not_found` / `method_not_allowed` | unknown route or method |
| 500 | `inference_failed` | the model raised on this input |
| 500 | `internal_error` | anything unexpected; details are logged, never returned |
| 503 | `service_overloaded` | pending cap reached |
| 503 | `model_unavailable` | request arrived while the service is not running |
| 504 | `inference_timeout` | no answer within `api.request_timeout_seconds` |

Domain errors are `ApiError` subclasses (`errors.py`); handlers translate them. The one catch-all handler is an app-boundary safety net that logs the traceback and returns a generic 500. Each response carries an `X-Request-ID` header: the client's own id if it is a short `[A-Za-z0-9._-]` string, otherwise a generated one. The same id is stored with the prediction. Expected conditions (bad input, overload, timeout) are logged as warnings; a 500 is logged as an error with its traceback, including the chained cause behind the generic client message.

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

### Stored predictions and privacy

Each served prediction is stored (request id, intent, confidence, model version, time). Raw user text can be sensitive, so only the first `serving.stored_text_max_chars` (200) characters are kept; set it to 0 to store none.

### Lifespan and graceful shutdown

Startup and cleanup live in FastAPI's lifespan. On start it opens the database, loads and warms up the model and checks that both agree; any failure aborts startup with a message (and releases what was already opened). On SIGTERM uvicorn stops accepting connections and waits up to `api.shutdown_timeout_seconds` (10 s, the same setting as `--timeout-graceful-shutdown`) for in-flight requests, which is far more than the few milliseconds a prediction takes; then the lifespan stops the inference worker, disposes the database engine and releases the model (and the GPU cache). In Compose `stop_grace_period` is 15 s, deliberately longer than the 10 s, otherwise Docker would SIGKILL the process while it drains.

### Docker

`Dockerfile.api` is a multi-stage uv build (only the `serve` dependency group: no MLflow) with CPU-only PyTorch and a non-root user (uid 10001, like the ETL and train images, so it can write to the shared `app-data` volume).

```bash
docker compose run --rm train                    # produce an exported model (see Fine-tuning)
SERVING__MODEL_VERSION=1 docker compose up api   # etl must finish first; then http://localhost:8000/docs
```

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
