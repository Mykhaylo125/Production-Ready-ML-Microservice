# Production-Ready ML Microservice

A small NLP model taken from raw data to a tested, containerized REST service. It classifies customer messages into one of 77 banking intents (Banking77).

Pipeline: **ETL** -> **SQLite** (SQLAlchemy + Alembic) -> **fine-tuning** tracked in **MLflow** -> **FastAPI** serving, run with **Docker Compose**. Python 3.14, managed with uv.

Contents: [Quick start](#quick-start) | [Architecture](#architecture) | [Stage runbook](#stage-runbook) | [API reference](#api-reference) | [Known limitations](#known-limitations) | [Development](#development) | [Detailed docs](#detailed-documentation)

## Quick start

You need Docker (Compose v2). One command goes from raw data to a running API:

```bash
git clone <repo-url> && cd Production-Ready-ML-Microservice
SERVING__MODEL_VERSION=1 docker compose --profile full up -d --build --wait
```

Compose builds the four images, loads the data (ETL), fine-tunes a model (MLflow tracks it), and starts the API after training has finished. Then check it:

```bash
curl -s localhost:8000/ready          # {"status":"ready","model_version":"1"}
curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' \
     -d '{"text": "my card has not arrived yet"}'
# {"intent":"unknown","confidence":0.018,"model_version":"1","request_id":"..."}
```

The `unknown` is expected for the default run: see "The default model is nearly untrained" below.

Open <http://localhost:8000/docs> for the API docs and <http://localhost:5000> for the MLflow UI. Stop everything with `docker compose --profile '*' down` (add `-v` to also delete the data).

**Read this before you start:**

- **Model version.** A fresh Compose run exports model version `1`, but `configs/default.yaml` pins `"2"` (the champion of the recorded experiments). That is why the command sets `SERVING__MODEL_VERSION=1`. Without it the API stops at startup and names the missing version.
- **The default model is nearly untrained.** Docker on macOS cannot use the Apple GPU, so the container trains on CPU with 1000 rows per split and 2 epochs, which is about 13 examples per intent. In a check run the best validation macro-F1 was 0.14 (the recorded model: 0.90) and every test sentence got `unknown` at about 0.02 confidence (chance is 1/77, about 0.013). The default run proves that the pipeline works, not that the model is good. For a model that answers properly, train on all rows: `TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4 SERVING__MODEL_VERSION=1 docker compose --profile full up -d --build --wait` (about 35 minutes for the four experiments).
- **First run is slow.** It builds four images (PyTorch is large) and downloads about 260 MB (dataset and base model, cached in the `hf-cache` volume).
- **Port 8000 must be free.** If a serve-only API is still running from `docker compose up -d api`, the full run fails with "port is already allocated". Stop it first with `docker compose --profile '*' down`.
- **Serving without training:** `docker compose up -d api` needs the `model-store` and `app-data` volumes to be filled already (see [Workflows](docs/containerization.md#workflows)).

Native development (no Docker for the app):

```bash
uv sync --locked                    # creates .venv from uv.lock
cp .env.example .env                # local settings; never committed
uv run pytest                       # unit tests, about 20 seconds, no model needed
```

## Architecture

```text
 Hugging Face Hub                                   +------------------+
 PolyAI/banking77 --> [ etl ] --writes--> SQLite -->| [ train ]        |<--> [ mlflow ]
                      batch    (app-data  samples   | fine-tune +      |     tracking server
                                volume)             | promote          |     UI :5000
                                   ^                +--------+---------+
                                   |                         | exports model + manifest.json
                      predictions  |                         v
                      written by   |                  model-store volume
                                   |                         |  (read-only)
                              +----+-------------------------v--+
                              | [ api ]  FastAPI :8000          |
                              | /api/v1/predict  /health /ready |
                              +---------------------------------+
```

| Component | Image | Kind | Does | Exits / stays up |
|---|---|---|---|---|
| `etl` | `docker/Dockerfile.etl` | batch job | applies migrations, downloads and cleans the data, loads it into SQLite under a version hash | exits 0 |
| `mlflow` | `docker/Dockerfile.mlflow` | service | tracking server and model registry, UI on `:5000` | stays up |
| `train` | `docker/Dockerfile.train` | batch job | runs the experiments, registers and exports the best model | exits 0 |
| `api` / `api-full` | `docker/Dockerfile.serve` | service | loads one pinned exported model, answers on `:8000` | stays up |

Volumes: `app-data` (SQLite file), `model-store` (exported models), `mlflow-data` (MLflow database and artifacts), `hf-cache` (downloads). All are named volumes and survive `docker compose down`.

Who touches the database: ETL writes `dataset_versions`, `intents` and `samples`. The API writes `predictions`. Training only reads.

How the model reaches serving: `promote` exports the registered model to `model-store`; the API mounts that volume read-only and never talks to MLflow. Training and serving are independent.

Project layout:

```text
src/ml_service/      application code (src layout)
  config.py          typed settings        db/     ORM models, sessions, queries
  etl/               extract, transform, load, versioning
  train/             data, model, trainer, MLflow tracking, promote
  api/               FastAPI app, routes, probes, middleware, schemas, errors, classifier
configs/             YAML runtime configuration (default + dev/prod overrides)
migrations/          Alembic migrations: the only place the schema is defined
docker/              Dockerfile.mlflow, .etl, .train, .serve
docs/                detail pages: one per topic (config, data layer, ETL, fine-tuning, serving, ...)
docker-compose.yaml  orchestration (profiles full / pipeline / serve)
tests/               unit/ (api, etl, train, core, infra), behavioral/, helpers/, conftest.py
.env.example         documented environment variables (the real .env is never committed)
pyproject.toml, uv.lock   project metadata, dependency groups, tool settings, pinned versions
```

## Stage runbook

Each stage has a clear input and output, so you can run it alone when its input exists. Native commands use `uv run`; the Compose column needs no uv.

| Stage | Compose | Native | Input -> output | Check |
|---|---|---|---|---|
| MLflow | `docker compose up -d mlflow` | same | -> tracking server, UI `:5000` | `curl localhost:5000/health` |
| Migrate | (part of `etl`) | `uv run alembic upgrade head` | -> empty schema | `uv run alembic check` |
| ETL | `docker compose run --rm etl` | `uv run python -m ml_service.etl` | Hub dataset -> rows in SQLite + version hash | exit code 0, log line with the hash |
| Fine-tune + promote | `docker compose run --rm train` | `uv run python -m ml_service.train all` | SQLite rows -> runs in MLflow, `models/<name>/<version>/` | MLflow UI, `manifest.json` |
| Serve | `docker compose up -d api` | `uv run python -m ml_service.api` | exported model -> HTTP API | `curl localhost:8000/ready` |
| Full run | `SERVING__MODEL_VERSION=1 docker compose --profile full up -d --build --wait` | | raw data -> running API | `curl` a prediction |
| Tests | | `uv run pytest` / `uv run pytest -m behavioral` | | see [Testing](#testing) |
| Validate Compose | `docker compose --profile '*' config -q` | | | silent = valid |
| Stop | `docker compose --profile '*' down` | | | |

Exit code 0 means success for ETL and training; a failure is logged with its traceback and exits 1. `train run --experiment NAME` runs one experiment, `train promote` only selects and exports.

## API reference

Base URL `http://localhost:8000`. Interactive docs at `/docs`. Every response carries an `X-Request-ID` header.

The example outputs below come from the recorded model (version 2). A model from the default Compose run is nearly untrained and answers `unknown` (see [Quick start](#quick-start)).

**Predict a message**

```bash
curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' \
     -d '{"text": "my card has not arrived yet"}'
```

```json
{"intent":"card_arrival","confidence":0.9001840353012085,"model_version":"2","request_id":"d55006301b4d47479a5ffa2ade0f2d3f"}
```

`intent` is one of the 77 labels, or `unknown` when the top confidence is below 0.6 (see [Unknown intents](docs/serving.md#unknown-intents)):

```bash
curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "what time is it in Tokyo"}'
# {"intent":"unknown","confidence":0.5962467193603516,"model_version":"2","request_id":"..."}
```

Send your own request id to trace a request in the logs (1-64 characters of `A-Za-z0-9._-`; anything else is replaced):

```bash
curl -si localhost:8000/api/v1/predict -H 'content-type: application/json' -H 'X-Request-ID: demo-123' \
     -d '{"text": "how do I change my pin"}' | grep -i x-request-id
# x-request-id: demo-123
```

**Which model is loaded** (proves the fine-tuned weights are served, not the base model):

```bash
curl -s localhost:8000/api/v1/model
```

```json
{"registered_model":"banking-intent-classifier","version":"2","run_id":"418c316e6c064df69ded467d99012449","run_name":"full_ft_weighted_ce","data_version":"7cc353ac19501704c4c8d119661205c629d5ba96b9b77a4dce346ffa6232a98f","base_model":"distilbert/distilbert-base-uncased","base_model_revision":"12040accade4e8a0f71eabdb258fecc2e7e948be","val_macro_f1":0.9006932578035364,"test_metrics":{"accuracy":0.9149074374797012,"macro_f1":0.9150246242495371},"num_intents":77,"device":"cpu"}
```

**Probes** (outside `/api/v1`):

```bash
curl -s localhost:8000/health   # {"status":"ok"}                          process is alive
curl -s localhost:8000/ready    # {"status":"ready","model_version":"2"}   model loaded, not shutting down (503 otherwise)
```

**Errors** always have one shape: `{"error": {"code", "message", "request_id", "details"}}`.

```bash
curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"txt": "hi"}'
# 422 {"error":{"code":"validation_error","message":"The request is not valid","request_id":"...","details":[{"field":"body.text","message":"Field required"}]}}

curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d "{\"text\": \"$(python3 -c 'print("a"*1203)')\"}"
# 413 {"error":{"code":"input_too_long","message":"Request rejected: the text has 1203 characters, which exceeds the configured input limit of 1000","request_id":"...","details":null}}
```

| Status | `code` | When |
|---|---|---|
| 422 | `validation_error` | body is not valid (`details` lists the fields) |
| 413 | `input_too_long` | text longer than `serving.max_text_chars` (1000) |
| 413 | `request_too_large` | `Content-Length` above `api.max_body_bytes` (16384), refused before the body is read |
| 404 / 405 | `not_found` / `method_not_allowed` | unknown route or method |
| 500 | `inference_failed` / `internal_error` | the model raised / anything unexpected (details only in the logs) |
| 503 | `service_overloaded` | `serving.max_pending_requests` (32) reached |
| 503 | `model_unavailable` | request arrived while the service is not running |
| 504 | `inference_timeout` | no answer within `api.request_timeout_seconds` (5 s) |

## Known limitations

- **Closed set.** The model has 77 intents and no "other" class. Off-topic text still gets an intent; only the 0.6 confidence bar turns it into `unknown`. The softmax confidence is not calibrated, so 0.6 is a rule of thumb. One off-topic sentence scores 0.596 ([bug 4](docs/bug-report.md#bug-4-the-06-bar-works-but-with-very-little-room)).
- **Negation is ignored.** "I did not lose my card" is answered `lost_or_stolen_card` ([bug 1](docs/bug-report.md#bug-1-negation-is-ignored)).
- **Typos change answers.** One wrong letter changed the answer in 66 % of the test cases, mostly to `unknown`, sometimes to a wrong intent ([bug 2](docs/bug-report.md#bug-2-one-typo-can-change-the-answer)).
- **One intent per message.** A message with two requests gets one label and no warning ([bug 3](docs/bug-report.md#bug-3-two-requests-in-one-message-one-is-lost)).
- **Model quality is not the goal.** Every recorded run was still improving at epoch 4 and used one seed, so differences below about one point are noise.
- **Model passes are serialized.** HTTP handling is async and concurrent, but the forward passes share one worker thread and run one at a time. Throughput is bounded by single-pass latency (about 8 ms on the Apple GPU). To scale out, run more API replicas, which then need a different database for `predictions`. A prediction that timed out still finishes in the background; the pending cap bounds how many can pile up.
- **SQLite has one writer at a time.** Fine for this load; a second API replica writing predictions would need another database.
- **Containers run on CPU.** Docker on macOS has no MPS access, so training in Compose is slow. The default small sample gives a nearly untrained model (see Quick start); a useful one needs all rows (about 35 minutes).
- **Stored text.** Predictions keep the first 200 characters of the input (`serving.stored_text_max_chars`; 0 stores none). User text is never logged.
- **No authentication or rate limiting.** Put a gateway in front of it. A chunked upload without `Content-Length` skips the body-size check (the text limit still applies after parsing), so the gateway should cap request size too.

## Development

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/); it installs Python 3.14 if needed.

```bash
uv sync --locked                  # runtime + dev + train + mlflow groups; fails if uv.lock is stale
uv run pre-commit install         # enable the git hook (once per clone)
uv run ruff check                 # lint (--fix applies safe fixes)
uv run ruff format --check        # formatting check (without --check it rewrites files)
uv run pyright                    # static typing, "standard" mode
uv run pytest                     # unit tests
uv run pytest -m behavioral       # model behavior tests (need models/, see Testing)
uv run pre-commit run --all-files # every hook on the whole repo
```

The pre-commit hooks run gitleaks, ruff check, ruff format and pyright. The ruff and pyright hooks go through `uv run --locked`, so they use the versions in `uv.lock`. If a hook rewrites a file, the commit fails: review the change, `git add` it and commit again. Do not use `--no-verify`.

Add dependencies per stage with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling); this updates `pyproject.toml` and `uv.lock` together. Dependency groups: `serve` (FastAPI, torch), `train` (torch, mlflow-skinny), `mlflow` (server), `dev` (tools). Each Docker image installs only its own group.


## Configuration

`ml_service.config.get_settings()` loads all settings once (typed, validated, fails fast). Non-secret settings are YAML: `configs/default.yaml` plus a `dev.yaml` or `prod.yaml` override, chosen with `APP_ENV=dev|prod`. Secrets go only in `.env` (never committed; `.env.example` documents it). Precedence: environment variables > `.env` > YAML. Override any value with a double-underscore path, e.g. `API__PORT=9000`. Details: [docs/configuration.md](docs/configuration.md).

## Data layer

SQLite through SQLAlchemy 2.0. The schema exists only as Alembic migrations (`uv run alembic upgrade head`). In Compose the file lives in the `app-data` named volume (not a bind mount: WAL needs shared memory that host mounts do not provide reliably).

| Table | Written by | Purpose |
|---|---|---|
| `dataset_versions` | ETL | one row per cleaned dataset: `version_hash` (SHA-256), source revision, `row_count`, `created_at`, `loaded_at` (the newest is the current version) |
| `intents` | ETL | the 77 labels; `id` is the dataset's label id |
| `samples` | ETL | cleaned examples: `dataset_version_id`, `text`, `intent_id`, `split` (`train`/`val`/`test`) |
| `predictions` | API | one row per served prediction: `request_id`, truncated `input_text`, `intent_id` (NULL for `unknown`), `confidence`, `model_version`, `created_at` |

```text
dataset_versions 1 --- * samples * --- 1 intents 1 --- * predictions
```

Pragmas, migration safety, timestamps and concurrency rules: [docs/data-layer.md](docs/data-layer.md).

## ETL

A standalone, idempotent batch job: it downloads `PolyAI/banking77` (pinned commit SHA), cleans it, splits off validation and loads it into SQLite under a deterministic **SHA-256 data version**. Running it twice changes nothing except `loaded_at`. It logs rows in, out and dropped per step, the class imbalance and the timing. The transform steps, hashing format and idempotency rules: [docs/etl.md](docs/etl.md).

## Fine-tuning and results

`distilbert/distilbert-base-uncased` (pinned revision) is fine-tuned for 77-way intent classification on the rows ETL loaded (read from SQLite, never from a raw file). **Why full fine-tuning:** the machine has an Apple GPU (MPS) and the model has only 67 M parameters, so no parameter-efficient method is needed; partial and head-only training run as experiments. MLflow is the system of record: every run logs its parameters, metrics, artifacts and the data version hash. Method, logged fields and registry rules: [docs/fine-tuning.md](docs/fine-tuning.md).

### Results: experiment comparison

Run in Docker on CPU through Compose (`TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4`): all rows of data version `7cc353ac1950` (7993 train, 1999 val), seed 42, batch size 32, 4 epochs. All runs are in the MLflow experiment `ml-service`.

| Run | Trainable parameters | LR | Val macro-F1 per epoch (1-4) | Best val macro-F1 | Val accuracy | Train time (CPU) |
|---|---|---|---|---|---|---|
| `head_only` | 0.65 M | 1e-3 | 0.272, 0.501, 0.596, 0.624 | 0.624 | 0.646 | 268 s |
| `partial_ft` | 14.8 M | 5e-5 | 0.571, 0.772, 0.842, 0.853 | 0.853 | 0.867 | 407 s |
| `full_ft` | 67.0 M | 5e-5 | 0.713, 0.854, 0.886, 0.894 | 0.894 | 0.900 | 679 s |
| `full_ft_weighted_ce` | 67.0 M | 5e-5 | 0.730, 0.857, 0.889, 0.901 | **0.901** | 0.904 | 714 s |

**What changed and why.** Between the first three runs, only the amount of DistilBERT that may learn changed (with the learning rate that suits it). `head_only` is the baseline: the pretrained encoder is frozen, so this tests whether its features already separate 77 banking intents. They do not (0.62 macro-F1). Unfreezing the last two blocks (`partial_ft`) adds 14 M trainable parameters and gains 23 points, because the top blocks can re-purpose general language features for fine distinctions such as `card_arrival` against `card_delivery_estimate`. Training everything (`full_ft`) gains 4 more points for 1.7x the training time, so most of the benefit comes from adapting the upper layers. `full_ft` won on validation macro-F1. Two cautions: the head-only learning rate is 20x higher than the others (a confound), and every run was still improving at epoch 4, so the numbers are under-trained, not converged. With one seed, gaps below about one point are noise; the gaps here are much larger.

**Axis 2: class imbalance.** `full_ft_weighted_ce` repeats `full_ft` with one change: inverse-frequency class weights in the loss. The train split has a max/min class ratio of 5.3, so rare intents count little in the plain loss, and macro-F1 is the metric that shows it. Validation macro-F1 went from 0.894 to 0.901 and accuracy from 0.900 to 0.904, for 5 % more training time. This is a small effect from one seed: weighting probably does not hurt and may help slightly. Weighted sampling and downsampling were not run.

**Selected model.** `promote` picked the highest validation macro-F1, `full_ft_weighted_ce`, and registered it as `banking-intent-classifier` **version 2** (alias `champion`). Its one test evaluation: **macro-F1 0.915, accuracy 0.915**. Version 1 is the earlier `full_ft` selection (test macro-F1 0.912) and stays in the registry; only the alias moved. The test split is balanced (39-40 rows per class) while validation inherits the training imbalance, which is why test macro-F1 is higher and validation is the noisier of the two.


### Model loading and proof of fine-tuned weights

`promote` exports the registered version to `models/<registered_model>/<version>/` (Hugging Face files plus `manifest.json` with the run id, data version, base model revision and metrics). The API loads exactly that directory, named by `serving.model_version` in the config, and never contacts MLflow. **The API serves the fine-tuned weights, not the base model:** startup refuses to run unless the manifest has the pinned version and the model head has exactly the manifest's 77 intents (the pretrained checkpoint has no such head), and `GET /api/v1/model` returns the lineage ([example](#api-reference)).

## Model serving

FastAPI under `/api/v1`, started with `python -m ml_service.api`.

- **Non-blocking inference:** one dedicated worker thread runs the model, so the event loop keeps serving other requests. Requests wait for it up to `serving.max_pending_requests` (32; more get 503). Each prediction has a 5 s timeout (504). Alternatives considered and the known limit are in [docs/serving.md](docs/serving.md#concurrency-and-timeouts).
- **Stable errors:** one body shape for every failure, domain exceptions with handlers, a catch-all that logs the traceback ([error table](#api-reference)).
- **Unknown intents:** below a top confidence of 0.6 the answer is `unknown`. The threshold was picked from validation data ([table](docs/serving.md#unknown-intents)).
- **Graceful shutdown:** `/ready` flips to 503, the service drains for 2 s, then uvicorn waits up to 10 s for in-flight requests. Compose `stop_grace_period` is 15 s.
- **Stored predictions** keep only the first 200 characters of the input ([privacy](docs/serving.md#stored-predictions-and-privacy)).

## Logging, health checks and security

- **JSON logs** (`logging.format: json` in prod) through Python's `logging`, with a `request_id` on every record of a request. The request id is also returned in the `X-Request-ID` header and stored with the prediction.
- **User text is never logged.** A test checks every log record at DEBUG.
- **`/health`** (alive) and **`/ready`** (model loaded, not shutting down) reflect real state.
- **Input limits** are enforced before inference: 1000 characters of text (413 `input_too_long`) and 16 KB request body (413 `request_too_large`).
- **Secrets:** Gitleaks runs as a pre-commit hook; the full history scan (2026-12-07, 76 commits, all branches) found nothing. Scan command, record and hook check: [docs/observability.md](docs/observability.md#logging-health-checks-and-input-limits).

## Containerization

Four images (see [Architecture](#architecture)), each a multi-stage uv build with a non-root user and the dependency layer before the code. Compose profiles pick the workflow: `full`, `pipeline` or `serve` (commands in the [runbook](#stage-runbook)).

```text
etl    --(service_completed_successfully)--> train --(service_completed_successfully)--> api-full
mlflow --(service_healthy)-----------------> train
```

- A batch job is waited for until it **exits 0**; a long-running service is waited for until it is **healthy** (which needs a `healthcheck` on the awaited service).
- There are two API services sharing one definition: `api-full` waits for `train`, `api` (serve-only) waits for nothing. One service cannot be both, and `required: false` would let the API start after a failed training run.
- Validate the file with `docker compose --profile '*' config -q` (silent when valid).
- All ordering rules were proven by breaking them on purpose (ETL fails, MLflow starts late, training fails, model missing) and by a full run from empty volumes. Commands and results: [docs/containerization.md](docs/containerization.md#ordering-proofs).

## Testing

```bash
uv run pytest                  # more than 240 unit tests, about 20 seconds, no model weights
uv run pytest -m behavioral    # CheckList tests on the real model (need models/)
```

Unit tests mock the model and cover the API, ETL, database, configuration, logging, training and the container files. The behavioral tests ([docs/testing.md](docs/testing.md)) follow CheckList with all three types (MFT, INV, DIR) over eight capabilities: vocabulary, filler words, punctuation, typos (two tests), negation, named entities and out-of-domain input. Two tests are strict `xfail`s that document known weaknesses.

### Bug report: what accuracy hid

The served model scores **91.5 % accuracy and 0.915 macro-F1** on the Banking77 test split. That says nothing about these four problems, which the behavioral tests found (full report with steps and numbers: [docs/bug-report.md](docs/bug-report.md)):

| Bug | Example | Result on v2 | Why accuracy missed it |
|---|---|---|---|
| [Negation is ignored](docs/bug-report.md#bug-1-negation-is-ignored) | `I did not lose my card` | `lost_or_stolen_card` (0.71); all 8 negated test sentences keep their intent | the test set uses `not` as part of the complaint, never to reverse the meaning |
| [One typo changes the answer](docs/bug-report.md#bug-2-one-typo-can-change-the-answer) | `how do I chagne my pin` | `get_physical_card` (0.81); 66 % of typo cases change, 9 % to a wrong intent | test sentences are well written |
| [Two requests, one is lost](docs/bug-report.md#bug-3-two-requests-in-one-message-one-is-lost) | `I lost my card and also want to change my pin` | `change_pin` (0.95), the lost card is dropped | one label per message by design |
| [The 0.6 bar has little room](docs/bug-report.md#bug-4-the-06-bar-works-but-with-very-little-room) | `what time is it in Tokyo` | `unknown` at 0.596, 0.004 under the bar | accuracy never sees inputs the model should reject |

## Detailed documentation

| Page | Content |
|---|---|
| [docs/configuration.md](docs/configuration.md) | profiles, precedence, path rules, failure behavior |
| [docs/data-layer.md](docs/data-layer.md) | tables, migrations, timestamps, pragmas, concurrency, persistence |
| [docs/etl.md](docs/etl.md) | extract, transform order, dataset version hash, idempotency, logging |
| [docs/fine-tuning.md](docs/fine-tuning.md) | training method, experiments, what MLflow records, registry rules, model export |
| [docs/serving.md](docs/serving.md) | served model, concurrency choice, errors, unknown threshold, shutdown |
| [docs/observability.md](docs/observability.md) | log format, request ids, probes, input limits, secret scanning |
| [docs/containerization.md](docs/containerization.md) | images, workflows, ordering rules, the ordering proofs, image checks |
| [docs/testing.md](docs/testing.md) | unit test coverage, behavioral test table and budgets |
| [docs/bug-report.md](docs/bug-report.md) | the four findings in full |

## Data attribution

The training data is **Banking77** by PolyAI, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

- Source: <https://huggingface.co/datasets/PolyAI/banking77>, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (pinned in `configs/default.yaml`).
- Changes made by this project (ETL): text repaired and lowercased, label names normalized, empty rows, duplicates and conflicting labels removed, train rows that overlap the test split removed, a validation split created from train.
- The raw data is not committed; the ETL downloads it at run time. The cleaned rows live in the local SQLite database. If you share that database (for example in an image or volume) or model weights fine-tuned on it, keep this attribution with it. The project's own code is MIT-licensed; the data keeps its own licence.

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
