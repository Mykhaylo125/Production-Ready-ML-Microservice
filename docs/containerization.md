# Containerization

> Detail page of the [project README](../README.md).

One image per concern, because each has its own dependencies and lifecycle (table in [Architecture](../README.md#architecture)). Every Dockerfile in `docker/` is a multi-stage uv build: a builder stage installs the locked dependencies, and the slim `python:3.14-slim` runtime stage only gets the finished virtualenv. Every image runs as a non-root user (uid 10001, the same in all of them so they can share volumes) and copies `pyproject.toml` and `uv.lock` and installs dependencies *before* copying `src/`, so a code change does not reinstall them. The build context is the repo root (`docker-compose.yaml` sets `context: .` and `dockerfile: docker/Dockerfile.<name>`), and the root `.dockerignore` keeps `.git`, `.env`, `tests/`, local data and models out of it.

- The `train` and `api` images use CPU-only PyTorch (a `[tool.uv.sources]` rule applies on Linux only; macOS resolves from PyPI). The default Linux wheel bundles gigabytes of CUDA libraries that a container without a GPU cannot use.
- MLflow is built from `python:3.14-slim` with the locked `mlflow` group instead of the official image, so it is installed the same way, from the same lockfile, as everything else.
- Measured on a 15-CPU Docker VM: full fine-tuning about 42 training samples/s (head-only about 78), roughly 3 minutes per epoch on the full train split.

## Workflows

Compose profiles (unrelated to `APP_ENV`) choose which services take part: `full` = `mlflow`, `etl`, `train`, `api-full` (raw data to a running API); `pipeline` = `mlflow`, `etl`, `train` (produces a model); `serve` = `api` (uses an existing model).

```bash
# 1. Full run, raw data -> running API (first run on empty volumes)
SERVING__MODEL_VERSION=1 docker compose --profile full up -d --build --wait

# 2. Retraining only: etl (exit 0) + mlflow (healthy) come up first, then train; no API
docker compose run --rm train
TRAIN_MAX_SAMPLES= TRAIN_EPOCHS=4 docker compose run --rm train   # all rows, 4 epochs

# 3. Serving only, from an existing model: never starts etl, train or mlflow
docker compose up -d api

# Stop everything (a service behind a profile is only stopped when the profile is selected)
docker compose --profile '*' down
```

Commands 2 and 3 need no `--profile`: naming a service on the command line activates its profiles and starts its dependencies (proof 5). Only a bare `docker compose up` needs profiles, because nothing is selected without them.

Validate the file before use: `docker compose --profile '*' config -q` (silent when valid). Without the profile flag, `docker compose config -q` renders an empty project, because every service sits behind a profile.

**Serving-only prerequisites.** Serving does not rerun ETL or training, so `model-store` must already hold the pinned version and `app-data` must hold the migrated database (the API compares its `intents` table with the model manifest). Both survive `docker compose down`; `down -v` deletes them. A wrong or missing version makes the API exit at startup with a message naming it, instead of serving another model.

## Ordering

```text
etl    --(service_completed_successfully)--> train --(service_completed_successfully)--> api-full
mlflow --(service_healthy)-----------------> train
```

- A batch job is waited for with `service_completed_successfully` (it must *exit 0*). A long-running service is waited for with `service_healthy`, which works only because `mlflow` defines a `healthcheck` (the waited-on service needs the extra configuration, not the waiting one).
- **Two API services, one definition.** "Serving waits for training" must hold in the full run, but serving alone must not wait for or start anything, and one service cannot be both. Compose starts the dependencies of any service you target, even from an inactive profile, so a hard `depends_on: train` on a shared `api` would make `docker compose up api` rerun ETL and training. `required: false` does not help either: a *failed* optional dependency is tolerated, so the API started after a failed training run (proof 3a). The shared settings therefore live once in an `x-api` block: `api` (profile `serve`) adds nothing, `api-full` (profile `full`) adds the hard dependency on `train`.

## Ordering proofs

Each rule was broken on purpose and the result observed (2026-12-07, Docker Compose 5.8). Everything ran in a throwaway project (`-p ml-service-proof`, own containers and volumes) with a small override piped to `-f -`, so no file changes. `ports: !reset []` lets it run next to a live stack. Remove it with `docker compose -p ml-service-proof down -v`.

**1. ETL fails, so training never starts.** A dataset revision that does not exist makes `etl` exit 1:

```bash
cat <<'EOF' | docker compose -p ml-service-proof -f docker-compose.yaml -f - --profile pipeline up train; echo "up exit code: $?"
services:
  mlflow: {ports: !reset []}
  etl:
    environment: {ETL__DATASET_REVISION: "0000000000000000000000000000000000000000"}
EOF
```

Result: `etl` `Exited (1)`; `up` exit code 1 (`service "etl" didn't complete successfully: exit 1`); `train` stayed `Created` (never started, empty log). MLflow had started in parallel; Compose stops waiting as soon as one dependency can never be met.

**2. Training waits until MLflow is healthy, not just started.** MLflow is delayed by 30 s. An overridden `entrypoint` also clears the image's `CMD`, so the command is repeated:

```bash
cat <<'EOF' | TRAIN_MAX_SAMPLES=256 TRAIN_EPOCHS=1 docker compose -p ml-service-proof -f docker-compose.yaml -f - --profile pipeline up train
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

```text
13:10:34.660  mlflow  start
13:10:34.707  etl     start
13:10:36.302  etl     die exit=0
13:11:10.457  mlflow  health_status: healthy      # 36 s after start
13:11:10.795  train   start                       # 0.34 s after healthy
13:12:15.410  train   die exit=0
```

ETL was done after 2 s, yet `train` started only when MLflow was healthy. The run then trained and exported version 1 for real (256 rows, 1 epoch).

**3a. Full run: serving never starts after failed training.** `train` is replaced by a command that fails after 20 s:

```bash
OVR='services:
  mlflow: {ports: !reset []}
  api-full: {ports: !reset []}
  train:
    command: ["sh", "-c", "echo simulated training failure; sleep 20; exit 1"]'
docker compose -p ml-service-proof -f docker-compose.yaml -f - --profile full up -d api-full <<<"$OVR"
```

Result: `train` `Exited (1)`; `up` exit code 1 (`api-full not started: condition "service_completed_successfully" of service "train" not met`); `api-full` stayed `Created` while `train` ran and after it failed.

*Finding.* The first design gave one `api` service `depends_on: train` with `required: false`. This proof showed Compose logging `Skipped: optional dependency "train" didn't complete successfully: exit 1` and starting the API anyway. It stopped only because the pinned version happened to be missing; with the right version present it would have served a stale model after a failed retraining. Hence the two services.

**3b. Full run, success.** Same override with `train` replaced by `sleep 15; echo train finished`, and `SERVING__MODEL_VERSION=1`:

```bash
SERVING__MODEL_VERSION=1 docker compose -p ml-service-proof -f docker-compose.yaml -f - --profile full up -d --wait api-full <<<"$OVR"
```

Result: `up` exit code 0; event order `mlflow healthy` -> `train start` -> `train die exit=0` -> `api-full start` (0.5 s later) -> `api-full Healthy`.

**4a. Serving alone, model missing.** The proof volume holds only version 1; the default pin is `"2"`:

```bash
docker compose -p ml-service-proof down      # volumes are kept
docker compose -p ml-service-proof -f docker-compose.yaml -f - --profile serve up -d --wait api <<<'services: {api: {ports: !reset []}}'
```

Result: `up` exit code 1, `api` `Exited (3)`, the only container of the project (no etl, train, mlflow), and the log ends with `StartupError: No exported model at /models/banking-intent-classifier/2 (missing manifest.json): run promote first`.

**4b. Serving alone, model present.** Same command with `SERVING__MODEL_VERSION=1`. Result: `up` exit code 0, `api` `Up (healthy)` as the only container, no log line about ETL, Alembic or training, `/ready` -> `{"status":"ready","model_version":"1"}`.

**5. The retraining command needs no profile flag.** `train` sits behind the `pipeline` and `full` profiles, yet the documented command has no `--profile`. Checked with `train` replaced by an `echo`:

```bash
docker compose -p ml-service-proof -f docker-compose.yaml -f - run --rm train <<<'services: {mlflow: {ports: !reset []}, train: {command: ["sh", "-c", "echo TRAIN-RAN-AFTER-DEPENDENCIES"]}}'
```

Result: `etl` started and exited 0, `mlflow` became healthy, and only then did `train` run (exit code 0). The same holds for `docker compose up -d api` (profile `serve`).

**6. A full run from empty volumes, after the Dockerfiles moved to `docker/` (2026-12-07).** A throwaway project (`-p ml-service-fullproof`, so its own four volumes) with the host ports remapped to run next to a live stack:

```bash
SERVING__MODEL_VERSION=1 docker compose -p ml-service-fullproof -f docker-compose.yaml -f - --profile full up -d --build --wait <<'EOF'
services:
  mlflow: {ports: !override ["15000:5000"]}
  api-full: {ports: !override ["18000:8000"]}
EOF
```

Result: `up` exit code 0, 5 min 22 s in total (about 80 s of cached image builds, then the run).

```text
16:49:56  etl      "ETL done in 3.90s: version=7cc353ac1950... rows=13071 action=loaded"   (exit 0)
16:50:06  train    first log line, after mlflow was healthy
16:53:56  train    exit 0   (4 experiments of 26-59 s, then promote: registered v1, alias champion)
16:53:56  api-full start    (same second)
16:54:01  api-full healthy
```

- The data version hash is `7cc353ac1950`, the same as in the original run, so the hash reproduces from empty volumes.
- MLflow holds 4 finished runs, each tagged with that hash. `/ready` answers `{"status":"ready","model_version":"1"}`.
- With the default sample (1000 rows per split, 2 epochs) the model is nearly untrained: best validation macro-F1 0.137, and test sentences get `unknown` at about 0.02 confidence. The proof is about the pipeline and its ordering, not model quality (see the README quick start).
- MLflow only accepts the Host headers in `--allowed-hosts` (`localhost:5000`, `127.0.0.1:5000`, `mlflow:5000`). A remapped host port such as 15000 is rejected, so the check used `curl -H 'Host: localhost:5000' localhost:15000/...`. If you remap the MLflow port permanently, add the new `host:port` to the list in `docker/Dockerfile.mlflow`.

Remove the project with `docker compose -p ml-service-fullproof down -v`.

**Image checks** (re-run after moving the Dockerfiles to `docker/`):

- Non-root: `docker run --rm --entrypoint id ml-service-<name>` reports `uid=10001` for `mlflow`, `etl`, `train` and `api`.
- Slim runtime: `uv`, `gcc`, `cc`, `make` and `git` are not in any image (the builder stage is not shipped). `pip` is: it comes with the `python:3.14-slim` base. Sizes: `etl` 910 MB, `mlflow` 1.34 GB, `api` 2.22 GB, `train` 2.46 GB (torch dominates the last two).
- Build context: a probe Dockerfile in `docker/` that copies the whole context shows no `.env`, `.git`, `tests/`, `data/` or `models/`, so the root `.dockerignore` still applies.
- Cache layering: after appending a comment to a file under `src/`, rebuilding `docker/Dockerfile.serve` reused the dependency layer (`uv sync --locked ... --no-install-project`, `CACHED`) and re-ran only the steps from `COPY src` onward.
