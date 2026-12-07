# Model serving

> Detail page of the [project README](../README.md).

FastAPI service in `src/ml_service/api/`, started with `python -m ml_service.api` (host, port and grace period come from the config). Endpoints and examples: [API reference](../README.md#api-reference).

```bash
uv run python -m ml_service.api   # needs data/app.db (migrated + ETL) and the exported model
```

## Which model is served

The config names one exact artifact: `serving.model_root` plus `serving.model_version` (a number, never "latest"), resolved to `<model_root>/<mlflow.registered_model_name>/<version>/`.

- **Delivery:** the `model-store` named volume. `train` writes it; the API mounts it read-only at `/models`. Outside Compose it is the `models/` directory.
- **Fine-tuned, not base:** startup refuses to run unless `manifest.json` has the pinned version and the model head has exactly the manifest's intents with matching `id2label` (the pretrained checkpoint has no 77-way head). It also compares the database `intents` table with the manifest. `GET /api/v1/model` and the startup log show the lineage.
- **One manifest schema:** `ml_service/manifest.py` defines it once; `promote` writes it and the API validates against it, so they cannot drift apart.
- **No prompt template:** this is a classifier, so there is nothing to version beyond the model and tokenizer files.
- **Compose:** the pin lives in `configs/default.yaml` (`"2"`). A fresh Compose training run is version 1: use `SERVING__MODEL_VERSION=1`.

## Concurrency and timeouts

Inference is blocking CPU/GPU work and must not run on the event loop.

| Option | Why not |
| --- | --- |
| model call inside an `async def` handler | freezes every other request while it runs |
| plain `def` handler | runs in Starlette's shared thread pool (about 40 threads): parallel forward passes fight over the same cores, and nothing bounds the wait |
| process pool | one model copy per worker plus serialization; no gain for a 67 M model |

Chosen: **one dedicated worker thread** (`InferenceRunner`, `inference.py`). Torch releases the GIL, so the loop keeps serving other requests, and forward passes run one at a time. Requests queue up to `serving.max_pending_requests` (32); beyond that they get a 503 at once instead of an unbounded queue. Each prediction is awaited for at most `api.request_timeout_seconds` (5 s, queue wait included), then the client gets a 504. A warm prediction takes about 8 ms on the Apple GPU, so 5 s is generous but not infinite.

Limit: asyncio can stop waiting for a thread but cannot kill it, so a timed-out forward pass still finishes. The single worker and the pending cap (which counts work until it really ends) bound the pile-up.

Saving the prediction (`predictions` table) is synchronous SQLite, so it runs as a background task after the response. A failed write is logged and never turns a good prediction into an error.

## Errors

Every failure has the one body shape shown in the [API reference](../README.md#api-reference), whatever internal exception caused it. Domain errors are `ApiError` subclasses (`errors.py`) with handlers; the single catch-all handler is an app-boundary safety net that logs the traceback and returns a generic 500. Every handled error is logged: expected cases (bad input, oversize, overload, timeout, unknown route) as WARNING with field names but never the submitted values, a 500 as ERROR with traceback and chained cause.

## Unknown intents

The classifier is closed-set, so off-topic text still gets an intent. When the top softmax probability is below `serving.min_confidence` (0.6), the API answers `unknown` and stores the prediction without an intent. The value was chosen on the validation split (1,999 rows, accuracy 0.903) of the served model:

| threshold | predictions kept | accuracy of kept | correct predictions rejected | 12 off-topic sentences rejected |
| --- | --- | --- | --- | --- |
| 0.4 | 96.6 % | 0.923 | 1.2 % | 75 % |
| 0.5 | 93.0 % | 0.945 | 2.8 % | 83 % |
| **0.6** | **89.9 %** | **0.956** | **4.9 %** | **100 %** |
| 0.7 | 85.1 % | 0.967 | 8.9 % | 100 % |
| 0.8 | 77.5 % | 0.981 | 15.9 % | 100 % |

0.6 is the first value that rejects every off-topic sentence while losing under 5 % of correct predictions; 0.7 doubles that loss for no gain. Twelve sentences are a sanity check, not a benchmark.

## One intent per message

The model gives one label per message. In `I lost my card and also want to change my pin` the answer covers one request (`change_pin`, 0.95) and does not say the other was ignored. Treat the intent as "the main request". See [bug 3](bug-report.md#bug-3-two-requests-in-one-message-one-is-lost).

## Stored predictions and privacy

Each served prediction is stored in the `predictions` table (request id, intent, confidence, model version, time). Raw user text can be sensitive, so only the first `serving.stored_text_max_chars` (200) characters are kept; set it to 0 to store none. The text is never written to the logs.

## Lifespan and graceful shutdown

Startup and cleanup live in FastAPI's lifespan. On start it opens the database, loads and warms up the model and checks that both agree. Any failure aborts startup with a message and releases what was already opened. On SIGTERM the service first drains (see [Observability](observability.md#logging-health-checks-and-input-limits)), then uvicorn stops accepting connections and waits up to `api.shutdown_timeout_seconds` (10 s, the same value as `--timeout-graceful-shutdown`) for in-flight requests. That is far more than a prediction needs. Then the lifespan stops the inference worker, disposes the database engine and releases the model and GPU cache. In Compose, `stop_grace_period` is 15 s: longer than the 2 s drain plus the 10 s grace, otherwise Docker would SIGKILL the process mid-drain.
