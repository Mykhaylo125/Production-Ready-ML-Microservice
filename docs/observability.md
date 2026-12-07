# Logging, health checks and input limits

> Detail page of the [project README](../README.md).

**Logs** use Python's `logging`, configured once per entrypoint (`logging_setup.py`, shared by ETL, training and the API). `logging.format` is `text` in dev and `json` in prod: one JSON object per line. uvicorn's loggers use the same handler and its access log is replaced by the request line below, so nothing on stdout has another format (`jq -c .` parses every line).

```json
{"timestamp": "2026-12-07T10:15:02.314+00:00", "level": "INFO", "logger": "ml_service.api.routes", "message": "Inference: 17 chars, 8.2 ms, card_arrival (0.97)", "request_id": "5f0c...", "input_chars": 17, "latency_ms": 8.2, "intent": "card_arrival", "confidence": 0.9712, "unknown": false}
```

| Field | Meaning |
|---|---|
| `timestamp`, `level`, `logger`, `message` | always present; timestamp is UTC, millisecond precision |
| `request_id` | on every record written while a request is handled (also in the background save), absent at startup and in ETL/training |
| `exception` | the full traceback, on every error record that has one |
| other keys | structured fields of the event (`method`, `path`, `status`, `duration_ms`, `input_chars`, `latency_ms`, `load_seconds`, ...) |

| Event | Level | Content |
|---|---|---|
| startup, model load, ready, drain, shutdown, stopped | INFO | model load time (`load_seconds`, includes warm-up), lineage, device, profile |
| every request | INFO | method, path, status, `duration_ms` (`/health` and `/ready` only at DEBUG) |
| every prediction | INFO | `input_chars`, `latency_ms`, intent (or `unknown`), confidence |
| handled errors | WARNING | code and message; a 500 is ERROR with traceback |
| unhandled exceptions | ERROR | traceback; the client gets a generic 500 with the request id |

**Request id.** The `X-Request-ID` header (the client's if it matches `[A-Za-z0-9._-]{1,64}`, else generated) is set by the middleware, echoed in the response and the error body, stored in `predictions.request_id` and added to every log record through a context variable. To trace a request, `grep` the logs for the id or look it up in the table.

**Privacy.** User text is never logged at any level: the `Inference` line has the length only, and validation errors log field names, not values. A test sends a marker string through a successful, an oversized and an invalid request at DEBUG and searches every record.

**`/health` and `/ready`** are unversioned probes.

| Endpoint | 200 when | Does not check |
|---|---|---|
| `/health` (liveness) | the process responds | any dependency: a restart would not fix a database problem |
| `/ready` (readiness) | the model is loaded and the service is not shutting down | the database: a failed audit write never fails a prediction |

Two limits of what a probe can see, because of how uvicorn works:

- uvicorn listens only after startup (the model load) is done, so before that a probe sees "connection refused", not 503. The not-loaded state is still modelled (an app whose lifespan has not run answers 503, tested), and a failed load makes the process exit.
- on SIGTERM uvicorn closes its socket at once, so a flag set in the lifespan shutdown could never be seen. `DrainingServer` (`api/__main__.py`) flips `/ready` to 503 first and keeps serving for `api.shutdown_drain_seconds` (2 s; 0 in dev), so a load balancer can stop routing here before connections are refused. Try it: `docker compose up -d api`, `docker compose kill -s SIGTERM api`, then `curl -i localhost:8000/ready` within two seconds: 503, then connection refused.

**Input limits** are enforced before any inference:

- `serving.max_text_chars` (1000; the longest Banking77 message is far shorter, and the model truncates at 512 tokens): longer text gets 413 `input_too_long` with a message that states the size and the limit.
- `api.max_body_bytes` (16384): a request that declares a larger `Content-Length` gets 413 `request_too_large` before its body is read.

**Secret scanning.** [Gitleaks](https://github.com/gitleaks/gitleaks) runs as a pre-commit hook (pinned release), so a staged secret blocks the commit. `.env` is gitignored; `.env.example` documents the contract. The hook sees only staged changes, so scan the whole history separately with the official GHCR image (the Docker Hub mirror can be blocked by organisation policy; the repository is mounted read-only):

```bash
docker run --rm -v "$PWD:/repo:ro" ghcr.io/gitleaks/gitleaks:v8.30.1 git /repo --redact
```

Scan record (2026-12-07, Gitleaks v8.30.1, default rules, all branches): **76 commits scanned (`dev` after PR #12), about 1.03 MB, no leaks.** `git log --all -- .env` is empty, so `.env` was never committed. Re-run the scan before each release.

Hook check (2026-12-07): a staged file with a random, GitHub-token-shaped string made `pre-commit run gitleaks` fail with exit code 1 (`RuleID: github-pat`, file and line shown, secret redacted). To repeat it: `echo 'GITHUB_TOKEN=ghp_<36 random letters and digits>' > scratch_secret.txt && git add scratch_secret.txt && uv run pre-commit run gitleaks`, then `git reset -q scratch_secret.txt && rm scratch_secret.txt`.
