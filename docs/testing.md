# Testing

> Detail page of the [project README](../README.md).

Unit tests check that the code does what it should. Behavioral tests check how the trained model behaves on inputs that an accuracy score never looks at.

```bash
uv run pytest                  # unit tests: about 20 seconds, no model weights needed
uv run pytest -m behavioral    # behavioral tests: need the exported model in models/
BEHAVIORAL_MODEL_VERSION=1 uv run pytest -m behavioral             # another model version
uv run pytest -m behavioral -o log_cli=true --log-cli-level=INFO   # also print every failure rate
```

- A plain `uv run pytest` skips the behavioral tests (marker and default in `pyproject.toml`). Naming the folder is not enough: you still need `-m behavioral`.
- The behavioral tests use `serving.model_version` (currently `2`) unless `BEHAVIORAL_MODEL_VERSION` says otherwise. They run on CPU to remove GPU differences.
- They need no Docker and no running service: each run starts the real FastAPI app in the test process (`TestClient`) with the real model and a temporary SQLite file. Nothing is written to `data/app.db` or to the volumes.
- If `models/banking-intent-classifier/<version>/` is missing, the tests are skipped with a message that names the folder. They never download anything.

Layout: `tests/unit/` (by area: `api`, `etl`, `train`, `core`, `infra`), `tests/behavioral/`, shared fakes and cases in `tests/helpers/`, shared fixtures in `tests/conftest.py`.

## What the unit tests cover

More than 240 tests; none loads real model weights or uses the network.

| Area | Folder | What is checked |
|---|---|---|
| API | `unit/api/` | valid and invalid requests, the error body, the 504 timeout, the pending cap, request ids, health and readiness, input limits, graceful shutdown, startup checks (manifest, version, labels), device choice, and that user text never appears in logs |
| ETL | `unit/etl/` | cleaning rules, deduplication, leakage removal, stable version hash, a second run that changes nothing |
| Database, config, logging | `unit/core/` | migrations (also with data in the tables), constraints, UTC timestamps, current version; profiles, environment overrides, clear errors for broken YAML; JSON format and request id in every line |
| Training and promotion | `unit/train/` | freezing strategies, class-weighted loss, metrics, MLflow runs, registry alias and export, using a tiny model built inside the test |
| Containers | `unit/infra/` | Dockerfile, Compose and `.dockerignore` rules |
| Behavioral helpers | `behavioral/test_behavioral_helpers.py` | typo and filler functions and the failure-budget check (no model needed) |

The API tests use a fake classifier (`FakeClassifier` in `tests/helpers/api.py`) that can answer slowly or fail on demand. They check how the API behaves, not what the model knows.

## Behavioral tests

Accuracy is one number for the whole test set. It cannot show that the model fails on a certain kind of input. The behavioral tests follow the CheckList method ([Ribeiro et al., ACL 2020](https://arxiv.org/abs/2005.04118)): pick a capability, write inputs for it, count the failures. Three test types:

- **MFT (minimum functionality test):** a simple input with a known right answer.
- **INV (invariance test):** change the input in a way that keeps its meaning. The answer must not change.
- **DIR (directional expectation test):** change the input in a way that must move the answer in a known direction.

The tests are in `tests/behavioral/test_behavioral.py`. The inputs (`tests/helpers/behavioral_cases.py`) are written by hand, not taken from Banking77, so they cannot overlap with the training or test data. The helpers are in `tests/helpers/behavioral.py`. Every test sends text to `POST /api/v1/predict` and checks the intent in the response, including `unknown` below the 0.6 confidence bar (the API applies that rule, the tests do not repeat it).

Each test has a **budget**: the share of cases allowed to fail. A budget of zero would fail on one unlucky sentence, so each budget is the measured rate plus some room. Two tests describe weaknesses that exist today and are marked `xfail(strict=True)`: the suite is green now, and turns red the day a better model passes them. That is the signal to remove the mark and update the bug report.

| Capability | Type | What the test does | Why the expectation is fair | Budget | v2 (served) | v1 |
|---|---|---|---|---|---|---|
| Vocabulary | MFT | 10 intents, 3 own phrasings each (30 cases): the right intent must come back | clear, plain requests | 25 % | 20 % | 17 % |
| Robustness: filler words | INV | add a greeting or a thank-you | adds no banking meaning | 10 % | 4 % | 4 % |
| Robustness: punctuation | INV | end with `?`, `!!!`, `.` or `...` | people write this in many ways; the request is the same | 10 % | 2 % | 1 % |
| Robustness: typos, wrong intent | INV | swap or drop one letter in a long word; `unknown` is accepted, another intent is not | a person reads `chnage` as `change`; "not sure" is fine, a confident wrong answer is not | 15 % | 9 % | 9 % |
| Robustness: typos, any change | INV | same inputs, the answer must not change at all | same reason, stricter | 15 % | **66 %** (xfail) | 59 % |
| Negation | DIR | negate a sentence the model gets right: the old intent must go away | "I did not lose my card" is not a lost-card report | 25 % | **100 %** (xfail) | 88 % |
| Named entity | DIR | add `Apple Pay`, `Google Pay` or `virtual`: the answer must move to that product's intent | the entity names the product the customer asks about | 20 % | 0 % | 0 % |
| Out-of-domain | MFT | 12 off-topic sentences must be answered `unknown` | the model has no "other" class, so a confident intent is always wrong | 10 % | 0 % | 0 % |

Notes:

- **Casing is not tested:** the tokenizer lowercases everything, so the test would always pass.
- **Typos have two tests** because the failures are of two different kinds ([bug 2](bug-report.md#bug-2-one-typo-can-change-the-answer)).
- **The off-topic list is new.** The twelve sentences from the threshold table were not saved. This list is in the repository, and all twelve are rejected at 0.6 as well.
- The INV tests start only from sentences the model already answers correctly; a wrong start belongs to the MFT, and counting it twice would hide which test found it. The negation and entity tests also skip pairs that do not qualify (a wrong affirmative answer, or a base sentence that already gives the target intent). A small test checks that every intent name in the cases exists in the model.
- The numbers come from one CPU run: v2 is MLflow run `418c316e6c06`, v1 is run `e2a431405dfa`, both from data version `7cc353ac1950` and base model revision `12040accade4`.
- The inputs are the same on every run (the perturbations use no random numbers). Confidence values can still move a little with another PyTorch version or CPU, so read the rates as a baseline for this setup. The most sensitive case is `what time is it in Tokyo` on v2 (0.596 against the 0.6 bar), which is why the off-topic budget allows one flip.
