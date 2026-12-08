"""CheckList-style behavioral tests (Ribeiro et al., ACL 2020) on the real exported model.

Run with `uv run pytest -m behavioral`. They are opt-in because they load real weights.
Every test sends its text to `POST /api/v1/predict` of the real app (FastAPI `TestClient`, the real
model, a temporary database), so the answer is exactly what a client would receive: an intent, or
"unknown" when the confidence is under `serving.min_confidence`. The tests do not repeat that rule.

Types: MFT = minimum functionality test (a simple case with a known answer), INV = invariance
(a label-preserving change must not change the answer), DIR = directional expectation (a change
that must move the answer in a known direction).

Each test allows a share of failures (a budget) instead of none, as CheckList does: one flipped
case in thirty is noise, ten is a defect. A budget is the failure rate measured on models v1 and
v2 plus some room; the measured rates are in the README (Behavioral tests).
"""

import logging
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from ml_service.api.app import create_app
from ml_service.api.schemas import UNKNOWN_INTENT
from ml_service.config import PROJECT_ROOT, Settings, get_settings
from ml_service.db.models import Intent
from ml_service.db.session import create_db_engine, session_scope
from ml_service.manifest import MANIFEST_NAME, Manifest
from tests.helpers.behavioral import FILLERS, PUNCTUATION, TYPOS, Failures, Perturbation
from tests.helpers.behavioral_cases import (
    ENTITY_PAIRS,
    NEGATIONS,
    OFF_TOPIC,
    PARAPHRASE_CASES,
    PARAPHRASES,
)

pytestmark = pytest.mark.behavioral

PredictIntent = Callable[[str], str]


def _create_database(intent_names: list[str]) -> None:
    """Migrate the database the settings point to and seed the model's intents into it."""
    # alembic's fileConfig replaces the root log handlers (also pytest's live-log handler) and
    # level: undo that right away, so the tests keep their logging
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)

    # startup refuses a database whose intents differ from the model's
    engine = create_db_engine(get_settings().database.path)
    with session_scope(engine) as session:
        session.add_all(Intent(id=i, name=name) for i, name in enumerate(intent_names))
    engine.dispose()


@pytest.fixture(scope="module")
def settings() -> Settings:
    """The real configuration, read fresh: an earlier test module may have left its own cached."""
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture(scope="module")
def model_version(settings: Settings) -> str:
    # `or`: an empty BEHAVIORAL_MODEL_VERSION means "not set" instead of a path without a version
    return os.environ.get("BEHAVIORAL_MODEL_VERSION") or settings.serving.model_version


@pytest.fixture(scope="module")
def model_dir(settings: Settings, model_version: str) -> Path:
    path = settings.serving.model_root / settings.mlflow.registered_model_name / model_version
    if not (path / MANIFEST_NAME).is_file():
        pytest.skip(f"no exported model at {path}: run `python -m ml_service.train promote`")
    return path


@pytest.fixture(scope="module")
def intent_names(model_dir: Path) -> list[str]:
    return Manifest.model_validate_json((model_dir / MANIFEST_NAME).read_text()).intent_names


@pytest.fixture(scope="module")
def predict_intent(
    tmp_path_factory: pytest.TempPathFactory, model_version: str, intent_names: list[str]
) -> Iterator[PredictIntent]:
    """`text -> intent answered by the API`: real app and model, temporary database, CPU."""
    # module-scoped, so no function-scoped `monkeypatch` fixture: the context undoes the overrides
    with pytest.MonkeyPatch.context() as env:
        database = tmp_path_factory.mktemp("behavioral") / "app.db"
        env.setenv("DATABASE__PATH", str(database))
        env.setenv("SERVING__MODEL_VERSION", model_version)
        env.setenv("SERVING__DEVICE", "cpu")  # no GPU differences
        get_settings.cache_clear()
        try:
            # an override that is silently ignored would migrate and fill the real data/app.db
            assert get_settings().database.path == database, "the temporary database is not used"
            _create_database(intent_names)
            with TestClient(create_app()) as client:  # the lifespan loads the real model

                def predict(text: str) -> str:
                    response = client.post("/api/v1/predict", json={"text": text})
                    # the error body names the API's error code, which raise_for_status() hides
                    assert response.status_code == 200, (
                        f"{text!r}: HTTP {response.status_code} {response.text}"
                    )
                    return response.json()["intent"]

                yield predict
        finally:
            get_settings.cache_clear()  # later tests must not see the temporary database


def _check_invariance(
    predict_intent: PredictIntent,
    name: str,
    perturbations: tuple[Perturbation, ...],
    also_accept: frozenset[str] = frozenset(),
) -> Failures:
    """Perturb every sentence the model already gets right; the answer must stay the same.

    `also_accept` lists answers that count as a pass besides the original intent.
    """
    failures = Failures(name)
    for intent, text in PARAPHRASE_CASES:
        if predict_intent(text) != intent:
            continue  # a wrong baseline is the MFT's job; counting it twice blurs the cause
        for perturb in perturbations:
            changed = perturb(text)
            if changed is None:
                continue
            answer = predict_intent(changed)
            ok = answer == intent or answer in also_accept
            failures.record(ok, f"{text!r} -> {changed!r}: {intent} became {answer}")
    return failures


def test_every_case_names_an_intent_the_model_has(intent_names: list[str]):
    # a misspelt intent would make its cases fail (MFT) or be skipped silently (INV, DIR)
    used = {
        *PARAPHRASES,
        *(intent for _, _, intent in NEGATIONS),
        *(intent for _, _, intent in ENTITY_PAIRS),
    }
    assert used <= set(intent_names), f"not model intents: {sorted(used - set(intent_names))}"


def test_mft_paraphrases_map_to_their_intent(predict_intent: PredictIntent):
    # capability: vocabulary. Plain one-intent sentences are what the model was trained for.
    # Most misses are the right label under the 0.6 confidence bar.
    failures = Failures("MFT paraphrases")
    for intent, text in PARAPHRASE_CASES:
        answer = predict_intent(text)
        failures.record(answer == intent, f"{text!r}: expected {intent}, got {answer}")
    failures.assert_rate_at_most(0.25)


def test_inv_filler_words_do_not_change_the_intent(predict_intent: PredictIntent):
    # a greeting or a thank-you says nothing about what the customer wants
    _check_invariance(predict_intent, "INV filler words", FILLERS).assert_rate_at_most(0.10)


def test_inv_punctuation_does_not_change_the_intent(predict_intent: PredictIntent):
    # people end a question with "?", "!!!" or nothing; the request is the same
    _check_invariance(predict_intent, "INV punctuation", PUNCTUATION).assert_rate_at_most(0.10)


def test_inv_typos_never_turn_into_another_intent(predict_intent: PredictIntent):
    # a human reads "chnage my pin" as "change my pin". Falling back to "unknown" is acceptable
    # (the client can ask again); a different confident intent misleads the customer.
    failures = _check_invariance(
        predict_intent, "INV typos (wrong intent)", TYPOS, frozenset({UNKNOWN_INTENT})
    )
    failures.assert_rate_at_most(0.15)


@pytest.mark.xfail(
    strict=True, reason="known weakness: one typo drops confidence below 0.6 (README bug report)"
)
def test_inv_typos_keep_the_answer(predict_intent: PredictIntent):
    # the stricter form of the test above: the answer must not change at all.
    # Strict xfail: when a retrained model passes, this test fails on purpose, so the xfail
    # and the README bug report get updated.
    _check_invariance(predict_intent, "INV typos (any change)", TYPOS).assert_rate_at_most(0.15)


@pytest.mark.xfail(
    strict=True, reason="known weakness: the model ignores negation (README bug report)"
)
def test_dir_negation_removes_the_intent(predict_intent: PredictIntent):
    # "I did not lose my card" is not a lost-card report, so the lost-card answer must go.
    # Strict xfail, same reason as the typo test.
    failures = Failures("DIR negation")
    for affirmative, negated, intent in NEGATIONS:
        if predict_intent(affirmative) != intent:
            continue
        answer = predict_intent(negated)
        failures.record(answer != intent, f"{negated!r}: still answered {answer}")
    failures.assert_rate_at_most(0.25)


def test_dir_naming_an_entity_moves_the_intent_towards_it(predict_intent: PredictIntent):
    # saying "Apple Pay" or "virtual card" names the product the customer asks about
    failures = Failures("DIR entities")
    for base, with_entity, expected in ENTITY_PAIRS:
        before = predict_intent(base)
        if before == expected:
            continue  # nothing to move: this pair would not test a direction
        answer = predict_intent(with_entity)
        failures.record(answer == expected, f"{base!r} ({before}) -> {with_entity!r}: got {answer}")
    failures.assert_rate_at_most(0.20)


def test_mft_off_topic_input_is_answered_unknown(predict_intent: PredictIntent):
    # the model has 77 classes and no "other": a confident intent for these is always wrong.
    # The closest call on v2 is 0.596 against the 0.6 bar, so one flip is allowed.
    failures = Failures("MFT off-topic")
    for text in OFF_TOPIC:
        answer = predict_intent(text)
        failures.record(answer == UNKNOWN_INTENT, f"{text!r}: answered {answer}")
    failures.assert_rate_at_most(0.10)
