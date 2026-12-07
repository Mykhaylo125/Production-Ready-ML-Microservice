"""CheckList-style behavioral tests (Ribeiro et al., ACL 2020) on the real exported model.

Run with `uv run pytest -m behavioral`. They are opt-in because they load real weights.
Every test sends its text to `POST /api/v1/predict` of the real app (FastAPI `TestClient`, the real
model, a temporary database), so the answer is exactly what a client would receive: an intent, or
"unknown" when the confidence is under `serving.min_confidence`. The tests do not repeat that rule.

Types: MFT = minimum functionality test (a simple case with a known answer), INV = invariance
(a label-preserving change must not change the answer), DIR = directional expectation (a change
that must move the answer in a known direction).

Each test allows a share of failures (a budget) instead of none, as CheckList does: one flipped
case in thirty is noise, ten is a defect. Budgets were set from measured rates, see the README.
"""

import logging
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from behavioral_cases import ENTITY_PAIRS, NEGATIONS, OFF_TOPIC, PARAPHRASES
from checklist import FILLERS, PUNCTUATION, Failures, drop_letter, swap_letters
from fastapi.testclient import TestClient

from ml_service.api.app import create_app
from ml_service.api.schemas import UNKNOWN_INTENT
from ml_service.config import PROJECT_ROOT, get_settings
from ml_service.db.models import Intent
from ml_service.db.session import create_db_engine, session_scope
from ml_service.manifest import MANIFEST_NAME, Manifest

pytestmark = pytest.mark.behavioral

Serve = Callable[[str], str]


def _migrate() -> None:
    """Create the schema in the database that the settings point to."""
    # alembic's fileConfig replaces the root log handlers (also pytest's live-log handler) and
    # level: undo that right away, so the tests keep their logging
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


@pytest.fixture(scope="module")
def serve(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Serve]:
    """`text -> intent answered by the API`: real app and model, temporary database, CPU."""
    settings = get_settings()
    version = os.environ.get("BEHAVIORAL_MODEL_VERSION", settings.serving.model_version)
    model_dir: Path = settings.serving.model_root / settings.mlflow.registered_model_name / version
    if not (model_dir / MANIFEST_NAME).is_file():
        pytest.skip(f"no exported model at {model_dir}: run `python -m ml_service.train promote`")
    intent_names = Manifest.model_validate_json(
        (model_dir / MANIFEST_NAME).read_text()
    ).intent_names

    # module-scoped, so no function-scoped `monkeypatch` fixture: the context undoes the overrides
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DATABASE__PATH", str(tmp_path_factory.mktemp("behavioral") / "app.db"))
        env.setenv("SERVING__MODEL_VERSION", version)
        env.setenv("SERVING__DEVICE", "cpu")  # same numbers on every machine
        get_settings.cache_clear()
        _migrate()
        # startup refuses a database whose intents differ from the model's, so seed them
        engine = create_db_engine(get_settings().database.path)
        with session_scope(engine) as session:
            session.add_all(Intent(id=i, name=name) for i, name in enumerate(intent_names))
        engine.dispose()

        try:
            with TestClient(create_app()) as client:  # the lifespan loads the real model

                def answer(text: str) -> str:
                    response = client.post("/api/v1/predict", json={"text": text})
                    response.raise_for_status()
                    return response.json()["intent"]

                yield answer
        finally:
            get_settings.cache_clear()  # later tests must not see the temporary database


def _cases() -> list[tuple[str, str]]:
    return [(intent, text) for intent, texts in PARAPHRASES.items() for text in texts]


def _check_invariance(
    serve: Serve,
    name: str,
    perturbations: tuple[Callable[[str], str | None], ...],
    also_accept: frozenset[str] = frozenset(),
) -> Failures:
    """Perturb every sentence the model already gets right; the answer must stay the same.

    `also_accept` lists answers that count as a pass besides the original intent.
    """
    failures = Failures(name)
    for intent, text in _cases():
        if serve(text) != intent:
            continue  # a wrong baseline is the MFT's job; counting it twice blurs the cause
        for perturb in perturbations:
            changed = perturb(text)
            if changed is None:
                continue
            answer = serve(changed)
            ok = answer == intent or answer in also_accept
            failures.record(ok, f"{text!r} -> {changed!r}: {intent} became {answer}")
    return failures


def test_mft_paraphrases_map_to_their_intent(serve: Serve):
    # capability: vocabulary. Plain one-intent sentences are what the model was trained for.
    # measured: v2 20 %, v1 17 %. Most misses are the right label under the 0.6 confidence bar.
    failures = Failures("MFT paraphrases")
    for intent, text in _cases():
        answer = serve(text)
        failures.record(answer == intent, f"{text!r}: expected {intent}, got {answer}")
    failures.assert_rate_at_most(0.25)


def test_inv_filler_words_do_not_change_the_intent(serve: Serve):
    # a greeting or a thank-you says nothing about what the customer wants
    # measured: v2 4 %, v1 4 %
    _check_invariance(serve, "INV filler words", FILLERS).assert_rate_at_most(0.10)


def test_inv_punctuation_does_not_change_the_intent(serve: Serve):
    # people end a question with "?", "!!!" or nothing; the request is the same
    # measured: v2 2 %, v1 1 %
    _check_invariance(serve, "INV punctuation", PUNCTUATION).assert_rate_at_most(0.10)


TYPOS = (swap_letters, drop_letter)


def test_inv_typos_never_turn_into_another_intent(serve: Serve):
    # a human reads "chnage my pin" as "change my pin". Falling back to "unknown" is acceptable
    # (the client can ask again); a different confident intent misleads the customer.
    # measured: v2 9 %
    failures = _check_invariance(
        serve, "INV typos (wrong intent)", TYPOS, frozenset({UNKNOWN_INTENT})
    )
    failures.assert_rate_at_most(0.15)


@pytest.mark.xfail(
    strict=True, reason="known weakness: one typo drops confidence below 0.6 (README bug report)"
)
def test_inv_typos_keep_the_answer(serve: Serve):
    # the stricter form of the test above: the answer must not change at all.
    # measured: v2 66 %, v1 59 %. Strict xfail: when a retrained model passes, this test fails
    # on purpose, so the xfail and the README bug report get updated.
    _check_invariance(serve, "INV typos (any change)", TYPOS).assert_rate_at_most(0.15)


@pytest.mark.xfail(
    strict=True, reason="known weakness: the model ignores negation (README bug report)"
)
def test_dir_negation_removes_the_intent(serve: Serve):
    # "I did not lose my card" is not a lost-card report, so the lost-card answer must go.
    # measured: v2 100 %, v1 88 %. Strict xfail, same reason as the typo test.
    failures = Failures("DIR negation")
    for affirmative, negated, intent in NEGATIONS:
        if serve(affirmative) != intent:
            continue
        answer = serve(negated)
        failures.record(answer != intent, f"{negated!r}: still answered {answer}")
    failures.assert_rate_at_most(0.25)


def test_dir_naming_an_entity_moves_the_intent_towards_it(serve: Serve):
    # saying "Apple Pay" or "virtual card" names the product the customer asks about
    # measured: v2 0 %, v1 0 % (with 5 cases one flip is already 20 %)
    failures = Failures("DIR entities")
    for base, with_entity, expected in ENTITY_PAIRS:
        answer = serve(with_entity)
        failures.record(answer == expected, f"{base!r} -> {with_entity!r}: got {answer}")
    failures.assert_rate_at_most(0.20)


def test_mft_off_topic_input_is_answered_unknown(serve: Serve):
    # the model has 77 classes and no "other": a confident intent for these is always wrong
    # measured: v2 0 %, v1 0 %. The closest call is 0.596 against the 0.6 bar: one flip is allowed.
    failures = Failures("MFT off-topic")
    for text in OFF_TOPIC:
        answer = serve(text)
        failures.record(answer == UNKNOWN_INTENT, f"{text!r}: answered {answer}")
    failures.assert_rate_at_most(0.10)
