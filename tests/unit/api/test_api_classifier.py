import json
from pathlib import Path

import pytest

from ml_service.api.classifier import IntentClassifier, resolve_device
from ml_service.api.errors import StartupError
from ml_service.manifest import MANIFEST_NAME
from tests.helpers.api import make_manifest
from tests.helpers.train import INTENT_NAMES, tiny_model, tiny_tokenizer


def export(directory: Path, *, labeled: bool = True, version: str = "2") -> Path:
    """What promote writes, built from a tiny offline model."""
    model = tiny_model()
    if labeled:  # training sets id2label from the intent names; a bare config has LABEL_0...
        model.config.id2label = dict(enumerate(INTENT_NAMES))
        model.config.label2id = {name: i for i, name in enumerate(INTENT_NAMES)}
    model.save_pretrained(directory)
    tiny_tokenizer(directory).save_pretrained(directory)
    (directory / MANIFEST_NAME).write_text(make_manifest(version).model_dump_json())
    return directory


def test_loads_the_exported_model_and_predicts(tmp_path: Path):
    classifier = IntentClassifier(export(tmp_path), "2", "cpu")

    result = classifier.predict("w0 w1 w2")

    assert result.intent == INTENT_NAMES[result.intent_id]
    assert 0 < result.confidence <= 1
    classifier.close()


def test_text_beyond_the_model_limit_is_truncated_not_rejected(tmp_path: Path):
    classifier = IntentClassifier(export(tmp_path), "2", "cpu")

    assert classifier.predict("w0 " * 5000).confidence > 0


def test_a_version_other_than_the_pinned_one_is_refused(tmp_path: Path):
    with pytest.raises(StartupError, match="pins"):
        IntentClassifier(export(tmp_path, version="1"), "2", "cpu")


def test_labels_that_do_not_match_the_manifest_are_refused(tmp_path: Path):
    with pytest.raises(StartupError, match="do not match the manifest"):
        IntentClassifier(export(tmp_path, labeled=False), "2", "cpu")


def test_a_directory_without_a_manifest_says_to_run_promote(tmp_path: Path):
    with pytest.raises(StartupError, match="run promote first"):
        IntentClassifier(tmp_path, "2", "cpu")


def test_a_broken_manifest_is_a_startup_error(tmp_path: Path):
    export(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"version": "2"}))

    with pytest.raises(StartupError, match="Invalid"):
        IntentClassifier(tmp_path, "2", "cpu")


def test_extra_manifest_keys_do_not_break_loading(tmp_path: Path):
    export(tmp_path)
    manifest = json.loads((tmp_path / MANIFEST_NAME).read_text())
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({**manifest, "alias": "champion"}))

    IntentClassifier(tmp_path, "2", "cpu").close()


@pytest.mark.parametrize(("available", "expected"), [(True, "mps"), (False, "cpu")])
def test_auto_device_uses_the_gpu_only_when_present(
    monkeypatch: pytest.MonkeyPatch, available: bool, expected: str
):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: available)

    assert resolve_device("auto") == expected


def test_an_explicit_gpu_request_without_a_gpu_is_a_startup_error(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)

    with pytest.raises(StartupError, match="not available"):
        resolve_device("mps")

    assert resolve_device("cpu") == "cpu"  # an explicit cpu is always honoured
