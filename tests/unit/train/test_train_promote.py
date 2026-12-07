"""Run selection and export, tested against a real (SQLite) MLflow store without any training."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from mlflow import MlflowClient
from mlflow.entities import Run

from ml_service.config import get_settings
from ml_service.manifest import MANIFEST_NAME
from ml_service.train.errors import TrainingError
from ml_service.train.promote import (
    _best_run,
    _export,
    _model_uri,
    _val_macro_f1,
)
from ml_service.train.tracking import BEST_METRIC, MODEL_URI_TAG
from tests.helpers.train import tiny_model, tiny_tokenizer

DATA_VERSION = "a" * 64


@pytest.fixture
def client(
    config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MlflowClient]:
    monkeypatch.setenv("MLFLOW__TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    get_settings.cache_clear()
    yield MlflowClient(tracking_uri=get_settings().mlflow.tracking_uri)
    get_settings.cache_clear()


@pytest.fixture
def experiment_id(client: MlflowClient) -> str:
    return client.create_experiment(get_settings().mlflow.experiment_name)


def _run(
    client: MlflowClient,
    experiment_id: str,
    name: str,
    f1: float,
    *,
    data_version: str = DATA_VERSION,
    cap: str = "None",
    status: str = "FINISHED",
) -> Run:
    run = client.create_run(
        experiment_id,
        tags={
            "mlflow.runName": name,
            "data.version_hash": data_version,
            MODEL_URI_TAG: f"models:/{name}",
        },
    )
    client.log_param(run.info.run_id, "max_samples_per_split", cap)
    client.log_metric(run.info.run_id, BEST_METRIC, f1)
    client.set_terminated(run.info.run_id, status)
    return client.get_run(run.info.run_id)


def test_best_run_is_the_highest_f1_among_comparable_runs(client, experiment_id):
    _run(client, experiment_id, "low", 0.50)
    _run(client, experiment_id, "high", 0.80)
    _run(client, experiment_id, "mid", 0.65)

    assert _best_run(client, get_settings(), DATA_VERSION).info.run_name == "high"


@pytest.mark.parametrize(
    ("ineligible", "kwargs"),
    [
        ("other data version", {"data_version": "b" * 64}),
        ("other sample cap", {"cap": "256"}),
        ("failed run", {"status": "FAILED"}),
        ("killed run", {"status": "KILLED"}),
    ],
)
def test_best_run_ignores_runs_that_are_not_comparable(client, experiment_id, ineligible, kwargs):
    _run(client, experiment_id, "eligible", 0.50)
    _run(client, experiment_id, ineligible, 0.99, **kwargs)  # better score, must still lose

    assert _best_run(client, get_settings(), DATA_VERSION).info.run_name == "eligible"


def test_best_run_without_candidates_says_to_run_the_experiments(client, experiment_id):
    _run(client, experiment_id, "other", 0.9, data_version="b" * 64)

    with pytest.raises(TrainingError, match=r"No finished run.*run the experiments first"):
        _best_run(client, get_settings(), DATA_VERSION)


def test_best_run_without_the_experiment_is_a_clear_error(client):
    with pytest.raises(TrainingError, match="does not exist"):
        _best_run(client, get_settings(), DATA_VERSION)


def test_run_without_a_logged_model_or_metric_is_a_clear_error(client, experiment_id):
    bare = client.create_run(experiment_id)

    with pytest.raises(TrainingError, match="no model_uri tag"):
        _model_uri(bare)
    with pytest.raises(TrainingError, match="no best_val_macro_f1 metric"):
        _val_macro_f1(bare)


def test_export_writes_a_loadable_model_with_manifest(tmp_path: Path):
    target = tmp_path / "models" / "name" / "3"

    _export(target, tiny_model(), tiny_tokenizer(tmp_path), {"version": "3"})

    assert json.loads((target / MANIFEST_NAME).read_text()) == {"version": "3"}
    assert (target / "model.safetensors").exists()
    assert not target.with_name("3.tmp").exists()  # no staging directory is left behind


def test_export_never_replaces_an_existing_version(tmp_path: Path):
    target = tmp_path / "models" / "name" / "3"
    target.mkdir(parents=True)
    (target / "model.safetensors").write_text("the bytes serving may be loading")

    with pytest.raises(TrainingError, match=r"already exists.*immutable"):
        _export(target, tiny_model(), tiny_tokenizer(tmp_path), {})

    assert (target / "model.safetensors").read_text() == "the bytes serving may be loading"


def test_a_failed_export_leaves_neither_target_nor_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "models" / "name" / "3"
    tokenizer = tiny_tokenizer(tmp_path)

    def disk_full(*_: object, **__: object) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(type(tokenizer), "save_pretrained", disk_full)

    with pytest.raises(OSError, match="no space"):
        _export(target, tiny_model(), tokenizer, {})

    assert not target.exists()
    assert not target.with_name("3.tmp").exists()
