"""Whole training path on a tiny random model, a seeded SQLite DB and a local MLflow store."""

import json
from collections.abc import Iterator
from pathlib import Path

import mlflow
import mlflow.transformers as mlflow_transformers
import pytest
from mlflow import MlflowClient
from sqlalchemy import Engine
from transformers import (
    AutoTokenizer,
    DistilBertForSequenceClassification,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from ml_service.config import get_settings
from ml_service.manifest import MANIFEST_NAME, Manifest
from ml_service.train import __main__ as train_main
from ml_service.train import experiments
from ml_service.train.errors import TrainingError
from ml_service.train.promote import promote
from ml_service.train.tracking import BEST_METRIC, MlflowMetricsCallback
from tests.helpers.train import INTENT_NAMES, seed_dataset, tiny_model, tiny_tokenizer

DATA_VERSION = "f" * 64
# the tests own their experiments: editing configs/default.yaml must never break them
EXPERIMENTS = [
    {"name": "head", "strategy": "head_only", "learning_rate": 1e-3, "imbalance": "none"},
    {"name": "partial", "strategy": "partial", "learning_rate": 5e-5, "imbalance": "none"},
    {"name": "full", "strategy": "full", "learning_rate": 5e-5, "imbalance": "weighted_ce"},
]


@pytest.fixture
def tracked(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MlflowClient]:
    """Seeded data, tiny offline model/tokenizer, MLflow on SQLite inside tmp_path."""
    seed_dataset(engine, DATA_VERSION)
    tokenizer = tiny_tokenizer(tmp_path)
    tokenizer.model_max_length = 512
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_, **__: tokenizer)
    monkeypatch.setattr(experiments, "load_model", lambda *_: tiny_model())
    # MLflow 3 refuses the file store; its default artifact root is ./mlruns, i.e. tmp_path (cwd)
    monkeypatch.setenv("MLFLOW__TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("TRAINING__EXPERIMENTS", json.dumps(EXPERIMENTS))
    monkeypatch.setenv("TRAINING__EPOCHS", "2")
    monkeypatch.setenv("TRAINING__EXPORT_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()
    yield MlflowClient(tracking_uri=get_settings().mlflow.tracking_uri)
    get_settings.cache_clear()


def _runs(client: MlflowClient):
    experiment = client.get_experiment_by_name(get_settings().mlflow.experiment_name)
    assert experiment is not None
    return client.search_runs([experiment.experiment_id])


def test_every_experiment_is_a_run_tied_to_the_data_version(tracked: MlflowClient):
    results = experiments.run_experiments(get_settings())

    runs = _runs(tracked)
    assert {r.info.run_name for r in runs} == {e["name"] for e in EXPERIMENTS}
    assert len(results) == len(EXPERIMENTS)
    for run in runs:
        assert run.info.status == "FINISHED"
        assert run.data.params["data_version"] == DATA_VERSION
        assert run.data.tags["data.version_hash"] == DATA_VERSION
        assert run.data.params["base_model_revision"] == get_settings().model.revision
        assert run.data.params["seed"] == "42"
        assert 0 <= run.data.metrics[BEST_METRIC] <= 1
        assert "eval_macro_f1" in run.data.metrics
        assert "train_loss" in run.data.metrics
        assert "train_seconds" in run.data.metrics
        assert run.data.tags["model_uri"]
    trainable = {r.info.run_name: int(r.data.params["trainable_params"]) for r in runs}
    assert trainable["head"] < trainable["partial"] < trainable["full"]


def test_artifacts_include_the_reports_and_the_model(tracked: MlflowClient):
    experiments.run_experiments(get_settings(), ["head"])

    (run,) = _runs(tracked)
    names = {a.path for a in tracked.list_artifacts(run.info.run_id)}
    assert {"label_map.json", "val_per_class_report.csv"} <= names
    # MLflow 3 keeps the model as a logged model, found through the tag we set
    logged: dict = mlflow_transformers.load_model(  # pyright: ignore[reportAssignmentType]
        run.data.tags["model_uri"], return_type="components"
    )
    assert isinstance(logged["model"], DistilBertForSequenceClassification)


def test_unknown_experiment_name_is_rejected(tracked: MlflowClient):
    with pytest.raises(TrainingError, match="Unknown experiment"):
        experiments.run_experiments(get_settings(), ["nope"])


def test_promote_registers_the_best_run_and_exports_a_loadable_model(
    tracked: MlflowClient, tmp_path: Path
):
    experiments.run_experiments(get_settings())
    best_f1 = max(r.data.metrics[BEST_METRIC] for r in _runs(tracked))

    promotion = promote(get_settings())

    assert promotion.val_macro_f1 == pytest.approx(best_f1)
    name = get_settings().mlflow.registered_model_name
    version = tracked.get_model_version_by_alias(name, "champion")
    assert str(version.version) == promotion.version
    assert version.tags["data.version_hash"] == DATA_VERSION
    assert "test_macro_f1" in version.tags
    assert tracked.get_run(promotion.run_id).data.metrics["test_macro_f1"] >= 0

    exported = tmp_path / "models" / name / promotion.version
    assert promotion.export_path == exported
    manifest = json.loads((exported / MANIFEST_NAME).read_text())
    assert manifest["data_version"] == DATA_VERSION
    assert manifest["intent_names"] == INTENT_NAMES
    assert "alias" not in manifest  # a snapshot must not claim a state that changes later
    Manifest.model_validate(manifest)  # what promote writes is exactly what the API accepts
    reloaded = DistilBertForSequenceClassification.from_pretrained(exported)
    assert reloaded.config.num_labels == len(INTENT_NAMES)  # pyright: ignore[reportAttributeAccessIssue]


def test_promote_without_runs_is_a_clear_error(tracked: MlflowClient):
    mlflow.set_tracking_uri(get_settings().mlflow.tracking_uri)
    mlflow.set_experiment(get_settings().mlflow.experiment_name)
    with pytest.raises(TrainingError, match="No finished run"):
        promote(get_settings())


def test_main_exit_codes(tracked: MlflowClient, restore_root_logger: None):
    assert train_main.main(["run", "--experiment", "head"]) == 0
    assert train_main.main(["run", "--experiment", "nope"]) == 1


def test_all_runs_the_experiments_then_promotes(tracked: MlflowClient, restore_root_logger: None):
    assert train_main.main(["all"]) == 0

    name = get_settings().mlflow.registered_model_name
    assert tracked.get_model_version_by_alias(name, "champion").version
    assert len(_runs(tracked)) == len(EXPERIMENTS)


@pytest.fixture
def keep_caplog(monkeypatch: pytest.MonkeyPatch) -> None:
    # configure_logging(force=True) would replace the root handlers, caplog's included
    monkeypatch.setattr(train_main, "configure_logging", lambda _: None)


def test_expected_failures_are_one_logged_line_without_a_traceback(
    tracked: MlflowClient, keep_caplog: None, caplog: pytest.LogCaptureFixture
):
    # nothing has been trained yet, so there is no run to promote
    mlflow.set_tracking_uri(get_settings().mlflow.tracking_uri)
    mlflow.set_experiment(get_settings().mlflow.experiment_name)

    assert train_main.main(["promote"]) == 1

    (record,) = [r for r in caplog.records if r.name == train_main.__name__]
    assert "No finished run" in record.getMessage()
    assert record.exc_info is None


def test_unexpected_failures_keep_their_traceback(
    tracked: MlflowClient,
    keep_caplog: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    def boom(*_: object) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(train_main, "run_experiments", boom)

    assert train_main.main(["run"]) == 1

    assert any(r.exc_info and "disk on fire" in str(r.exc_info[1]) for r in caplog.records)


def test_metrics_callback_logs_numbers_only_and_names_the_loss_train_loss(
    tracked: MlflowClient, tmp_path: Path
):
    mlflow.set_tracking_uri(get_settings().mlflow.tracking_uri)
    mlflow.set_experiment(get_settings().mlflow.experiment_name)
    callback = MlflowMetricsCallback()

    with mlflow.start_run() as run:
        callback.on_log(
            TrainingArguments(output_dir=str(tmp_path)),
            TrainerState(global_step=7),
            TrainerControl(),
            logs={"loss": 1.5, "grad_norm": 0.25, "note": "not a number"},
        )

    history = tracked.get_metric_history(run.info.run_id, "train_loss")
    assert [(m.step, m.value) for m in history] == [(7, 1.5)]
    assert tracked.get_run(run.info.run_id).data.metrics.keys() == {"train_loss", "grad_norm"}


def test_the_alias_does_not_move_when_the_export_fails(tracked: MlflowClient, tmp_path: Path):
    experiments.run_experiments(get_settings())
    name = get_settings().mlflow.registered_model_name
    stale = tmp_path / "models" / name / "1"  # the directory the first promotion would write
    stale.mkdir(parents=True)

    with pytest.raises(TrainingError, match="already exists"):
        promote(get_settings())

    # the version exists in the registry, but nothing advertises it as the champion
    assert [v.version for v in tracked.search_model_versions(f"name='{name}'")] == [1]
    with pytest.raises(mlflow.MlflowException):
        tracked.get_model_version_by_alias(name, "champion")
    assert list(stale.iterdir()) == []  # untouched
