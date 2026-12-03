import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml_service.config import EtlSettings
from ml_service.etl import extract
from ml_service.etl.errors import EtlError

SETTINGS = EtlSettings(
    dataset_name="owner/data", dataset_revision="abc1234", val_fraction=0.2, seed=1
)


def _write_parquet(path: Path, texts: list, labels: list[int], names: list[str] | None) -> None:
    metadata = None
    if names is not None:
        # the same shape the datasets library writes into the parquet footer
        info = {"info": {"features": {"label": {"names": names}}}}
        metadata = {b"huggingface": json.dumps(info).encode()}
    table = pa.table({"text": pa.array(texts, pa.string()), "label": pa.array(labels, pa.int64())})
    pq.write_table(table.replace_schema_metadata(metadata), path)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Stands in for hf_hub_download: serves local files and records how it was called."""
    calls: list[dict] = []

    def fake_download(**kwargs) -> str:
        calls.append(kwargs)
        return str(tmp_path / Path(kwargs["filename"]).name)

    monkeypatch.setattr(extract, "hf_hub_download", fake_download)
    return calls


def test_extract_reads_rows_and_label_names_at_the_pinned_revision(tmp_path: Path, hub: list):
    names = ["alpha", "beta"]
    _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["a", None], [0, 1], names)
    _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["b"], [1], names)

    raw = extract.extract_dataset(SETTINGS)

    assert raw.label_names == names
    assert raw.train == [("a", 0), ("", 1)]  # a null text becomes "" so the transform counts it
    assert raw.test == [("b", 1)]
    assert {call["revision"] for call in hub} == {"abc1234"}
    assert {call["repo_type"] for call in hub} == {"dataset"}


def test_extract_rejects_train_and_test_with_different_label_names(tmp_path: Path, hub: list):
    _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["a"], [0], ["alpha", "beta"])
    _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["b"], [0], ["alpha", "gamma"])
    with pytest.raises(EtlError, match="disagree on the label names"):
        extract.extract_dataset(SETTINGS)


def test_extract_rejects_label_ids_outside_the_label_list(tmp_path: Path, hub: list):
    names = ["alpha", "beta"]
    _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["a", "b"], [0, 5], names)
    _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["c"], [1], names)
    with pytest.raises(EtlError, match=r"train split has label ids \[5\] outside 0\.\.1"):
        extract.extract_dataset(SETTINGS)


def test_missing_label_metadata_error_names_the_cause(tmp_path: Path, hub: list):
    _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["a"], [0], None)
    with pytest.raises(EtlError, match=r"Cannot read the label names.*KeyError"):
        extract.extract_dataset(SETTINGS)


@pytest.mark.parametrize(
    "metadata",
    [
        {b"huggingface": b"not json"},
        {b"huggingface": json.dumps({"info": {"features": None}}).encode()},
    ],
)
def test_malformed_label_metadata_is_an_etl_error(metadata: dict[bytes, bytes]):
    with pytest.raises(EtlError, match="Cannot read the label names"):
        extract._label_names(metadata)


def test_label_names_must_be_a_list_of_strings():
    info = {"info": {"features": {"label": {"names": {"0": "alpha"}}}}}
    with pytest.raises(EtlError, match="not a list of strings"):
        extract._label_names({b"huggingface": json.dumps(info).encode()})
