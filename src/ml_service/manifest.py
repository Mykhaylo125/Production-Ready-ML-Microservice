"""The contract between `promote` (writes it) and the API (reads it): what an exported model is."""

from pydantic import BaseModel, ConfigDict

MANIFEST_NAME = "manifest.json"


class ModelLineage(BaseModel):
    """Where an exported model came from; this is what proves which weights are being served."""

    registered_model: str
    version: str
    run_id: str
    run_name: str | None  # MLflow allows unnamed runs
    data_version: str
    base_model: str
    base_model_revision: str
    val_macro_f1: float
    test_metrics: dict[str, float]


class Manifest(ModelLineage):
    # extra keys are tolerated so an older or newer export still loads
    model_config = ConfigDict(extra="ignore")

    # position = the model's output index
    intent_names: list[str]
