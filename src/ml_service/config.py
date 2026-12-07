"""Typed application configuration.

Non-secret settings live in YAML (configs/default.yaml + configs/<APP_ENV>.yaml, deep-merged).
Precedence, highest first: environment variables > .env > YAML. Values exist only in YAML (no
duplicated defaults in code), so a missing key fails at startup. Everything else in the codebase
calls get_settings() instead of reading os.environ.

Paths: committed defaults do not depend on the working directory (the default config directory is
<project root>/configs, and a relative database.path written in YAML is anchored to the project
root). Anything set explicitly (CONFIG_DIR, DATABASE__PATH, .env) is relative to the working
directory, like any shell argument. Containers should set absolute values.
"""

from functools import lru_cache, reduce
from logging import getLogger
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# imported as a bare name: Settings has a "logging" field that would shadow the module
logger = getLogger(__name__)

AppEnv = Literal["dev", "prod"]
DEFAULT_APP_ENV: AppEnv = "dev"
ENV_FILE = ".env"
# config.py lives in <root>/src/ml_service/; Docker images set CONFIG_DIR explicitly instead
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


class ConfigError(Exception):
    """Configuration is missing or invalid; raised at startup so the app fails fast."""


class _Section(BaseModel):
    # forbid: a typo or a secret pasted into YAML fails startup instead of being ignored
    model_config = ConfigDict(extra="forbid")


class ApiSettings(_Section):
    host: str
    port: int = Field(ge=1, le=65535)
    # budget for one /predict call, queue wait included; past it the client gets a 504
    request_timeout_seconds: float = Field(gt=0)
    # uvicorn waits this long for in-flight requests after SIGTERM, then cancels them
    shutdown_timeout_seconds: int = Field(ge=1)
    # after SIGTERM /ready answers 503 for this long while the socket stays open, so a load
    # balancer can stop routing here before connections start being refused (0 = no drain)
    shutdown_drain_seconds: int = Field(ge=0)
    # requests whose Content-Length exceeds this are refused before the body is read
    max_body_bytes: int = Field(ge=1)


class ModelSettings(_Section):
    # Hugging Face id of the base model, pinned by commit SHA like the dataset
    name: str
    revision: str = Field(min_length=7)


DevicePreference = Literal["auto", "cpu", "mps"]


class ServingSettings(_Section):
    # exported models live in <model_root>/<mlflow.registered_model_name>/<model_version>/
    model_root: Path
    # an exact version, never "latest": what the service answers with must be reproducible
    model_version: str = Field(min_length=1)
    device: DevicePreference
    # softmax confidence below this is answered as "unknown" (the model is closed-set)
    min_confidence: float = Field(ge=0, le=1)
    # requests allowed to wait for the single inference worker; more are rejected with a 503
    max_pending_requests: int = Field(ge=1)
    max_text_chars: int = Field(ge=1)
    # raw user text is a privacy concern: the predictions table keeps only this many characters
    stored_text_max_chars: int = Field(ge=0)


class LoggingSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    format: Literal["text", "json"]


class DatabaseSettings(_Section):
    path: Path


class MlflowSettings(_Section):
    tracking_uri: str
    experiment_name: str
    registered_model_name: str


class EtlSettings(_Section):
    dataset_name: str
    # a commit SHA, not a branch: the same config always downloads the same bytes
    dataset_revision: str = Field(min_length=7)
    val_fraction: float = Field(gt=0, lt=1)
    seed: int


TrainStrategy = Literal["head_only", "partial", "full"]
ImbalanceMethod = Literal["none", "weighted_ce"]


class ExperimentSettings(_Section):
    """What differs between runs; everything shared lives in TrainingSettings."""

    name: str
    strategy: TrainStrategy
    learning_rate: float = Field(gt=0)
    imbalance: ImbalanceMethod


class TrainingSettings(_Section):
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    max_grad_norm: float = Field(gt=0)
    seed: int
    # null = every row; a small value caps train, val and test alike for quick CPU/container runs
    max_samples_per_split: int | None = Field(gt=0)
    # null = the dataset version ETL loaded most recently
    dataset_version: str | None
    # where promote writes the deployable model (the artifact serving loads)
    export_dir: Path
    experiments: list[ExperimentSettings] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_experiment_names(self) -> Self:
        names = [e.name for e in self.experiments]
        if len(set(names)) != len(names):
            raise ValueError(f"experiment names must be unique, got {names}")
        return self


class _Bootstrap(BaseSettings):
    """Reads only what decides which YAML files to load (APP_ENV, CONFIG_DIR)."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    app_env: AppEnv = DEFAULT_APP_ENV
    config_dir: Path = DEFAULT_CONFIG_DIR


class Settings(BaseSettings):
    # top-level extra is "ignore" because .env may hold unrelated variables; unknown top-level
    # YAML keys are rejected explicitly in settings_customise_sources instead
    # an empty value means None ("TRAINING__MAX_SAMPLES_PER_SPLIT=" removes the sample cap);
    # on a field that is not nullable it fails validation instead of passing "" through
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_nested_delimiter="__", env_parse_none_str="", extra="ignore"
    )

    app_env: AppEnv = DEFAULT_APP_ENV
    api: ApiSettings
    model: ModelSettings
    serving: ServingSettings
    logging: LoggingSettings
    database: DatabaseSettings
    mlflow: MlflowSettings
    etl: EtlSettings
    training: TrainingSettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # app_env picks the file, so it is not a YAML key
        allowed_keys = set(settings_cls.model_fields) - {"app_env"}
        yaml_data = _load_profile(_Bootstrap(), allowed_keys)
        yaml_source = InitSettingsSource(settings_cls, init_kwargs=yaml_data)
        # order = priority, highest first
        return init_settings, env_settings, dotenv_settings, yaml_source


def _load_profile(boot: _Bootstrap, allowed_keys: set[str]) -> dict[str, Any]:
    """default.yaml with the active profile's file merged on top, as one validated mapping."""
    files = [boot.config_dir / "default.yaml", boot.config_dir / f"{boot.app_env}.yaml"]
    # logged before reading, so a failing file still shows which profile and files were intended
    logger.info("Loading config profile=%s files=%s", boot.app_env, [str(f) for f in files])
    merged = reduce(_deep_merge, (_read_yaml(f, allowed_keys) for f in files))
    return _anchor_paths(merged)


def _read_yaml(path: Path, allowed_keys: set[str]) -> dict[str, Any]:
    """Read one config file, raising ConfigError that names the file for every failure mode."""
    try:
        # a file object, not a string: PyYAML then names the real path in its error marks
        # instead of "<unicode string>"
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"Missing config file: {path}") from exc
    except UnicodeDecodeError as exc:
        # a ValueError, not an OSError, so it needs its own clause to still name the file
        raise ConfigError(f"Config file {path} is not valid UTF-8: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - allowed_keys)
    if unknown:
        raise ConfigError(
            f"{path}: unknown top-level key(s) {unknown}, allowed: {sorted(allowed_keys)}"
        )
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge override into base, recursing into nested mappings; override wins on conflicts."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# YAML path settings that are anchored to the project root: (section, key)
_PATH_KEYS = (("database", "path"), ("training", "export_dir"), ("serving", "model_root"))


def _anchor_paths(data: dict[str, Any]) -> dict[str, Any]:
    """Make relative path settings from YAML relative to the project root, not the cwd."""
    anchored = dict(data)
    for section, key in _PATH_KEYS:
        values = anchored.get(section)
        # non-string values are left for pydantic to reject with a field-level message
        if isinstance(values, dict) and isinstance(values.get(key), str):
            anchored[section] = {**values, key: str(PROJECT_ROOT / values[key])}
    return anchored


def _format_errors(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())


@lru_cache
def get_settings() -> Settings:
    """Load and validate settings once; raise ConfigError with a readable message on failure."""
    try:
        # required fields are filled by the sources above, which pyright cannot see
        return Settings()  # pyright: ignore[reportCallIssue]
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration: {_format_errors(exc)}") from exc
