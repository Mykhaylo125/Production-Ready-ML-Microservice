"""Typed application configuration.

Non-secret settings live in YAML (configs/default.yaml + configs/<APP_ENV>.yaml, deep-merged).
Precedence, highest first: environment variables > .env > YAML. Values exist only in YAML (no
duplicated defaults in code), so a missing key fails at startup. Everything else in the codebase
calls get_settings() instead of reading os.environ.
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

logger = logging.getLogger(__name__)

AppEnv = Literal["dev", "prod"]


class ConfigError(Exception):
    """Configuration is missing or invalid; raised at startup so the app fails fast."""


class _Section(BaseModel):
    # forbid: a typo or a secret pasted into YAML fails startup instead of being ignored
    model_config = ConfigDict(extra="forbid")


class ApiSettings(_Section):
    host: str
    port: int = Field(ge=1, le=65535)


class ModelSettings(_Section):
    name: str


class LoggingSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    format: Literal["text", "json"]


class DatabaseSettings(_Section):
    path: Path


class MlflowSettings(_Section):
    tracking_uri: str
    experiment_name: str


class _Bootstrap(BaseSettings):
    """Reads only what decides which YAML files to load (APP_ENV, CONFIG_DIR)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: AppEnv = "dev"
    config_dir: Path = Path("configs")


class Settings(BaseSettings):
    # top-level extra is "ignore" because .env may hold unrelated variables; unknown top-level
    # YAML keys are rejected explicitly in settings_customise_sources instead
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__", extra="ignore")

    app_env: AppEnv = "dev"
    api: ApiSettings
    model: ModelSettings
    logging: LoggingSettings
    database: DatabaseSettings
    mlflow: MlflowSettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        boot = _Bootstrap()
        files = [boot.config_dir / "default.yaml", boot.config_dir / f"{boot.app_env}.yaml"]
        # the YAML source silently skips missing files, so check explicitly
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ConfigError(f"Missing config file(s): {', '.join(missing)}")

        yaml_source = YamlConfigSettingsSource(settings_cls, yaml_file=files, deep_merge=True)
        unknown = sorted(set(yaml_source.yaml_data) - set(settings_cls.model_fields))
        if unknown:
            raise ConfigError(f"Unknown top-level key(s) in {[str(f) for f in files]}: {unknown}")

        logger.info("Loading config profile=%s files=%s", boot.app_env, [str(f) for f in files])
        # order = priority, highest first
        return init_settings, env_settings, dotenv_settings, yaml_source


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
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML config: {exc}") from exc
