from pathlib import Path

import pytest

from ml_service.config import ConfigError, get_settings


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # run from an empty dir so a developer's real .env is never read, and start from a clean env
    monkeypatch.chdir(tmp_path)
    for var in ("APP_ENV", "CONFIG_DIR", "API__PORT"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def config_dir(tmp_path: Path, repo_configs: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # copy of the real configs that tests can break on purpose
    target = tmp_path / "configs"
    target.mkdir()
    for f in repo_configs.glob("*.yaml"):
        (target / f.name).write_text(f.read_text())
    monkeypatch.setenv("CONFIG_DIR", str(target))
    return target


def test_dev_and_prod_profiles_differ(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("APP_ENV", "dev")
    dev = get_settings()
    get_settings.cache_clear()
    monkeypatch.setenv("APP_ENV", "prod")
    prod = get_settings()

    assert dev.logging.level == "DEBUG"
    assert prod.logging.level == "INFO"
    assert prod.logging.format == "json"
    assert prod.api.host == "0.0.0.0"  # noqa: S104
    # overlay merges into default.yaml instead of replacing the whole section
    assert prod.api.port == dev.api.port == 8000


def test_env_var_overrides_yaml(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("API__PORT", "9000")
    assert get_settings().api.port == 9000


def test_unknown_profile_fails(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(ConfigError, match="app_env"):
        get_settings()


def test_missing_profile_file_fails(config_dir: Path):
    (config_dir / "dev.yaml").unlink()
    with pytest.raises(ConfigError, match=r"Missing config file.*dev\.yaml"):
        get_settings()


def test_wrong_type_names_the_field(config_dir: Path):
    (config_dir / "dev.yaml").write_text("api:\n  port: abc\n")
    with pytest.raises(ConfigError, match=r"api\.port"):
        get_settings()


def test_secret_like_key_in_yaml_is_rejected(config_dir: Path):
    (config_dir / "dev.yaml").write_text("api:\n  api_key: hunter2\n")
    with pytest.raises(ConfigError, match="api_key"):
        get_settings()


def test_unknown_top_level_key_is_rejected(config_dir: Path):
    (config_dir / "dev.yaml").write_text("loging:\n  level: DEBUG\n")
    with pytest.raises(ConfigError, match="loging"):
        get_settings()


def test_malformed_yaml_fails(config_dir: Path):
    (config_dir / "dev.yaml").write_text("api: [unclosed\n")
    with pytest.raises(ConfigError, match="Malformed YAML"):
        get_settings()
