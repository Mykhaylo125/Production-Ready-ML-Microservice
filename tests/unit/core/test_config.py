import logging
from pathlib import Path

import pytest

from ml_service.config import PROJECT_ROOT, ConfigError, get_settings


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # run from an empty dir so a developer's real .env is never read, and start from a clean env
    monkeypatch.chdir(tmp_path)
    for var in ("APP_ENV", "CONFIG_DIR", "API__PORT", "DATABASE__PATH"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_dev_and_prod_profiles_differ(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("APP_ENV", "dev")
    dev = get_settings()
    get_settings.cache_clear()
    monkeypatch.setenv("APP_ENV", "prod")
    prod = get_settings()

    assert (dev.app_env, prod.app_env) == ("dev", "prod")
    assert dev.logging.level == "DEBUG"
    assert prod.logging.level == "INFO"
    assert prod.logging.format == "json"
    assert prod.api.host == "0.0.0.0"  # noqa: S104
    # overlay merges into default.yaml instead of replacing the whole section
    assert prod.api.port == dev.api.port == 8000


def test_defaults_to_dev_profile_and_repo_configs_regardless_of_cwd():
    # isolated_env runs from an empty temp dir with CONFIG_DIR unset: nothing is found via cwd
    settings = get_settings()
    assert settings.app_env == "dev"
    assert settings.logging.level == "DEBUG"
    assert settings.database.path == PROJECT_ROOT / "data" / "app.db"


def test_relative_yaml_db_path_is_anchored_to_project_root(config_dir: Path):
    # config_dir is a copy under tmp_path, yet the path must not follow it or the cwd
    assert get_settings().database.path == PROJECT_ROOT / "data" / "app.db"


def test_absolute_yaml_database_path_is_left_alone(tmp_path: Path, config_dir: Path):
    absolute = tmp_path / "elsewhere" / "x.db"
    (config_dir / "dev.yaml").write_text(f"database:\n  path: {absolute}\n")
    assert get_settings().database.path == absolute


def test_database_path_from_env_is_taken_as_given(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path
):
    # explicit values behave like shell arguments: a relative one stays relative to the cwd
    monkeypatch.setenv("DATABASE__PATH", "other/x.db")
    assert get_settings().database.path == Path("other/x.db")


def test_serving_model_root_is_anchored_to_the_project_root_and_overridable(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path
):
    settings = get_settings()
    assert settings.serving.model_root == PROJECT_ROOT / "models"
    assert settings.serving.model_version == "2"  # an explicit pin, never "latest"

    get_settings.cache_clear()
    monkeypatch.setenv("SERVING__MODEL_ROOT", "/models")
    monkeypatch.setenv("SERVING__MODEL_VERSION", "1")
    overridden = get_settings().serving
    assert (overridden.model_root, overridden.model_version) == (Path("/models"), "1")


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("SERVING__MIN_CONFIDENCE", "1.5"),
        ("SERVING__DEVICE", "cuda"),
        ("SERVING__MAX_PENDING_REQUESTS", "0"),
        ("API__REQUEST_TIMEOUT_SECONDS", "0"),
        ("API__SHUTDOWN_DRAIN_SECONDS", "-1"),
        ("API__MAX_BODY_BYTES", "0"),
    ],
)
def test_invalid_serving_values_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path, variable: str, value: str
):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match=variable.lower().replace("__", ".")):
        get_settings()


def test_settings_are_cached(config_dir: Path):
    assert get_settings() is get_settings()


def test_logs_active_profile(config_dir: Path, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.INFO, logger="ml_service.config"):
        get_settings()
    assert "profile=dev" in caplog.text


def test_env_var_overrides_yaml(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("API__PORT", "9000")
    assert get_settings().api.port == 9000


def test_dotenv_overrides_yaml_and_env_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_dir: Path
):
    (tmp_path / ".env").write_text("API__PORT=9001\n")
    assert get_settings().api.port == 9001

    get_settings.cache_clear()
    monkeypatch.setenv("API__PORT", "9002")
    assert get_settings().api.port == 9002


def test_dotenv_selects_profile_and_ignores_unrelated_variables(tmp_path: Path, config_dir: Path):
    (tmp_path / ".env").write_text("APP_ENV=prod\nSOMETHING_ELSE=1\n")
    assert get_settings().app_env == "prod"


def test_unknown_profile_fails(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(ConfigError, match="app_env"):
        get_settings()


@pytest.mark.parametrize("name", ["default.yaml", "dev.yaml"])
def test_missing_file_names_it(config_dir: Path, name: str):
    (config_dir / name).unlink()
    with pytest.raises(ConfigError, match=rf"Missing config file: .*{name}"):
        get_settings()


@pytest.mark.parametrize(
    ("dev_yaml", "expected"),
    [
        ("api:\n  port: abc\n", r"api\.port"),
        ("api:\n  port: 0\n", r"api\.port"),
        ("api:\n  port: 65536\n", r"api\.port"),
        ("logging:\n  level: LOUD\n", r"logging\.level"),
        ("api:\n  api_key: hunter2\n", "api_key"),  # a secret pasted into YAML
        ("loging:\n  level: DEBUG\n", r"dev\.yaml: unknown top-level key.*loging"),
        ("app_env: prod\n", r"dev\.yaml: unknown top-level key.*app_env"),
        ("api: [unclosed\n", r"Malformed YAML in .*dev\.yaml"),
        ("- a\n- b\n", r"dev\.yaml: top level must be a mapping, got list"),
        ("database:\n  path: [a, b]\n", r"database\.path"),  # not a string: never anchored
        ("training:\n  experiments: []\n", r"training\.experiments"),
        (
            "training:\n  experiments:\n"
            "    - {name: a, strategy: full, learning_rate: 1e-5, imbalance: none}\n"
            "    - {name: a, strategy: head_only, learning_rate: 1e-3, imbalance: none}\n",
            r"experiment names must be unique",
        ),
        (
            "training:\n  experiments:\n"
            "    - {name: a, strategy: everything, learning_rate: 1e-5, imbalance: none}\n",
            r"training\.experiments\.0\.strategy",
        ),
        (
            "training:\n  experiments:\n"
            "    - {name: a, strategy: full, learning_rate: 0, imbalance: none}\n",
            r"training\.experiments\.0\.learning_rate",
        ),
        ("training:\n  warmup_ratio: 1.0\n", r"training\.warmup_ratio"),
    ],
)
def test_invalid_profile_content_fails_clearly(config_dir: Path, dev_yaml: str, expected: str):
    (config_dir / "dev.yaml").write_text(dev_yaml)
    with pytest.raises(ConfigError, match=expected):
        get_settings()


def test_malformed_yaml_error_names_the_real_file_not_a_placeholder(config_dir: Path):
    (config_dir / "dev.yaml").write_text("api: [unclosed\n")
    with pytest.raises(ConfigError) as excinfo:
        get_settings()
    message = str(excinfo.value)
    assert "<unicode string>" not in message
    # the parser's own location marks (line/column) now carry the path too
    assert message.count("dev.yaml") >= 2


def test_non_utf8_file_is_reported_as_config_error(config_dir: Path):
    (config_dir / "dev.yaml").write_bytes(b"logging:\n  level: \xff\xfe\n")
    with pytest.raises(ConfigError, match=r"dev\.yaml is not valid UTF-8"):
        get_settings()


def test_missing_required_key_fails_at_startup(config_dir: Path):
    # values live only in YAML, so dropping one must fail loudly instead of using a hidden default
    (config_dir / "default.yaml").write_text("api:\n  host: 127.0.0.1\n  port: 8000\n")
    with pytest.raises(ConfigError, match=r"mlflow.*Field required"):
        get_settings()


def test_unreadable_file_is_reported_as_read_error(config_dir: Path):
    # a directory where the file should be: exists, but cannot be read (not FileNotFoundError)
    (config_dir / "dev.yaml").unlink()
    (config_dir / "dev.yaml").mkdir()
    with pytest.raises(ConfigError, match=r"Cannot read config file .*dev\.yaml"):
        get_settings()


def test_empty_profile_file_falls_back_to_default(config_dir: Path):
    (config_dir / "dev.yaml").write_text("")
    assert get_settings().logging.level == "INFO"


def test_etl_section_is_loaded_with_a_pinned_revision(config_dir: Path):
    etl = get_settings().etl
    assert etl.dataset_name == "PolyAI/banking77"
    assert len(etl.dataset_revision) == 40  # a full commit SHA, never a moving branch name


@pytest.mark.parametrize("fraction", [0, 1, 1.5])
def test_etl_val_fraction_must_be_strictly_between_0_and_1(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path, fraction: float
):
    monkeypatch.setenv("ETL__VAL_FRACTION", str(fraction))
    with pytest.raises(ConfigError, match=r"etl\.val_fraction"):
        get_settings()


def test_empty_env_value_clears_the_sample_cap(monkeypatch: pytest.MonkeyPatch, config_dir: Path):
    monkeypatch.setenv("TRAINING__MAX_SAMPLES_PER_SPLIT", "250")
    get_settings.cache_clear()
    assert get_settings().training.max_samples_per_split == 250

    monkeypatch.setenv("TRAINING__MAX_SAMPLES_PER_SPLIT", "")
    get_settings.cache_clear()
    assert get_settings().training.max_samples_per_split is None


def test_empty_env_value_for_a_required_field_still_fails(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path
):
    monkeypatch.setenv("API__PORT", "")
    with pytest.raises(ConfigError, match=r"api\.port"):
        get_settings()


def test_relative_export_dir_is_anchored_to_project_root_and_absolute_is_left_alone(
    tmp_path: Path, config_dir: Path
):
    assert get_settings().training.export_dir == PROJECT_ROOT / "models"

    (config_dir / "dev.yaml").write_text(f"training:\n  export_dir: {tmp_path / 'out'}\n")
    get_settings.cache_clear()
    assert get_settings().training.export_dir == tmp_path / "out"
