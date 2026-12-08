"""Guards for the container setup. They read the files only (no Docker needed) and pin the rules
that were found the hard way: the ordering proofs in the README are manual, these keep the
cause of each one from being edited away unnoticed."""

import re
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

from ml_service.config import PROJECT_ROOT, get_settings

COMPOSE = yaml.safe_load((PROJECT_ROOT / "docker-compose.yaml").read_text(encoding="utf-8"))
SERVICES: dict[str, dict] = COMPOSE["services"]
DOCKERFILES = sorted(PROJECT_ROOT.glob("docker/Dockerfile.*"))
DOCKERFILE_IDS = [path.relative_to(PROJECT_ROOT).as_posix() for path in DOCKERFILES]


def _lines(dockerfile: Path) -> list[str]:
    stripped = (line.strip() for line in dockerfile.read_text(encoding="utf-8").splitlines())
    return [line for line in stripped if line and not line.startswith("#")]


def _seconds(value: str) -> int:
    return int(value.removesuffix("s"))


def test_every_dockerfile_belongs_to_exactly_one_service_image():
    used = sorted(
        service["build"]["dockerfile"] for service in SERVICES.values() if "build" in service
    )
    # api and api-full share one image definition, so docker/Dockerfile.serve is listed twice
    assert sorted(set(used)) == DOCKERFILE_IDS
    assert used.count("docker/Dockerfile.serve") == 2


def test_train_waits_for_etl_to_exit_and_for_mlflow_to_be_healthy():
    depends_on = SERVICES["train"]["depends_on"]
    assert depends_on["etl"]["condition"] == "service_completed_successfully"
    assert depends_on["mlflow"]["condition"] == "service_healthy"
    # service_healthy is only satisfiable when the awaited service defines a healthcheck
    assert "healthcheck" in SERVICES["mlflow"]


def test_full_run_api_has_a_hard_dependency_on_successful_training():
    dependency = SERVICES["api-full"]["depends_on"]["train"]
    assert dependency["condition"] == "service_completed_successfully"
    # required: false tolerates a failed dependency, so the API would start after a failed training
    assert dependency.get("required", True) is True


def test_serve_only_api_depends_on_nothing():
    # any dependency here would make "docker compose up api" start (and rerun) etl or train
    assert "depends_on" not in SERVICES["api"]


def test_api_services_differ_only_in_profile_and_dependency():
    serve_only, full = dict(SERVICES["api"]), dict(SERVICES["api-full"])
    for service in (serve_only, full):
        service.pop("profiles")
        service.pop("depends_on", None)
    assert serve_only == full


def test_profiles_select_the_three_workflows():
    members = {
        profile: {name for name, service in SERVICES.items() if profile in service["profiles"]}
        for profile in ("full", "pipeline", "serve")
    }
    assert members == {
        "full": {"mlflow", "etl", "train", "api-full"},
        "pipeline": {"mlflow", "etl", "train"},
        "serve": {"api"},
    }


def test_batch_jobs_do_not_restart_and_long_running_services_are_probed():
    for job in ("etl", "train"):
        assert "restart" not in SERVICES[job]  # a job that exits 0 must stay exited
    for service in ("mlflow", "api", "api-full"):
        assert "healthcheck" in SERVICES[service]
    # healthy must mean "model loaded and taking traffic", not just "process is up"
    assert "/ready" in " ".join(SERVICES["api"]["healthcheck"]["test"])


@pytest.mark.parametrize("name", ["api", "api-full"])
def test_serving_mounts_the_model_store_read_only(name: str):
    assert "model-store:/models:ro" in SERVICES[name]["volumes"]


def test_stop_grace_period_covers_the_shutdown_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # otherwise Docker SIGKILLs the process while it drains (see the comment in docker-compose.yaml)
    monkeypatch.chdir(tmp_path)  # never read a developer's real .env
    monkeypatch.delenv("CONFIG_DIR", raising=False)
    monkeypatch.setenv("APP_ENV", "prod")
    get_settings.cache_clear()
    try:
        api = get_settings().api
    finally:
        get_settings.cache_clear()
    budget = api.shutdown_drain_seconds + api.shutdown_timeout_seconds
    for name in ("api", "api-full"):
        assert _seconds(SERVICES[name]["stop_grace_period"]) > budget


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=DOCKERFILE_IDS)
def test_dockerfile_is_multi_stage_and_final_stage_is_not_root(dockerfile: Path):
    lines = _lines(dockerfile)
    from_indexes = [i for i, line in enumerate(lines) if line.startswith("FROM ")]
    assert len(from_indexes) >= 2, "expected a builder stage and a runtime stage"
    users = [line.split()[1] for line in lines[from_indexes[-1] :] if line.startswith("USER ")]
    assert users, "the runtime stage never sets USER"
    assert users[-1] not in {"root", "0"}


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=DOCKERFILE_IDS)
def test_dockerfile_installs_dependencies_before_copying_source(dockerfile: Path):
    lines = _lines(dockerfile)
    copies_source = [i for i, line in enumerate(lines) if line.startswith("COPY src")]
    if not copies_source:
        pytest.skip("this image installs only third-party dependencies")
    first_install = next(i for i, line in enumerate(lines) if "uv sync" in line)
    assert first_install < copies_source[0], "a code change would reinstall every dependency"


def test_all_images_share_one_python_base_and_one_uv_version():
    text = "\n".join(path.read_text(encoding="utf-8") for path in DOCKERFILES)
    bases = set(re.findall(r"^FROM (\S+)", text, flags=re.MULTILINE))
    uv_images = set(re.findall(r"--from=(ghcr\.io/astral-sh/uv:\S+)", text))
    assert len(bases) == 1, f"python base images drifted apart: {bases}"
    assert len(uv_images) == 1, f"uv versions drifted apart: {uv_images}"


def test_dockerignore_keeps_secrets_and_history_out_of_the_build_context():
    lines = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    # fnmatch covers plain names and globs like ".env*"; negation ("!") lines are not modelled
    patterns = [line.rstrip("/") for line in lines if line and line[0] not in "#!"]
    for path in (".env", ".git"):
        assert any(fnmatch(path, pattern) for pattern in patterns), (
            f"{path} would be sent to Docker"
        )
