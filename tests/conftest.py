from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_configs() -> Path:
    # single definition of where the real YAML configs live, shared by all tests
    return Path(__file__).resolve().parents[1] / "configs"
