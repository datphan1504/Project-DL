"""Shared pytest configuration."""

import os

import pytest

LOG_ENV = "CXR_TELEMETRY_LOG"  # app.monitoring.LOG_ENV, without importing the app


@pytest.fixture(autouse=True, scope="session")
def telemetry_log(tmp_path_factory: pytest.TempPathFactory):
    """Send inference telemetry of every test to a throwaway file."""
    previous = os.environ.get(LOG_ENV)
    path = tmp_path_factory.mktemp("logs") / "inference_telemetry.jsonl"
    os.environ[LOG_ENV] = str(path)
    yield path
    if previous is None:
        os.environ.pop(LOG_ENV, None)
    else:
        os.environ[LOG_ENV] = previous
