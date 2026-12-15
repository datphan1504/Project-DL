"""APP-05 checks of the container, compose stack and Space bundle."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from app import healthcheck
from app.registry import ROOT
from scripts.deploy_hf_space import build_bundle


def test_health_url_follows_service_and_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe targets the endpoint of whichever service the container runs."""
    monkeypatch.delenv("CXR_SERVICE", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    assert healthcheck.health_url() == "http://127.0.0.1:8000/health"
    monkeypatch.setenv("CXR_SERVICE", "web")
    assert healthcheck.health_url() == "http://127.0.0.1:8501/_stcore/health"
    monkeypatch.setenv("PORT", "7860")
    assert healthcheck.health_url() == "http://127.0.0.1:7860/_stcore/health"
    with pytest.raises(ValueError):
        healthcheck.health_url("worker")


@pytest.mark.parametrize(("status", "expected"), [(200, 0), (503, 1)])
def test_healthcheck_exit_code(status: int, expected: int) -> None:
    """Exit 0 only on HTTP 200."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/health"
        assert healthcheck.main(url) == expected
    finally:
        server.shutdown()
        server.server_close()


def test_healthcheck_unreachable() -> None:
    """A closed port is unhealthy, not a crash."""
    assert healthcheck.main("http://127.0.0.1:9/health", timeout=1) == 1


def test_dockerfile_is_slim_cpu_and_non_root() -> None:
    """CPU wheels, a non-root user and a HEALTHCHECK."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in text
    assert "download.pytorch.org/whl/cpu" in text
    assert "USER app" in text
    assert "HEALTHCHECK" in text and "app.healthcheck" in text
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ignore[1] == "*"  # allow-list: deny everything first
    assert "**/*.pth" in ignore and "**/*.jsonl" in ignore


def test_compose_runs_api_and_web_with_shared_log() -> None:
    """Web calls the API and reads the telemetry the API writes."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    api, web = compose["services"]["api"], compose["services"]["web"]
    assert api["environment"]["CXR_SERVICE"] == "api"
    assert web["environment"]["CXR_SERVICE"] == "web"
    assert web["environment"]["API_URL"] == "http://api:8000"
    assert web["depends_on"]["api"]["condition"] == "service_healthy"
    log = "telemetry:/app/outputs/logs"
    assert log in api["volumes"] and f"{log}:ro" in web["volumes"]


def test_space_bundle(tmp_path: Path) -> None:
    """The Space gets the runtime code, its card and the web service on 7860."""
    written = {path.as_posix() for path in build_bundle(tmp_path, commit="abc1234")}
    assert {"README.md", "Dockerfile", "app/streamlit_app.py"} <= written
    assert "artifacts/final/monitoring/drift_reference.json" in written
    assert not any(name.startswith(("tests/", "notebooks/")) for name in written)
    assert not any(name.endswith((".pth", ".jsonl")) for name in written)
    card = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in card and "app_port: 7860" in card
    dockerfile = (tmp_path / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.rstrip().endswith("ENV CXR_GIT_COMMIT=abc1234")
    assert "ENV CXR_SERVICE=web PORT=7860" in dockerfile


def pins(path: Path) -> dict[str, str]:
    """Map package name to its ``==`` version in a requirements file."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            found[name.strip().lower()] = version.strip()
    return found


def test_streamlit_cloud_requirements_match_project_pins() -> None:
    """The Cloud runtime installs the same versions as local runs and CI."""
    cloud_file = ROOT / "app/requirements.txt"
    cloud = pins(cloud_file)
    project = {
        **pins(ROOT / "requirements-notebook.txt"),
        **pins(ROOT / "requirements-app.txt"),
    }
    assert cloud and all(project[name] == cloud[name] for name in cloud)
    assert {"streamlit", "fastapi", "numpy", "scipy"} <= set(cloud)
    text = cloud_file.read_text(encoding="utf-8")
    assert "torch-2.6.0%2Bcpu-cp312" in text
    assert "torchvision-0.21.0%2Bcpu-cp312" in text
