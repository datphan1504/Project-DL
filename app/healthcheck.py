"""Container health probe for the API and the web demo.

Used by the Dockerfile ``HEALTHCHECK``. ``$CXR_SERVICE`` selects the service
(``api`` or ``web``) and ``$PORT`` its port, exactly as in
``docker/entrypoint.sh``.

Usage:
    python -m app.healthcheck
"""

from __future__ import annotations

import os
import sys
import urllib.request

PATHS = {"api": "/health", "web": "/_stcore/health"}
DEFAULT_PORTS = {"api": "8000", "web": "8501"}


def health_url(service: str | None = None, port: str | None = None) -> str:
    """Return the local health endpoint of a service.

    Args:
        service: ``api`` or ``web``; defaults to ``$CXR_SERVICE`` or ``api``.
        port: Listening port; defaults to ``$PORT`` or the service default.

    Raises:
        ValueError: Unknown service name.
    """
    service = service or os.environ.get("CXR_SERVICE", "api")
    if service not in PATHS:
        raise ValueError(f"unknown CXR_SERVICE {service!r}; expected api or web")
    port = port or os.environ.get("PORT") or DEFAULT_PORTS[service]
    return f"http://127.0.0.1:{port}{PATHS[service]}"


def main(url: str | None = None, timeout: float = 5.0) -> int:
    """Return 0 when the endpoint answers HTTP 200, else 1."""
    try:
        with urllib.request.urlopen(url or health_url(), timeout=timeout) as reply:
            return 0 if reply.status == 200 else 1
    except (OSError, ValueError) as error:
        print(f"unhealthy: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
