#!/bin/sh
# Start one service of the demo image: CXR_SERVICE=api (FastAPI) or web (Streamlit).
set -eu

case "${CXR_SERVICE:-api}" in
  api)
    exec uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  web)
    exec streamlit run app/streamlit_app.py \
      --server.address 0.0.0.0 \
      --server.port "${PORT:-8501}" \
      --server.headless true \
      --browser.gatherUsageStats false
    ;;
  *)
    echo "CXR_SERVICE must be api or web, got '${CXR_SERVICE}'" >&2
    exit 64
    ;;
esac
