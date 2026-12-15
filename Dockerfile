# CPU-only image for the chest X-ray demo: FastAPI (CXR_SERVICE=api, default)
# or Streamlit (CXR_SERVICE=web). Checkpoints are not baked in; mount them at
# /models and set CXR_INFERENCE_MODE=live_ensemble, otherwise the frozen
# showcase is served.
FROM python:3.12-slim

ARG GIT_COMMIT=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CXR_SERVICE=api \
    CXR_INFERENCE_MODE=auto \
    CXR_MODEL_DIR=/models \
    CXR_GIT_COMMIT=${GIT_COMMIT}

WORKDIR /app

# CPU PyTorch wheels only (no CUDA libraries), then the pinned runtime stack.
COPY requirements-notebook.txt requirements-app.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 torchvision==0.21.0 \
    && pip install -r requirements-notebook.txt -r requirements-app.txt

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models /app/outputs/logs \
    && chown -R app:app /app/outputs /models

COPY --chown=app:app src ./src
COPY --chown=app:app app ./app
COPY --chown=app:app artifacts/final ./artifacts/final
COPY --chown=app:app docker/entrypoint.sh ./docker/entrypoint.sh
RUN chmod 0755 docker/entrypoint.sh

USER app
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-m", "app.healthcheck"]

ENTRYPOINT ["./docker/entrypoint.sh"]
