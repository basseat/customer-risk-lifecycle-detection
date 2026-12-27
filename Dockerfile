# Dockerfile for the CRL scoring service.
# Slim base, cached dep install, non-root user for runtime.
FROM python:3.12-slim AS base

# System deps CatBoost needs at runtime (libgomp for OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install serving deps only — training deps (sklearn, matplotlib) stay out
# so the runtime image is smaller and has less attack surface.
COPY requirements-serving.txt /tmp/requirements-serving.txt
RUN pip install --no-cache-dir -r /tmp/requirements-serving.txt

# Non-root user
RUN useradd --create-home --shell /bin/bash crl
WORKDIR /app

# Copy application code and model artifact
COPY --chown=crl:crl serving ./serving
COPY --chown=crl:crl artifacts ./artifacts

USER crl

ENV CRL_ARTIFACT_DIR=/app/artifacts \
    LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# --workers 1 for now; scale horizontally in orchestration rather than
# in-process. Model artifact is small (50KB), so per-worker memory is
# cheap.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
