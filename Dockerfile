# ============================================================================
# Dialogue Anonymizer Backend Dockerfile (CPU/slim tier)
# Uses Docker-specific requirements for build compatibility
# Plan refs: A9.4, AM-06. Proxy arguments are build-time only — they are
# NOT baked into the image, so runtime egress (including external LLM
# calls) is never forced through a possibly-dead cluster proxy (F3).
# ============================================================================

# Build arguments for optional features
ARG BUILD_WEB=true
ARG DOWNLOAD_MODELS=false

FROM python:3.12-slim-bookworm

# Proxy configuration — ARG (not ENV): visible to the RUN commands below
# during the build, not persisted in the runtime image. Pass empty values
# (the compose defaults) to clear any inherited proxy for later stages.
ARG HTTP_PROXY=""
ARG HTTPS_PROXY=""
ARG NO_PROXY=""
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl wget git ca-certificates ffmpeg \
    libgomp1 libsm6 libxext6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r appgroup && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

WORKDIR /app

# Copy Docker-specific requirements files (NOT root requirements.txt)
COPY docker/requirements.docker.txt ./requirements.txt
COPY docker/requirements-web.docker.txt ./requirements-web.txt

# Install core ML dependencies (always required)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Conditionally install web dependencies
ARG BUILD_WEB
RUN if [ "$BUILD_WEB" = "true" ]; then \
      pip install --no-cache-dir -r requirements-web.txt; \
    fi

# Copy application code (audio_utils.py already arrives inside
# interactive_app/; the previous hoisted copy to /app/ was a duplicate).
COPY --chown=appuser:appgroup interactive_app/ ./interactive_app/
COPY --chown=appuser:appgroup pipeline/ ./pipeline/

# Copy scripts from docker/scripts/
COPY --chown=appuser:appgroup docker/scripts/ ./scripts/

# Create model directory with proper permissions
RUN mkdir -p /app/pipeline/model && chown -R appuser:appgroup /app/pipeline/model

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

ENTRYPOINT ["bash", "/app/scripts/entrypoint.sh"]
# No --port here: entrypoint.sh exports FLASK_RUN_PORT from FLASK_PORT
# (A9.5/AM-05), which `flask run` reads. A hardcoded --port would override it.
CMD ["python", "-m", "flask", "run", "--host=0.0.0.0"]
