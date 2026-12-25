# ============================================================================
# Backend Application Dockerfile (NVIDIA PyTorch Base) — GPU tier
# Plan refs: A9.3, AM-08. Target: builds from the repo-root context.
#
# NOTE (A9.3): nvcr.io/nvidia/pytorch:24.02-py3 is an ageing base. It ships
# its own CUDA toolkit and PyTorch, while docker/backend/requirements.txt
# targets a newer CUDA-13 stack (torch>=2.12). Installing that file here
# pulls torch wheels with their own bundled CUDA runtime, so the wheel-
# level CUDA support of this NGC base is partially overridden — expect a
# multi-GB layer and review the base-image choice (or pin the requirements
# to the base's torch) before treating this as the GPU tier of record.
# Pin by digest once the base is chosen (E5).
# ============================================================================

FROM nvcr.io/nvidia/pytorch:24.02-py3

WORKDIR /app

# Create an unprivileged user matching the UID/GID used by the --chown
# flags below (previously 1000:100 was referenced but no such user existed
# and the image ran as root).
RUN groupadd -g 1000 appgroup && \
    useradd -u 1000 -g appgroup -d /app -s /sbin/nologin appuser && \
    chown -R 1000:100 /app

# Install ONLY Python dependencies from the requirements file that exists
# in the repo (the former COPY ../../requirements-lock.txt escaped the
# build context and referenced a file that is not committed — A1.3 has
# not landed; if a lockfile is added later, switch to pip's lockfile
# install and drop this comment).
COPY docker/backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code (audio_utils.py already arrives inside
# interactive_app/; the previous hoisted copy to /app/ was a duplicate).
COPY --chown=1000:100 interactive_app/ ./interactive_app/
COPY --chown=1000:100 pipeline/ ./pipeline/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 1000:100

EXPOSE 5000

# Contract is plain HTTP on 5000 inside the compose network; TLS terminates
# at the gateway (A9.5). python is used instead of curl to avoid assuming
# curl is present in the NGC base.
# Healthcheck follows the FLASK_PORT contract rather than a literal 5000.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('FLASK_PORT', '5000'), timeout=5)" || exit 1

# FLASK_PORT is the single contract source (A9.5/AM-05). Exec-form sh -c
# so ${FLASK_PORT:-5000} expands at container start from the runtime
# environment, not at build time.
CMD ["sh", "-c", "exec python -m flask run --host=0.0.0.0 --port=\"${FLASK_PORT:-5000}\""]
