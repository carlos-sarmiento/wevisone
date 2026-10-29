FROM ghcr.io/astral-sh/uv:0.8 AS uv

FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# gcc and libc headers: Triton compiles its small CUDA launcher stubs at
# runtime. git: uv fetches the pinned upstream WeVisOne-VL commit.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends gcc libc6-dev git tini \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app /models /cache \
    && chmod 0777 /models /cache

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN umask 022 && uv sync --frozen --no-dev --group runtime --no-cache

COPY wevisone_service ./wevisone_service
COPY smoke_test.py ./
RUN chmod -R a+rX /app

# Every writable path lives under the /models and /cache mounts, so the image
# runs read-only as any uid:gid the deployer chooses.
# getpass.getuser() (used by torch inductor) reads USER/LOGNAME before
# falling back to the passwd database, which has no entry for an arbitrary uid.
ENV HOME=/cache \
    USER=wevisone \
    LOGNAME=wevisone \
    XDG_CACHE_HOME=/cache/xdg \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_OFFLINE=0 \
    VLLM_CACHE_ROOT=/cache/vllm \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TRITON_CACHE_DIR=/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
    TMPDIR=/cache/tmp \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    WEVISONE_MODEL_DIR=/models \
    PATH=/app/.venv/bin:$PATH

USER 1007:1007

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD ["/app/.venv/bin/python", "-c", "import urllib.request; import os; urllib.request.urlopen('http://127.0.0.1:%s/readyz' % os.environ.get('WEVISONE_PORT', '8000'), timeout=3)"]

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/app/.venv/bin/python", "-m", "wevisone_service"]
