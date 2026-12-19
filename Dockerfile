# WeVisOne on a vLLM runtime image, so CUDA, torch, vLLM and Transformers
# come from the base and can be shared with other vLLM services on the host.
# This image adds only the service code and the few libraries the runtime
# lacks. The default is the public vLLM image whose versions the service is
# built against (vLLM 0.32, torch 2.13, Transformers 5); override BASE_IMAGE
# to use another compatible vLLM runtime image.
ARG BASE_IMAGE=vllm/vllm-openai:v0.32.0
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.8

FROM ${UV_IMAGE} AS uv

FROM ${BASE_IMAGE}

# Upstream is not published on PyPI; pin the reviewed commit.
ARG WEVISONE_VL_REF=9a6bcd85404505df0d05cfb5d97512ccacf35dee
# SHA-256 of GitHub's archive of that commit; uv refuses any other bytes.
# Update both values together.
ARG WEVISONE_VL_SHA256=adffcb85c41df08dc9cb3f7105f5d16ea0d1802689f60d29b128c6ef3c2a8b78

USER root

COPY --from=uv /uv /usr/local/bin/uv

# gcc and libc headers: Triton compiles its small CUDA launcher stubs at
# runtime.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends gcc libc6-dev tini \
    && rm -rf /var/lib/apt/lists/*

# Every package the runtime already has is held at its version, so this layer
# cannot move torch, vLLM or Transformers. wevisone-vl hard-pins an older
# stack (torch 2.11, vLLM 0.23), so it is installed without its dependencies;
# the libraries it imports that the runtime lacks are listed here.
RUN set -eux; \
    python="$(command -v python3)"; \
    uv pip freeze --python "$python" > /tmp/runtime-constraints.txt; \
    uv pip install --python "$python" --no-cache -c /tmp/runtime-constraints.txt \
        fastapi uvicorn pydantic pydantic-settings pillow numpy pycocotools \
        prometheus-client structlog httpx qwen_vl_utils supervision; \
    printf 'wevisone-vl @ https://github.com/Tencent/WeVisOne-VL/archive/%s.tar.gz --hash=sha256:%s\n' \
        "${WEVISONE_VL_REF}" "${WEVISONE_VL_SHA256}" > /tmp/wevisone-vl.txt; \
    uv pip install --python "$python" --no-cache --no-deps --require-hashes -r /tmp/wevisone-vl.txt; \
    rm /tmp/runtime-constraints.txt /tmp/wevisone-vl.txt

WORKDIR /app
COPY wevisone_service ./wevisone_service
COPY smoke_test.py ./
RUN chmod -R a+rX /app \
    && python3 -m compileall -q /app/wevisone_service \
    && mkdir -p /models /cache \
    && chmod 0777 /models /cache

# Every writable path lives under the /models and /cache mounts, so the image
# runs read-only as any uid:gid the deployer chooses.
# getpass.getuser() (used by torch inductor) reads USER/LOGNAME before
# falling back to the passwd database, which has no entry for an arbitrary uid.
ENV HOME=/cache \
    USER=wevisone \
    LOGNAME=wevisone \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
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
    WEVISONE_MODEL_DIR=/models

USER 1007:1007

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD ["python3", "-c", "import urllib.request; import os; urllib.request.urlopen('http://127.0.0.1:%s/readyz' % os.environ.get('WEVISONE_PORT', '8000'), timeout=3)"]

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python3", "-m", "wevisone_service"]
