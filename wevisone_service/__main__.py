from __future__ import annotations

import os

# Cache roots that vLLM, Triton and FlashInfer write to. They live on the
# mounted /cache, which starts empty on a fresh host.
CACHE_DIRS = (
    "TMPDIR",
    "XDG_CACHE_HOME",
    "HF_HOME",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
)


def main() -> None:
    for name in CACHE_DIRS:
        if path := os.environ.get(name):
            os.makedirs(path, exist_ok=True)

    import uvicorn

    from .app import create_app
    from .config import Settings
    from .logging_config import configure_logging

    configure_logging()
    settings = Settings()

    def factory(s: Settings):
        from .model_engine import WeVisOneEngine

        return WeVisOneEngine(s)

    uvicorn.run(
        create_app(settings, factory),
        host=settings.host,
        port=settings.port,
        workers=1,
        access_log=False,
        log_config=None,
        timeout_keep_alive=30,
    )


# vLLM starts its engine core with the spawn method, which re-imports
# __main__; keep startup behind this guard.
if __name__ == "__main__":
    main()
