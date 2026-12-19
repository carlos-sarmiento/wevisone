"""FastAPI application: /v1/responses, /v1/models, health and metrics."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Callable

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from . import metrics
from .config import Settings
from .dispatcher import Dispatcher, QueueFull
from .engine import Engine, Job
from .errors import OpenAIError, invalid
from .protocol import TASKS, fit_pixels, load_image, max_new_tokens, parse_request
from .responses import response_object
from .results import build_result

log = structlog.get_logger()

EngineFactory = Callable[[Settings], Engine]

# The public OpenAPI document (first-party well-known standard): exact path,
# GET/HEAD only, no authentication, like /livez.
OPENAPI_PATH = "/.well-known/openapi.json"
OPENAPI_CACHE_CONTROL = "public, max-age=300"

_RESPONSES_REQUEST = {
    "required": True,
    "content": {
        "application/json": {
            "schema": {
                "type": "object",
                "description": (
                    "OpenAI Responses-shaped request: one user message with exactly one "
                    "base64 data: URL input_image and at most one input_text query."
                ),
                "required": ["model", "input", "metadata"],
                "properties": {
                    "model": {"type": "string"},
                    "input": {"type": "array", "minItems": 1, "maxItems": 1, "items": {"type": "object"}},
                    "metadata": {
                        "type": "object",
                        "required": ["task"],
                        "properties": {
                            "task": {
                                "type": "string",
                                "enum": list(TASKS),
                            },
                            "max_pixels": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
}


class State:
    def __init__(self) -> None:
        self.ready = False
        self.failed: str | None = None
        self.dispatcher: Dispatcher | None = None
        self.engine: Engine | None = None


def create_app(settings: Settings, engine_factory: EngineFactory) -> FastAPI:
    state = State()

    def load() -> None:
        started = time.perf_counter()
        try:
            engine = engine_factory(settings)
            engine.warmup()
            dispatcher = Dispatcher(engine, max_batch=settings.max_num_seqs, max_pending=settings.max_pending)
            dispatcher.start()
            state.engine, state.dispatcher, state.ready = engine, dispatcher, True
            metrics.READY.set(1)
            log.info(
                "service_ready",
                model=settings.served_model,
                engine=engine.description,
                load_seconds=round(time.perf_counter() - started, 1),
            )
        except BaseException as exc:  # noqa: BLE001
            state.failed = f"{type(exc).__name__}: {exc}"
            log.exception("model_load_failed")
            if settings.exit_on_load_failure:
                os._exit(1)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.load_in_background:
            threading.Thread(target=load, name="wevisone-load", daemon=True).start()
        else:
            load()
        yield
        if state.dispatcher is not None:
            state.dispatcher.stop()

    # The OpenAPI document is served only at OPENAPI_PATH; FastAPI's own
    # /docs, /redoc and /openapi.json routes stay disabled.
    app = FastAPI(title="WeVisOne-VL", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.wevisone = state

    @app.api_route(OPENAPI_PATH, methods=["GET", "HEAD"], include_in_schema=False)
    async def openapi_document() -> JSONResponse:
        return JSONResponse(app.openapi(), headers={"Cache-Control": OPENAPI_CACHE_CONTROL})

    @app.get("/livez")
    async def livez() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if state.ready:
            return JSONResponse({"status": "ready", "model": settings.served_model})
        body: dict[str, Any] = {"status": "loading" if state.failed is None else "failed"}
        return JSONResponse(body, status_code=503)

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        if state.dispatcher is not None:
            metrics.OUTSTANDING.set(state.dispatcher.outstanding)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": settings.served_model, "object": "model", "created": 0, "owned_by": "wevisone"}],
        }

    @app.post("/v1/responses", openapi_extra={"requestBody": _RESPONSES_REQUEST})
    async def responses(request: Request) -> JSONResponse:
        started = time.perf_counter()
        task = "invalid"
        try:
            body = await _read_json(request, settings.max_body_bytes)
            parsed = parse_request(body, settings)
            task = parsed.task
            if not state.ready or state.dispatcher is None:
                raise OpenAIError(503, "the model is still loading", type="server_error", code="model_loading")
            original = await run_in_threadpool(load_image, parsed.image_bytes, settings)
            model_image = await run_in_threadpool(fit_pixels, original, parsed.max_pixels)
            job = Job(
                task=parsed.task,
                query=parsed.query,
                image=model_image,
                max_new_tokens=max_new_tokens(parsed.task, settings),
            )
            try:
                future = state.dispatcher.submit(job)
            except QueueFull:
                raise OpenAIError(
                    429, "too many requests are queued", type="rate_limit_error", code="queue_full"
                ) from None
            inference_started = time.perf_counter()
            try:
                prediction = await asyncio.wait_for(
                    asyncio.wrap_future(future), timeout=settings.request_timeout_seconds
                )
            except TimeoutError:
                # Drop the job if the GPU worker has not started it, which
                # also frees its queue slot. A batch already on the GPU cannot
                # be interrupted and finishes on its own.
                future.cancel()
                raise OpenAIError(504, "inference timed out", type="server_error", code="timeout") from None
            metrics.INFERENCE_SECONDS.labels(task=task).observe(time.perf_counter() - inference_started)
            result = await run_in_threadpool(
                build_result,
                parsed.task,
                parsed.query,
                prediction,
                original.size,
                max_objects=settings.max_objects,
            )
            metrics.TOKENS.labels(kind="input").inc(prediction.input_tokens)
            metrics.TOKENS.labels(kind="output").inc(prediction.output_tokens)
            metrics.REQUESTS.labels(task=task, status="ok").inc()
            log.info(
                "response_completed",
                task=task,
                found=result["found"],
                objects=len(result["objects"]),
                image=list(original.size),
                model_image=list(model_image.size),
                output_tokens=prediction.output_tokens,
                seconds=round(time.perf_counter() - started, 3),
            )
            return JSONResponse(response_object(parsed, result, prediction))
        except OpenAIError as exc:
            metrics.REQUESTS.labels(task=task, status=str(exc.status)).inc()
            if exc.status >= 500:
                log.warning("response_failed", task=task, status=exc.status, error=exc.message)
            return JSONResponse(exc.body(), status_code=exc.status)
        except Exception:  # noqa: BLE001
            metrics.REQUESTS.labels(task=task, status="500").inc()
            log.exception("response_error", task=task)
            return JSONResponse(
                OpenAIError(500, "inference failed", type="server_error").body(), status_code=500
            )
        finally:
            metrics.REQUEST_SECONDS.labels(task=task).observe(time.perf_counter() - started)

    @app.exception_handler(404)
    async def not_found(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(OpenAIError(404, "not found", code="not_found").body(), status_code=404)

    @app.exception_handler(405)
    async def not_allowed(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            OpenAIError(405, "method not allowed", code="method_not_allowed").body(), status_code=405
        )

    return app


async def _read_json(request: Request, limit: int) -> Any:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise invalid(f"request body exceeds {limit} bytes", code="request_too_large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise invalid(f"request body exceeds {limit} bytes", code="request_too_large")
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise invalid("request body must be valid JSON") from None
