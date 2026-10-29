from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("wevisone_requests_total", "Responses requests by task and outcome", ["task", "status"])
REQUEST_SECONDS = Histogram(
    "wevisone_request_seconds",
    "End-to-end /v1/responses duration",
    ["task"],
    buckets=(0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 60.0, float("inf")),
)
INFERENCE_SECONDS = Histogram(
    "wevisone_inference_seconds",
    "Queue wait plus model time per request",
    ["task"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, float("inf")),
)
TOKENS = Counter("wevisone_tokens_total", "Prompt and generated tokens", ["kind"])
OUTSTANDING = Gauge("wevisone_outstanding_requests", "Requests queued or running on the GPU worker")
READY = Gauge("wevisone_ready", "1 once the model is loaded and warmed up")
GPU_ALLOCATED = Gauge("wevisone_gpu_allocated_bytes", "CUDA bytes allocated by the Transformers copy")
GPU_RESERVED = Gauge("wevisone_gpu_reserved_bytes", "CUDA bytes reserved by the Transformers copy")
