"""Warm latency on a 1080p frame: p50/p95 sequential and 4 concurrent.

    uv run scripts/bench.py --base-url https://gateway.example/v1 --photo frame.jpg \
        --refer "the white car" --detect "car, person, bicycle, ..."
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from PIL import Image


def frame_1080p(path: str) -> str:
    image = Image.open(path).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def once(client: OpenAI, model: str, image: str, task: str, query: str) -> tuple[float, int, int]:
    started = time.perf_counter()
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": [{"type": "input_image", "image_url": image}, {"type": "input_text", "text": query}]}],
        metadata={"task": task},
    )
    elapsed = time.perf_counter() - started
    return elapsed, len(json.loads(response.output_text)["objects"]), response.usage.output_tokens


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def report(name: str, rows: list[tuple[float, int, int]]) -> None:
    times = [r[0] for r in rows]
    print(json.dumps({"case": name, "completed": len(rows), "rows": [
        {"seconds": seconds, "objects": objects, "output_tokens": tokens}
        for seconds, objects, tokens in rows
    ]}))
    print(
        f"{name:28s} n={len(rows):3d} p50={statistics.median(times):.3f}s p95={pct(times, 0.95):.3f}s "
        f"min={min(times):.3f}s max={max(times):.3f}s objects~{statistics.median([r[1] for r in rows]):.0f} "
        f"out_tokens~{statistics.median([r[2] for r in rows]):.0f}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="wevisone-vl-4b")
    p.add_argument("--photo", required=True)
    p.add_argument("--refer", required=True)
    p.add_argument("--detect", required=True)
    p.add_argument("--runs", type=int, default=20)
    args = p.parse_args()
    print("Scheduling: 3 referring warmups; then 20 (or --runs) sequential requests per task; "
          "then a rolling pool of 4 in-flight requests per task, not synchronized waves. "
          "Latency includes client transport and server queueing; no retries.")
    client = OpenAI(base_url=args.base_url, timeout=300, max_retries=0)
    image = frame_1080p(args.photo)
    for _ in range(3):
        once(client, args.model, image, "referring", args.refer)
    report("referring sequential", [once(client, args.model, image, "referring", args.refer) for _ in range(args.runs)])
    report("detection sequential", [once(client, args.model, image, "detection", args.detect) for _ in range(args.runs)])
    with ThreadPoolExecutor(4) as pool:
        for task, query in (("referring", args.refer), ("detection", args.detect)):
            started = time.perf_counter()
            rows = list(pool.map(lambda _: once(client, args.model, image, task, query), range(args.runs)))
            wall = time.perf_counter() - started
            report(f"{task} 4-concurrent", rows)
            print(f"{'':28s} throughput={len(rows) / wall:.2f} req/s")


if __name__ == "__main__":
    main()
