"""Container smoke test: python smoke_test.py --url http://127.0.0.1:8000

Checks the API contract against the live model with a synthetic frame. It
does not judge perception quality; scripts/acceptance.py does that.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys

import httpx
from PIL import Image, ImageDraw


def frame() -> str:
    image = Image.new("RGB", (1920, 1080), (180, 190, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle((700, 300, 1200, 800), fill=(200, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def request(model: str, task: str, query: str | None, image: str, **extra) -> dict:
    content = [{"type": "input_image", "image_url": image}]
    if query is not None:
        content.append({"type": "input_text", "text": query})
    return {"model": model, "input": [{"role": "user", "content": content}], "metadata": {"task": task}, **extra}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="wevisone-vl-4b")
    args = parser.parse_args()
    client = httpx.Client(base_url=args.url, timeout=300)
    image = frame()

    ids = [m["id"] for m in client.get("/v1/models").raise_for_status().json()["data"]]
    if args.model not in ids:
        sys.exit(f"{args.model} missing from /v1/models: {ids}")
    client.get("/readyz").raise_for_status()

    for task, query in [("referring", "the red square"), ("detection", "square"), ("segmentation", "the red square")]:
        payload = client.post("/v1/responses", json=request(args.model, task, query, image)).raise_for_status().json()
        if payload["object"] != "response" or payload["status"] != "completed":
            sys.exit(json.dumps(payload)[:2000])
        result = json.loads(payload["output"][0]["content"][0]["text"])
        if result["task"] != task or result["image"] != {"width": 1920, "height": 1080}:
            sys.exit(json.dumps(result)[:2000])
        print(task, "found" if result["found"] else "not found", len(result["objects"]), "objects")

    rejected = client.post("/v1/responses", json=request(args.model, "detection", "car", image, stream=True))
    if rejected.status_code != 400 or rejected.json()["error"]["type"] != "invalid_request_error":
        sys.exit(f"stream:true returned {rejected.status_code}: {rejected.text[:500]}")
    remote = client.post("/v1/responses", json=request(args.model, "detection", "car", "https://example.com/x.jpg"))
    if remote.status_code != 400:
        sys.exit(f"remote image returned {remote.status_code}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
