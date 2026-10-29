"""Acceptance run through the OpenAI SDK, e.g. via a gateway:

    OPENAI_API_KEY=... uv run scripts/acceptance.py --base-url https://gateway.example/v1 \
        --photo multi_object.jpg --detect "person, dog, chair" --present "the dog" \
        --absent "a red umbrella" --count dog --segment "the dog" --matte "the dog"
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import sys
import time

import numpy as np
from openai import OpenAI
from PIL import Image
from pycocotools import mask as mask_utils


def data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as handle:
        return f"data:{mime};base64," + base64.b64encode(handle.read()).decode()


def call(client: OpenAI, model: str, image: str, task: str, query: str | None):
    content = [{"type": "input_image", "image_url": image}]
    if query:
        content.append({"type": "input_text", "text": query})
    started = time.perf_counter()
    response = client.responses.create(
        model=model, input=[{"role": "user", "content": content}], metadata={"task": task}, store=False
    )
    return json.loads(response.output_text), time.perf_counter() - started, response


def summary(result: dict) -> str:
    objects = result["objects"]
    labels = {}
    for obj in objects:
        labels[obj["label"]] = labels.get(obj["label"], 0) + 1
    extra = f" count={result['count']}" if "count" in result else ""
    return f"found={result['found']} objects={len(objects)} {labels}{extra}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="wevisone-vl-4b")
    p.add_argument("--photo", required=True)
    p.add_argument("--detect", required=True)
    p.add_argument("--present", required=True)
    p.add_argument("--absent", required=True)
    p.add_argument("--count", required=True)
    p.add_argument("--segment", required=True)
    p.add_argument("--matte", required=True)
    args = p.parse_args()
    client = OpenAI(base_url=args.base_url, timeout=300, max_retries=0)
    image = data_url(args.photo)
    width, height = Image.open(args.photo).size
    failures = []

    result, secs, response = call(client, args.model, image, "detection", args.detect)
    print(f"detection  {secs:5.2f}s {summary(result)} id={response.id} usage={response.usage.total_tokens}")
    if not result["found"]:
        failures.append("detection found nothing")

    result, secs, _ = call(client, args.model, image, "referring", args.present)
    print(f"referring+ {secs:5.2f}s {summary(result)} box={result['objects'][0]['box'] if result['objects'] else None}")
    if not result["found"]:
        failures.append("present referring target not found")

    result, secs, _ = call(client, args.model, image, "referring", args.absent)
    print(f"referring- {secs:5.2f}s {summary(result)}")
    if result["found"] or result["objects"]:
        failures.append("absent referring target was found")

    result, secs, _ = call(client, args.model, image, "count_box", args.count)
    print(f"count_box  {secs:5.2f}s {summary(result)}")

    result, secs, _ = call(client, args.model, image, "segmentation", args.segment)
    print(f"segment    {secs:5.2f}s {summary(result)}")
    rles = [o["mask_rle"] for o in result["objects"] if "mask_rle" in o]
    if not rles:
        failures.append("segmentation returned no mask")
    for rle in rles:
        mask = mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode()})
        print(f"           mask {mask.shape[1]}x{mask.shape[0]} coverage={mask.mean():.3f}")
        if mask.shape != (height, width):
            failures.append(f"mask size {mask.shape} != {(height, width)}")

    result, secs, _ = call(client, args.model, image, "matting", args.matte)
    print(f"matting    {secs:5.2f}s {summary(result)}")
    alphas = [o["alpha_png_b64"] for o in result["objects"] if "alpha_png_b64" in o]
    if not alphas:
        failures.append("matting returned no alpha")
    for index, encoded in enumerate(alphas):
        png = Image.open(io.BytesIO(base64.b64decode(encoded)))
        alpha = np.asarray(png)
        print(f"           alpha {png.format} {png.mode} {png.size} mean={alpha.mean() / 255:.3f}")
        if png.format != "PNG" or png.mode != "L" or png.size != (width, height):
            failures.append("alpha PNG has the wrong format or size")
        png.save(f"alpha_{index}.png")

    if failures:
        sys.exit("FAILED: " + "; ".join(failures))
    print("acceptance passed")


if __name__ == "__main__":
    main()
