"""Turn WeVisOne-VL answers into the service's JSON result."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from .engine import Prediction

REF_RE = re.compile(
    r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?=</(?:box|point|polygon)>|<ref>|$)",
    re.DOTALL,
)
BARE_RE = re.compile(r"<(box|point|polygon)>(.*?)(?=</\1>|<(?:box|point|polygon)>|$)", re.DOTALL)
FENCE_RE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.DOTALL)
BIN_RE = re.compile(r"<(\d{1,4})>")


@dataclass(frozen=True)
class Shape:
    ref: str | None
    kind: str  # box | point | polygon
    bins: tuple[int, ...]  # 0-1000; box = x1,y1,x2,y2; point = x,y; polygon = x,y,...


def parse_shapes(text: str) -> list[Shape]:
    """Parse <ref>..</ref><box|point|polygon>..</..> answers. None/empty -> []."""
    text = (text or "").split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0]
    fence = FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
    shapes: list[Shape] = []
    matches = REF_RE.findall(text)
    if matches:
        for ref, kind, body in matches:
            shapes.extend(_shapes(ref.strip() or None, kind, body))
        return shapes
    for kind, body in BARE_RE.findall(text):
        shapes.extend(_shapes(None, kind, body))
    return shapes


def _shapes(ref: str | None, kind: str, body: str) -> list[Shape]:
    out: list[Shape] = []
    for segment in body.strip().rstrip(",").split(","):
        values = [min(1000, int(v)) for v in BIN_RE.findall(segment)]
        if kind == "point":
            for k in range(0, len(values) - 1, 2):
                out.append(Shape(ref, "point", (values[k], values[k + 1])))
        elif kind == "polygon":
            if len(values) >= 6:
                out.append(Shape(ref, "polygon", tuple(values[: len(values) // 2 * 2])))
        else:
            for k in range(0, len(values) - 3, 4):
                x1, y1, x2, y2 = values[k : k + 4]
                if x2 > x1 and y2 > y1:
                    out.append(Shape(ref, "box", (x1, y1, x2, y2)))
    return out


def _px(value: int, size: int) -> float:
    return round(value / 1000.0 * size, 1)


def _object(shape: Shape, task: str, query: str, width: int, height: int) -> dict[str, Any]:
    label = shape.ref or query or "object"
    obj: dict[str, Any] = {"label": label}
    if shape.kind == "point":
        x, y = shape.bins
        obj["point"] = [_px(x, width), _px(y, height)]
        obj["point_norm"] = [x, y]
    else:
        if shape.kind == "polygon":
            xs, ys = shape.bins[0::2], shape.bins[1::2]
            box = (min(xs), min(ys), max(xs), max(ys))
            obj["polygon"] = [
                _px(v, width if i % 2 == 0 else height) for i, v in enumerate(shape.bins)
            ]
        else:
            box = shape.bins
        obj["box"] = [_px(box[0], width), _px(box[1], height), _px(box[2], width), _px(box[3], height)]
        obj["box_norm"] = list(box)
    if task in {"ocr", "ocr_grounding"} and shape.ref:
        obj["text"] = shape.ref
    return obj


def build_result(
    task: str,
    query: str,
    prediction: Prediction,
    original_size: tuple[int, int],
    *,
    max_objects: int,
) -> dict[str, Any]:
    width, height = original_size
    objects = [
        _object(shape, task, query, width, height) for shape in parse_shapes(prediction.text)
    ][:max_objects]

    if task in {"segmentation", "matting"} and prediction.masks:
        _attach_masks(task, query, objects, prediction, width, height)

    result: dict[str, Any] = {
        "task": task,
        "found": bool(objects),
        "image": {"width": width, "height": height},
        "objects": objects,
    }
    if task in {"count_box", "count_point"}:
        result["count"] = len(objects)
    return result


def _attach_masks(
    task: str,
    query: str,
    objects: list[dict[str, Any]],
    prediction: Prediction,
    width: int,
    height: int,
) -> None:
    unmatched = [i for i, obj in enumerate(objects) if "box_norm" in obj]
    for box01, probability in zip(prediction.mask_boxes, prediction.masks):
        bins = [int(round(v * 1000)) for v in box01]
        if unmatched:
            best = min(
                unmatched,
                key=lambda i: sum(abs(a - b) for a, b in zip(objects[i]["box_norm"], bins)),
            )
            unmatched.remove(best)
            obj = objects[best]
        else:
            obj = {
                "label": query or "object",
                "box": [
                    _px(bins[0], width),
                    _px(bins[1], height),
                    _px(bins[2], width),
                    _px(bins[3], height),
                ],
                "box_norm": bins,
            }
            objects.append(obj)
        full = to_original_size(probability, width, height)
        if task == "segmentation":
            obj["mask_rle"] = encode_rle(full)
        else:
            obj["alpha_png_b64"] = encode_alpha_png(full)


def to_original_size(probability: np.ndarray, width: int, height: int) -> np.ndarray:
    array = np.asarray(probability, dtype=np.float32)
    if array.shape == (height, width):
        return array
    resized = Image.fromarray(array, mode="F").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def encode_rle(probability: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    binary = np.asfortranarray((probability >= threshold).astype(np.uint8))
    rle = mask_utils.encode(binary)
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("ascii")}


def encode_alpha_png(probability: np.ndarray) -> str:
    alpha = np.clip(np.rint(probability * 255.0), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(alpha, mode="L").save(buffer, format="PNG", optimize=False, compress_level=6)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
