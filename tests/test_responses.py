from __future__ import annotations

import base64
import io
import json
import threading

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from tests.conftest import body, png_data_url
from wevisone_service.results import parse_shapes


def create(sdk, task, query, image=None, **metadata):
    content = [{"type": "input_image", "image_url": image or png_data_url(1920, 1080)}]
    if query is not None:
        content.append({"type": "input_text", "text": query})
    return sdk.responses.create(
        model="wevisone-vl-4b",
        input=[{"role": "user", "content": content}],
        metadata={"task": task, **metadata},
        store=False,
    )


def test_sdk_parses_response_and_output_text(sdk):
    response = create(sdk, "detection", "car, person", note="porch")
    assert response.id.startswith("resp_")
    assert response.object == "response"
    assert response.status == "completed"
    assert response.model == "wevisone-vl-4b"
    assert response.metadata == {"task": "detection", "note": "porch"}
    assert response.usage.total_tokens == 1020
    assert len(response.output) == 1 and response.output[0].type == "message"
    result = json.loads(response.output_text)
    assert result["task"] == "detection" and result["found"] is True
    assert result["image"] == {"width": 1920, "height": 1080}
    car = result["objects"][0]
    assert car["label"] == "car"
    assert car["box_norm"] == [100, 200, 300, 400]
    # Pixel coordinates are in the original image space, not the resized one.
    assert car["box"] == [192.0, 216.0, 576.0, 432.0]
    assert [o["label"] for o in result["objects"]] == ["car", "car", "person"]
    assert "count" not in result


def test_response_strictly_validates_with_official_sdk(client):
    from openai.types.responses import Response

    raw = client.post("/v1/responses", json=body(task="detection", query="dog")).json()
    response = Response.model_validate(raw, strict=True)
    assert response.usage.input_tokens_details.cache_write_tokens == 0
    assert response.usage.input_tokens_details.cached_tokens == 0
    assert json.loads(response.output_text)["task"] == "detection"


def test_detection_query_split_into_labels(sdk, engine):
    create(sdk, "detection", "car, person ,dog")
    assert engine.jobs[-1].query == "car, person ,dog"
    from wevisone_service.protocol import labels_from_query

    assert labels_from_query(engine.jobs[-1].query) == ["car", "person", "dog"]


def test_referring_present_and_absent(sdk):
    present = json.loads(create(sdk, "referring", "the brown dog").output_text)
    assert present["found"] is True and len(present["objects"]) == 1
    absent = json.loads(create(sdk, "referring", "a unicorn").output_text)
    assert absent == {"task": "referring", "found": False, "image": {"width": 1920, "height": 1080}, "objects": []}


def test_count_box_and_point(sdk):
    boxes = json.loads(create(sdk, "count_box", "car").output_text)
    assert boxes["count"] == 3 and len(boxes["objects"]) == 3
    points = json.loads(create(sdk, "count_point", "car").output_text)
    assert points["count"] == 2
    assert points["objects"][0]["point"] == [96.0, 54.0]
    assert "box" not in points["objects"][0]


def test_point(sdk):
    result = json.loads(create(sdk, "point", "cup").output_text)
    assert result["objects"][0]["point"] == [960.0, 270.0]
    assert result["objects"][0]["point_norm"] == [500, 250]


def test_ocr_text_and_polygon(sdk):
    result = json.loads(create(sdk, "ocr", None).output_text)
    first, second = result["objects"]
    assert first["text"] == "OPEN" and first["box_norm"] == [100, 100, 300, 200]
    assert len(first["polygon"]) == 8
    assert second["text"] == "24h"


def test_segmentation_rle_decodes_to_original_size(sdk):
    result = json.loads(create(sdk, "segmentation", "the dog").output_text)
    obj = result["objects"][0]
    rle = obj["mask_rle"]
    assert rle["size"] == [1080, 1920]
    decoded = mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode()})
    assert decoded.shape == (1080, 1920)
    assert 0.2 < decoded.mean() < 0.3  # the centre half-by-half square
    assert "alpha_png_b64" not in obj


def test_matting_png_decodes(sdk):
    result = json.loads(create(sdk, "matting", "the dog").output_text)
    obj = result["objects"][0]
    image = Image.open(io.BytesIO(base64.b64decode(obj["alpha_png_b64"])))
    assert image.format == "PNG" and image.mode == "L" and image.size == (1920, 1080)
    alpha = np.asarray(image)
    assert alpha.max() == round(0.9 * 255) and alpha.min() == 0
    assert "mask_rle" not in obj


def test_models_and_health(client):
    models = client.get("/v1/models").json()
    assert models["data"][0]["id"] == "wevisone-vl-4b"
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").json()["status"] == "ready"
    metrics = client.get("/metrics").text
    assert "wevisone_requests_total" in metrics and "wevisone_ready 1.0" in metrics


def test_concurrent_requests_are_batched(client, engine):
    import time

    gate = threading.Event()
    original = engine.run_batch

    def slow(jobs):
        gate.wait(5)
        return original(jobs)

    engine.run_batch = slow
    results = []

    def call():
        results.append(client.post("/v1/responses", json=body(task="referring", query="the dog")).status_code)

    threads = [threading.Thread(target=call) for _ in range(5)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    gate.set()
    for t in threads:
        t.join()
    assert results == [200] * 5
    assert max(engine.batches) > 1 and max(engine.batches) <= 4


def test_parser_edge_cases():
    assert parse_shapes("None") == []
    assert parse_shapes("") == []
    # Truncated output keeps complete shapes.
    shapes = parse_shapes("<ref>a</ref><box><1><2><3><4>,<5><6><7>")
    assert [s.bins for s in shapes] == [(1, 2, 3, 4)]
    # Degenerate boxes dropped; <OBJ> markers ignored.
    shapes = parse_shapes("<ref>a</ref><box><5><5><5><9><OBJ>,<1><1><9><9><OBJ></box><|im_end|>")
    assert [s.bins for s in shapes] == [(1, 1, 9, 9)]
    # Bare tags without <ref>.
    assert parse_shapes("<point><10><20></point>")[0].kind == "point"


def test_batch_failure_only_fails_the_bad_request(client, engine):
    """vLLM rejecting one prompt must not fail the requests batched with it."""
    import time

    gate = threading.Event()
    original = engine.run_batch

    def flaky(jobs):
        gate.wait(5)
        if any(job.query == "poison" for job in jobs):
            raise ValueError("prompt longer than max_model_len")
        return original(jobs)

    engine.run_batch = flaky
    results = {}

    def call(query):
        results[query] = client.post("/v1/responses", json=body(task="referring", query=query)).status_code

    threads = [threading.Thread(target=call, args=(q,)) for q in ("a dog", "poison", "the cat", "a car")]
    for t in threads:
        t.start()
    time.sleep(0.5)
    gate.set()
    for t in threads:
        t.join()
    assert results == {"a dog": 200, "poison": 500, "the cat": 200, "a car": 200}
    assert max(engine.batches) <= 4


def test_per_job_exception_fails_only_that_job(client, engine):
    original = engine.run_batch

    def partial(jobs):
        out = original(jobs)
        return [ValueError("mask decode failed") if job.query == "bad" else p for job, p in zip(jobs, out)]

    engine.run_batch = partial
    bad = client.post("/v1/responses", json=body(task="segmentation", query="bad"))
    good = client.post("/v1/responses", json=body(task="segmentation", query="good"))
    assert bad.status_code == 500 and bad.json()["error"]["type"] == "server_error"
    assert good.status_code == 200
