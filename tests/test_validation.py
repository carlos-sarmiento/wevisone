from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from tests.conftest import body, png_data_url


def error_of(response, status=400):
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    return error


def test_accepts_and_ignores_harmless_fields(client):
    payload = body(store=False, user="ha", temperature=0.7, max_output_tokens=300,
                   text={"format": {"type": "json_object"}})
    response = client.post("/v1/responses", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["text"] == {"format": {"type": "json_object"}}


@pytest.mark.parametrize(
    "extra,param",
    [
        ({"stream": True}, "stream"),
        ({"tools": [{"type": "web_search"}]}, "tools"),
        ({"previous_response_id": "resp_abc"}, "previous_response_id"),
        ({"background": True}, "background"),
        ({"text": {"format": {"type": "json_schema", "name": "x", "schema": {}}}}, "text.format"),
        ({"frobnicate": 1}, "frobnicate"),
    ],
)
def test_rejects_unsupported_options(client, extra, param):
    error = error_of(client.post("/v1/responses", json=body(**extra)))
    assert error["type"] == "invalid_request_error"
    assert error["param"] == param


def test_stream_false_is_fine(client):
    assert client.post("/v1/responses", json=body(stream=False, tools=[])).status_code == 200


def test_missing_task(client):
    error = error_of(client.post("/v1/responses", json=body(task=None)))
    assert error["code"] == "missing_task"


def test_unknown_task(client):
    error = error_of(client.post("/v1/responses", json=body(task="caption")))
    assert error["code"] == "unknown_task"


def test_multiple_images(client):
    payload = body()
    payload["input"][0]["content"].append({"type": "input_image", "image_url": png_data_url()})
    assert error_of(client.post("/v1/responses", json=payload))["code"] == "image_count"


def test_no_image(client):
    assert error_of(client.post("/v1/responses", json=body(image=False)))["code"] == "image_count"


def test_two_texts(client):
    payload = body()
    payload["input"][0]["content"].append({"type": "input_text", "text": "dog"})
    error_of(client.post("/v1/responses", json=payload))


def test_remote_image_url_is_not_fetched(client):
    error = error_of(client.post("/v1/responses", json=body(image="https://example.com/a.png")))
    assert error["code"] == "invalid_image_url"


def test_file_id_rejected(client):
    payload = body()
    payload["input"][0]["content"][0] = {"type": "input_image", "file_id": "file_123"}
    error_of(client.post("/v1/responses", json=payload))


def test_string_input_rejected(client):
    payload = body()
    payload["input"] = "find the car"
    error_of(client.post("/v1/responses", json=payload))


def test_two_messages_rejected(client):
    payload = body()
    payload["input"].append(payload["input"][0])
    error_of(client.post("/v1/responses", json=payload))


def test_assistant_role_rejected(client):
    payload = body()
    payload["input"][0]["role"] = "assistant"
    error_of(client.post("/v1/responses", json=payload))


def test_query_required_for_detection(client):
    assert error_of(client.post("/v1/responses", json=body(query=None)))["code"] == "missing_query"


def test_query_optional_for_ocr(client):
    assert client.post("/v1/responses", json=body(task="ocr", query=None)).status_code == 200


def test_wrong_model(client):
    payload = body()
    payload["model"] = "gpt-4o"
    assert error_of(client.post("/v1/responses", json=payload), 404)["code"] == "model_not_found"


def test_oversized_body(client, settings):
    payload = body(image="data:image/png;base64," + "A" * (settings.max_body_bytes + 10))
    assert error_of(client.post("/v1/responses", json=payload))["code"] == "request_too_large"


def test_oversized_image_bytes(client, settings):
    payload = body(image="data:image/png;base64," + "A" * (settings.max_image_bytes * 3 // 2))
    assert error_of(client.post("/v1/responses", json=payload))["code"] == "image_too_large"


def test_too_many_pixels(client):
    # Highly compressible but 16 MP: rejected before decoding.
    assert error_of(client.post("/v1/responses", json=body(image=png_data_url(4000, 4000))))["code"] == "image_too_large"


def test_bad_base64(client):
    error_of(client.post("/v1/responses", json=body(image="data:image/png;base64,@@@")))


def test_not_an_image(client):
    url = "data:image/png;base64," + base64.b64encode(b"definitely not a png").decode()
    error_of(client.post("/v1/responses", json=body(image=url)))


def test_invalid_json(client):
    response = client.post("/v1/responses", content=b"{nope", headers={"content-type": "application/json"})
    error_of(response)


@pytest.mark.parametrize("value", ["abc", "10", "999999999"])
def test_max_pixels_bounds(client, value):
    payload = body()
    payload["metadata"]["max_pixels"] = value
    assert error_of(client.post("/v1/responses", json=payload))["param"] == "metadata.max_pixels"


def test_max_pixels_shrinks_model_image(client, engine):
    payload = body(image=png_data_url(1920, 1080))
    payload["metadata"]["max_pixels"] = str(500 * 1024)
    assert client.post("/v1/responses", json=payload).status_code == 200
    width, height = engine.jobs[-1].image.size
    assert width * height <= 500 * 1024 and width % 32 == 0 and height % 32 == 0


def test_default_budget_is_1960_visual_tokens(client, engine):
    assert client.post("/v1/responses", json=body(image=png_data_url(1920, 1080))).status_code == 200
    width, height = engine.jobs[-1].image.size
    assert (width // 32) * (height // 32) <= 1960


def test_non_string_metadata_rejected(client):
    payload = body()
    payload["metadata"]["max_pixels"] = 100000
    error_of(client.post("/v1/responses", json=payload))


def test_exif_orientation_applied(client, engine):
    image = Image.new("RGB", (400, 200))
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 CW
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    response = client.post("/v1/responses", json=body(image=url))
    assert response.status_code == 200
    import json

    result = json.loads(response.json()["output"][0]["content"][0]["text"])
    assert result["image"] == {"width": 200, "height": 400}


def test_settings_reject_prompts_that_cannot_fit():
    from wevisone_service.config import Settings

    with pytest.raises(ValueError, match="largest prompt"):
        Settings(max_query_chars=2000, max_model_len=4096)
    Settings(max_query_chars=1000, max_model_len=4096)


def test_query_length_limit(client, settings):
    error = error_of(client.post("/v1/responses", json=body(task="referring", query="狗" * (settings.max_query_chars + 1))))
    assert error["param"] == "input_text"
