from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from PIL import Image

from tests.fakes import FakeEngine
from wevisone_service.app import create_app
from wevisone_service.config import Settings


def png_data_url(width: int = 640, height: int = 360, fmt: str = "PNG") -> str:
    image = Image.new("RGB", (width, height), (90, 120, 150))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def settings() -> Settings:
    return Settings(load_in_background=False, exit_on_load_failure=False, max_body_bytes=2 * 1024**2,
                    max_image_bytes=1024**2, max_image_pixels=12_000_000)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(settings: Settings, engine: FakeEngine):
    app = create_app(settings, lambda s: engine)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sdk(client: TestClient) -> OpenAI:
    return OpenAI(api_key="test", base_url="http://testserver/v1", http_client=client, max_retries=0)


def body(task: str | None = "detection", query: str | None = "car, person", image: str | None = None, **extra):
    content = []
    if image is not False:
        content.append({"type": "input_image", "image_url": image or png_data_url(), "detail": "auto"})
    if query is not None:
        content.append({"type": "input_text", "text": query})
    payload = {"model": "wevisone-vl-4b", "input": [{"role": "user", "content": content}]}
    if task is not None:
        payload["metadata"] = {"task": task}
    payload.update(extra)
    return payload
