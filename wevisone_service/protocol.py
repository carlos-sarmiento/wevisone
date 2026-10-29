"""Validation of the supported Responses API subset."""

from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import PIXELS_PER_VISUAL_TOKEN, Settings
from .errors import OpenAIError, invalid

TASKS = (
    "detection",
    "referring",
    "point",
    "count_box",
    "count_point",
    "ocr",
    "ocr_grounding",
    "segmentation",
    "matting",
)
# Tasks whose query is required.
QUERY_REQUIRED = {"detection", "referring", "point", "ocr_grounding", "segmentation", "matting"}
# Tasks that answer with one referent or a short phrase.
SHORT_TASKS = {"referring", "ocr_grounding", "segmentation", "matting"}
MASK_TASKS = {"segmentation", "matting"}

# Accepted and ignored, as the spec requires.
IGNORED_FIELDS = {
    "store",
    "user",
    "temperature",
    "top_p",
    "max_output_tokens",
    "text",
    "include",
    "instructions",
    "parallel_tool_calls",
    "prompt_cache_key",
    "safety_identifier",
    "service_tier",
    "truncation",
    "reasoning",
    "stream_options",
    "tool_choice",
    "top_logprobs",
}
ALLOWED_FIELDS = IGNORED_FIELDS | {
    "model",
    "input",
    "metadata",
    "stream",
    "tools",
    "previous_response_id",
    "background",
    "conversation",
    "prompt",
}

DATA_URL = re.compile(r"^data:(image/[A-Za-z0-9.+-]+)(?:;[^,;]*)*;base64,", re.IGNORECASE)
TEXT_FORMATS = {"text", "json_object"}


@dataclass(frozen=True)
class ParsedRequest:
    model: str
    task: str
    query: str
    image_bytes: bytes
    max_pixels: int
    metadata: dict[str, str]
    text_format: str


def parse_request(body: Any, settings: Settings) -> ParsedRequest:
    if not isinstance(body, dict):
        raise invalid("request body must be a JSON object")

    unknown = sorted(set(body) - ALLOWED_FIELDS)
    if unknown:
        raise invalid(f"unsupported parameter: {unknown[0]}", param=unknown[0], code="unsupported_parameter")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise invalid("model is required", param="model")
    if model != settings.served_model:
        raise OpenAIError(
            404,
            f"The model '{model}' does not exist; this service serves '{settings.served_model}'",
            param="model",
            code="model_not_found",
        )

    if body.get("stream") not in (None, False):
        raise invalid("streaming is not supported", param="stream", code="unsupported_parameter")
    if body.get("tools") not in (None, []):
        raise invalid("tools are not supported", param="tools", code="unsupported_parameter")
    if body.get("previous_response_id") is not None:
        raise invalid(
            "previous_response_id is not supported; this service keeps no conversation state",
            param="previous_response_id",
            code="unsupported_parameter",
        )
    if body.get("conversation") is not None:
        raise invalid("conversation is not supported", param="conversation", code="unsupported_parameter")
    if body.get("prompt") is not None:
        raise invalid("prompt templates are not supported", param="prompt", code="unsupported_parameter")
    if body.get("background") not in (None, False):
        raise invalid("background responses are not supported", param="background", code="unsupported_parameter")

    text_format = _text_format(body.get("text"))
    metadata = _metadata(body.get("metadata"))
    task = metadata.get("task")
    if task is None:
        raise invalid("metadata.task is required", param="metadata.task", code="missing_task")
    if task not in TASKS:
        raise invalid(
            f"unknown metadata.task {task!r}; choose one of {', '.join(TASKS)}",
            param="metadata.task",
            code="unknown_task",
        )
    max_pixels = _max_pixels(metadata.get("max_pixels"), settings)

    image_url, query = _input(body.get("input"), settings)
    if task in QUERY_REQUIRED and not query:
        raise invalid(f"task {task} needs an input_text query", param="input", code="missing_query")

    return ParsedRequest(
        model=model,
        task=task,
        query=query,
        image_bytes=_decode_data_url(image_url, settings),
        max_pixels=max_pixels,
        metadata=metadata,
        text_format=text_format,
    )


def _text_format(text: Any) -> str:
    if text is None:
        return "text"
    if not isinstance(text, dict):
        raise invalid("text must be an object", param="text")
    fmt = text.get("format")
    if fmt is None:
        return "text"
    if not isinstance(fmt, dict) or fmt.get("type") not in TEXT_FORMATS:
        raise invalid("text.format.type must be text or json_object", param="text.format")
    return str(fmt["type"])


def _metadata(metadata: Any) -> dict[str, str]:
    if not isinstance(metadata, dict):
        raise invalid("metadata.task is required", param="metadata.task", code="missing_task")
    if len(metadata) > 16:
        raise invalid("metadata may hold at most 16 keys", param="metadata")
    clean: dict[str, str] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or len(key) > 64:
            raise invalid("metadata keys must be strings of at most 64 characters", param="metadata")
        if not isinstance(value, str) or len(value) > 512:
            raise invalid(
                f"metadata.{key} must be a string of at most 512 characters",
                param=f"metadata.{key}",
            )
        clean[key] = value
    return clean


def _max_pixels(value: str | None, settings: Settings) -> int:
    if value is None:
        return settings.max_pixels
    try:
        parsed = int(value.strip())
    except ValueError:
        raise invalid("metadata.max_pixels must be an integer", param="metadata.max_pixels") from None
    if not settings.min_pixels <= parsed <= settings.max_pixels:
        raise invalid(
            f"metadata.max_pixels must be between {settings.min_pixels} and {settings.max_pixels} "
            f"({settings.max_pixels // PIXELS_PER_VISUAL_TOKEN} visual tokens)",
            param="metadata.max_pixels",
        )
    return parsed


def _input(value: Any, settings: Settings) -> tuple[str, str]:
    if isinstance(value, str):
        raise invalid("input must be one user message containing an input_image", param="input")
    if not isinstance(value, list) or len(value) != 1:
        raise invalid("input must contain exactly one user message", param="input")
    message = value[0]
    if not isinstance(message, dict) or message.get("type", "message") != "message":
        raise invalid("input must contain exactly one user message", param="input")
    if message.get("role") != "user":
        raise invalid("the input message role must be user", param="input[0].role")
    content = message.get("content")
    if not isinstance(content, list):
        raise invalid("the user message content must be a list of input parts", param="input[0].content")

    images: list[Any] = []
    texts: list[str] = []
    for index, part in enumerate(content):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "input_image":
            images.append(part)
        elif kind == "input_text":
            text = part.get("text")
            if not isinstance(text, str):
                raise invalid("input_text.text must be a string", param=f"input[0].content[{index}].text")
            texts.append(text)
        else:
            raise invalid(
                f"unsupported content part type {kind!r}; use input_image and input_text",
                param=f"input[0].content[{index}].type",
            )
    if len(images) != 1:
        raise invalid("exactly one input_image is required", param="input", code="image_count")
    if len(texts) > 1:
        raise invalid("at most one input_text is allowed", param="input")

    image = images[0]
    if image.get("file_id") is not None:
        raise invalid("file_id images are not supported; send a data: URL", param="input_image.file_id")
    url = image.get("image_url")
    if not isinstance(url, str) or not DATA_URL.match(url):
        raise invalid(
            "input_image.image_url must be a base64 data:image/... URL; remote URLs are not fetched",
            param="input_image.image_url",
            code="invalid_image_url",
        )
    query = texts[0].strip() if texts else ""
    if len(query) > settings.max_query_chars:
        raise invalid(f"input_text exceeds {settings.max_query_chars} characters", param="input_text")
    return url, query


def _decode_data_url(url: str, settings: Settings) -> bytes:
    payload = url[url.index(",") + 1 :]
    if len(payload) > (settings.max_image_bytes * 4) // 3 + 4:
        raise invalid(
            f"image exceeds {settings.max_image_bytes} bytes",
            param="input_image.image_url",
            code="image_too_large",
        )
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise invalid("input_image data URL is not valid base64", param="input_image.image_url") from None
    if not data:
        raise invalid("input_image is empty", param="input_image.image_url")
    return data


def load_image(data: bytes, settings: Settings) -> Image.Image:
    """Decode, bound and orient an image. Raises OpenAIError(400) on bad input."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width * height > settings.max_image_pixels:
                raise invalid(
                    f"image has {width * height} pixels; the limit is {settings.max_image_pixels}",
                    param="input_image.image_url",
                    code="image_too_large",
                )
            probe.load()
            image = ImageOps.exif_transpose(probe).convert("RGB")
    except OpenAIError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise invalid("input_image could not be decoded as an image", param="input_image.image_url") from None
    return image


def fit_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    """Shrink to at most max_pixels, keeping aspect and 32-pixel alignment.

    The model and the mask decoder then see exactly the same image, and
    coordinates are mapped back to the original size from 0-1000 bins.
    """
    width, height = image.size
    if width * height <= max_pixels:
        return image
    scale = (max_pixels / (width * height)) ** 0.5
    factor = 32
    new_width = max(factor, int(width * scale) // factor * factor)
    new_height = max(factor, int(height * scale) // factor * factor)
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


def max_new_tokens(task: str, settings: Settings) -> int:
    return settings.max_new_tokens_short if task in SHORT_TASKS else settings.max_new_tokens_dense


def labels_from_query(query: str) -> list[str]:
    """Category lists are comma (or newline) separated."""
    return [item.strip() for item in re.split(r"[,\n]", query) if item.strip()]
