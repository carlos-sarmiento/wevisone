"""Responses API object construction."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from .engine import Prediction
from .protocol import ParsedRequest


def response_object(request: ParsedRequest, result: dict[str, Any], prediction: Prediction) -> dict[str, Any]:
    text = json.dumps(result, separators=(",", ":"), ensure_ascii=False)
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": request.model,
        "metadata": request.metadata,
        "output": [
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": False,
        "temperature": 0.0,
        "text": {"format": {"type": request.text_format}},
        "tool_choice": "none",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": prediction.input_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": prediction.output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": prediction.input_tokens + prediction.output_tokens,
        },
        "user": None,
    }
