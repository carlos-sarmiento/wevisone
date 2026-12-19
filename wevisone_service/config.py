from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Qwen3-VL uses 16-pixel patches merged 2x2, so one visual token covers 32x32
# pixels. The paper evaluates with at most 1,960 visual tokens per image.
PIXELS_PER_VISUAL_TOKEN = 32 * 32
# Chat template, system prompt and task instruction around the query.
PROMPT_OVERHEAD_TOKENS = 256


class Settings(BaseSettings):
    """Runtime configuration. Every field reads WEVISONE_<NAME> from the environment."""

    model_config = SettingsConfigDict(env_prefix="WEVISONE_", extra="forbid")

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    # The one model id served. A gateway routes on it; there are no task aliases.
    served_model: str = "wevisone-vl-4b"
    hf_repo: str = "tencent/WeVisOne-VL-4B"
    # Pinned Hugging Face commit. vLLM receives a local snapshot path, so both
    # the vLLM engine and the Transformers copy load exactly this revision.
    hf_revision: str = "6b44a45873b4bbc7dca383922504430dc60eca23"
    model_dir: str = "/models"

    backend: Literal["vllm", "transformers"] = "vllm"
    dtype: Literal["bfloat16", "float16"] = "bfloat16"

    min_pixels: int = Field(default=16 * PIXELS_PER_VISUAL_TOKEN, ge=PIXELS_PER_VISUAL_TOKEN)
    max_pixels: int = Field(default=1960 * PIXELS_PER_VISUAL_TOKEN, ge=PIXELS_PER_VISUAL_TOKEN)

    # Short answers (one referent, a phrase to find) versus dense answers
    # (all instances, all words). Bounds runaway generation per task.
    max_new_tokens_short: int = Field(default=512, ge=16, le=8192)
    max_new_tokens_dense: int = Field(default=2048, ge=16, le=8192)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.0)

    # vLLM engine budget (ignored by the transformers backend).
    gpu_memory_utilization: float = Field(default=0.10, gt=0.0, le=0.95)
    kv_cache_memory_bytes: int = Field(default=2 * 1024**3, ge=256 * 1024**2)
    max_model_len: int = Field(default=4096, ge=2048, le=32768)
    max_num_seqs: int = Field(default=4, ge=1, le=64)
    enforce_eager: bool = False

    # Mask/matte decoding runs on the Transformers copy.
    max_masks: int = Field(default=32, ge=1, le=256)
    empty_cache_after_masks: bool = True

    # Request limits.
    max_body_bytes: int = Field(default=32 * 1024**2, ge=1024)
    max_image_bytes: int = Field(default=24 * 1024**2, ge=1024)
    max_image_pixels: int = Field(default=40_000_000, ge=1024)
    # At most one token per character (dense CJK). Bounded so that the
    # largest prompt (max visual tokens + query + template) always fits
    # max_model_len and vLLM never rejects a validated request.
    max_query_chars: int = Field(default=1000, ge=1)
    max_objects: int = Field(default=300, ge=1)
    max_pending: int = Field(default=16, ge=1)
    request_timeout_seconds: float = Field(default=120.0, gt=0)

    load_in_background: bool = True
    exit_on_load_failure: bool = True

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        # The model runs with trust_remote_code, so its Python comes from the
        # Hub. Only an immutable commit may be loaded; a branch or tag name
        # would let whoever controls the Hub repo change the code we execute.
        if not re.fullmatch(r"[0-9a-f]{40}", self.hf_revision):
            raise ValueError("WEVISONE_HF_REVISION must be a full 40-character Hugging Face commit SHA")
        if self.min_pixels > self.max_pixels:
            raise ValueError("WEVISONE_MIN_PIXELS must not exceed WEVISONE_MAX_PIXELS")
        if self.max_new_tokens_dense >= self.max_model_len:
            raise ValueError("WEVISONE_MAX_NEW_TOKENS_DENSE must be below WEVISONE_MAX_MODEL_LEN")
        worst_prompt = self.max_pixels // PIXELS_PER_VISUAL_TOKEN + self.max_query_chars + PROMPT_OVERHEAD_TOKENS
        if worst_prompt > self.max_model_len:
            raise ValueError(
                f"the largest prompt ({worst_prompt} tokens: visual tokens + WEVISONE_MAX_QUERY_CHARS + "
                f"{PROMPT_OVERHEAD_TOKENS} template) exceeds WEVISONE_MAX_MODEL_LEN={self.max_model_len}"
            )
        return self
