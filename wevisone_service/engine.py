"""Engine contract shared by the real model runtime and the test fake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Job:
    task: str
    query: str
    # Already resized to the request's pixel budget.
    image: Image.Image
    max_new_tokens: int


@dataclass
class Prediction:
    text: str
    input_tokens: int
    output_tokens: int
    # Normalized [x1, y1, x2, y2] boxes (0-1) and probability maps at
    # job.image size, one per <OBJ> token, for segmentation and matting.
    mask_boxes: list[list[float]] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)


class Engine(Protocol):
    description: str

    def run_batch(self, jobs: list[Job]) -> list[Prediction | Exception]:
        """One outcome per job, in order. Return an exception for a job that
        failed on its own; raise only when the whole batch failed."""
        ...

    def warmup(self) -> None: ...
