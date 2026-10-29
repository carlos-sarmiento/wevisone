from __future__ import annotations

import numpy as np

from wevisone_service.config import Settings
from wevisone_service.engine import Job, Prediction

CANNED = {
    "detection": "<ref>car</ref><box><100><200><300><400>,<500><500><700><800></box><ref>person</ref><box><10><20><30><90></box>",
    "point": "<ref>cup</ref><point><500><250>,<10><20></point>",
    "count_box": "<ref>car</ref><box><0><0><100><100>,<200><200><300><300>,<400><400><500><500></box>",
    "count_point": "<ref>car</ref><point><50><50>,<250><250></point>",
    "ocr": "<ref>OPEN</ref><polygon><100><100><300><100><300><200><100><200></polygon><ref>24h</ref><box><400><400><600><500></box>",
    "ocr_grounding": "<ref>OPEN</ref><box><100><100><300><200></box>",
    "segmentation": "<ref>dog</ref><box><250><250><750><750><OBJ></box>",
    "matting": "<ref>dog</ref><box><250><250><750><750><OBJ></box>",
}


class FakeEngine:
    description = "fake"

    def __init__(self, settings: Settings | None = None) -> None:
        self.batches: list[int] = []
        self.jobs: list[Job] = []

    def warmup(self) -> None:
        pass

    def run_batch(self, jobs: list[Job]) -> list[Prediction]:
        self.batches.append(len(jobs))
        self.jobs.extend(jobs)
        out = []
        for job in jobs:
            if job.task == "referring":
                text = "None" if "unicorn" in job.query else "<ref>the dog</ref><box><250><250><750><750></box>"
            else:
                text = CANNED[job.task]
            prediction = Prediction(text=text, input_tokens=1000, output_tokens=20)
            if job.task in {"segmentation", "matting"}:
                w, h = job.image.size
                mask = np.zeros((h, w), dtype=np.float32)
                mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 0.9
                prediction.mask_boxes = [[0.25, 0.25, 0.75, 0.75]]
                prediction.masks = [mask]
            out.append(prediction)
        return out
