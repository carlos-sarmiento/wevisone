# WeVisOne

Private, OpenAI Responses-shaped perception service for
[WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL): detection, referring
(with reliable "not there"), pointing, counting, scene OCR, segmentation and
alpha matting. It has no authentication: run it behind an OpenAI-compatible
gateway (for example at `https://gateway.example/v1/responses`) and never
expose it publicly.

One request = one image = one task. No streaming, storage or conversation state.

## Request

```python
from openai import OpenAI

client = OpenAI(base_url="https://gateway.example/v1")
response = client.responses.create(
    model="wevisone-vl-4b",
    input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/jpeg;base64,..."},
        {"type": "input_text", "text": "car, person"},
    ]}],
    metadata={"task": "detection"},
)
result = json.loads(response.output_text)
```

- `input`: exactly one user message with exactly one `input_image` (a
  base64 `data:image/...` URL; remote URLs and `file_id` are rejected) and at
  most one `input_text`, the query.
- `metadata.task` (required): `detection` and `point` take a comma-separated
  category list; `referring`, `segmentation` and `matting` take one referring
  expression; `count_box` / `count_point` take a category; `ocr_grounding` takes
  the text to find; `ocr` takes no query.
- `metadata.max_pixels` (optional, a string as the Responses API requires):
  lowers the pixel budget below the default of 1,960 visual tokens
  (2,007,040 pixels). Larger images are downscaled; coordinates are always
  returned in the original image space.
- `store`, `user`, `temperature`, `max_output_tokens` and
  `text.format` (`text` / `json_object`) are accepted and ignored; decoding is
  greedy, as in the paper.
- Rejected with a 400 OpenAI error object: `stream: true`, `tools`,
  `previous_response_id`, `background`, multiple images, a missing or
  unknown task, non-data-URL images and oversized bodies or images.

## Result (`response.output_text`)

```json
{"task": "detection", "found": true, "image": {"width": 1920, "height": 1080},
 "objects": [{"label": "car", "box": [192.0, 216.0, 576.0, 432.0], "box_norm": [100, 200, 300, 400]}]}
```

- `box` is `[x1, y1, x2, y2]` in original pixels; `box_norm` is the model's 0-1000 bins.
- Points: `point` / `point_norm`. OCR: `text` (and `polygon` when the model emits one).
- Counting adds `count`.
- Segmentation adds `mask_rle` (COCO RLE, decode with `pycocotools.mask.decode`).
  Matting adds `alpha_png_b64`, a full-size 8-bit grayscale PNG.
- An absent target gives `found: false, objects: []`; it is never an error.

## Runtime

The image builds on a shared vLLM runtime image
(`vllm-base`, set with the `BASE_IMAGE` build argument), so CUDA, torch,
vLLM and Transformers are stored once on the host. It adds only the service
code and the few libraries the runtime lacks, holding every runtime package at
its version. `wevisone-vl` is installed without its own pins (torch 2.11,
vLLM 0.23).

Upstream's `vllm` backend generates text with vLLM and keeps a Transformers copy
of the model for teacher-forced `<OBJ>` hidden states, which feed the 9.6M
mask decoder. This service reuses upstream's model, prompts and
`decode_masks` unchanged, but builds the vLLM engine itself so that both copies
load one pinned local snapshot (`WEVISONE_HF_REVISION`) and vLLM uses a fixed
KV budget (`WEVISONE_KV_CACHE_MEMORY_BYTES`, `WEVISONE_MAX_NUM_SEQS=4`).
Expect GPU memory of about twice the bf16 weights plus the KV budget.
`WEVISONE_BACKEND=transformers` drops the vLLM copy (lower memory, slower).

A single GPU worker thread owns all model work. Requests that queue while it
is busy are batched together for vLLM, up to `max_num_seqs`.

All configuration is `WEVISONE_*` (see `wevisone_service/config.py`); invalid
values fail at startup. Weights download once into `/models`; every other
writable path is under `/cache`, so the image runs read-only as any uid:gid.

Endpoints: `POST /v1/responses`, `GET /v1/models`, `/livez`, `/readyz`
(200 after load and warmup) and `/metrics` (Prometheus).
`GET`/`HEAD /.well-known/openapi.json` serves the public OpenAPI document for
them; other methods answer 405.

## Development

```sh
uv sync --frozen --group dev   # light deps only; no torch/vLLM
uv run pytest -q               # validation, result shape, OpenAI SDK parsing
```

Against a running service:

```sh
python smoke_test.py --url http://127.0.0.1:18310                 # in the container
uv run scripts/acceptance.py --base-url https://gateway.example/v1 --photo ... # via a gateway
uv run scripts/bench.py --base-url https://gateway.example/v1 --photo ...      # p50/p95
```
