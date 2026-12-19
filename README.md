# WeVisOne

A self-hosted, OpenAI Responses-shaped perception service for
[WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL): detection, referring
(with reliable "not there"), pointing, counting, scene OCR, segmentation and
alpha matting.

One request = one image = one task. No streaming, storage or conversation state.

It has no authentication; see [Security model](#security-model).

## Quick start

Needs Docker, an NVIDIA GPU with the NVIDIA Container Toolkit, and network
access to Docker Hub, GitHub and Hugging Face. The image is large (about
34 GB) because it builds on the public `vllm/vllm-openai` image.

```sh
git clone https://github.com/carlos-sarmiento/wevisone.git
cd wevisone
docker build -t wevisone .
mkdir -p models cache
docker run --rm --name wevisone --gpus all --read-only --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8000:8000 \
  -v "$PWD/models:/models" -v "$PWD/cache:/cache" \
  wevisone
```

The first start downloads the pinned model snapshot into `models/`, then
loads and warms up; `GET /readyz` returns 200 when it is ready. Then, from
another shell, check readiness and run the bundled smoke test, which sends a
synthetic image through the API:

```sh
curl -fsS http://127.0.0.1:8000/readyz
docker exec wevisone python3 smoke_test.py
```

To build on another vLLM runtime image, pass
`--build-arg BASE_IMAGE=...`; it must provide the versions described under
[Runtime](#runtime).

## Request

```python
import json

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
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

The image builds on a vLLM runtime image, by default the public
[`vllm/vllm-openai:v0.32.0`](https://hub.docker.com/r/vllm/vllm-openai)
(vLLM 0.32, torch 2.13, Transformers 5), set with the `BASE_IMAGE` build
argument. Several vLLM services on one host can share that base, so CUDA,
torch, vLLM and Transformers are stored once. The image adds only the service
code and the few libraries the runtime lacks, holding every runtime package at
its version. `wevisone-vl` is installed without its own pins (torch 2.11,
vLLM 0.23), from a pinned upstream commit whose archive SHA-256 is checked
(`WEVISONE_VL_REF` and `WEVISONE_VL_SHA256` in the Dockerfile; update both).

The model loads with `trust_remote_code`, so its Python comes from the
Hugging Face repo. `WEVISONE_HF_REVISION` must be a full 40-character commit
SHA; a branch or tag name fails at startup.

Upstream's `vllm` backend generates text with vLLM and keeps a Transformers copy
of the model for teacher-forced `<OBJ>` hidden states, which feed the 9.6M
mask decoder. This service reuses upstream's model, prompts and
`decode_masks` unchanged, but builds the vLLM engine itself so that both copies
load one pinned local snapshot (`WEVISONE_HF_REVISION`) and vLLM uses a fixed
KV budget (`WEVISONE_KV_CACHE_MEMORY_BYTES`, `WEVISONE_MAX_NUM_SEQS=4`).
Expect GPU memory of about twice the bf16 weights plus the KV budget.
`WEVISONE_BACKEND=transformers` drops the vLLM copy (lower memory, slower).

A single GPU worker thread owns all model work. Requests that queue while it
is busy are batched together for vLLM, up to `max_num_seqs`. A request that
times out before the worker starts it is dropped and frees its queue slot at
once; work already on the GPU runs to completion.

All configuration is `WEVISONE_*` (see `wevisone_service/config.py`); invalid
values fail at startup. Weights download once into `/models`; every other
writable path is under `/cache`, so the image runs read-only as any uid:gid.

Endpoints: `POST /v1/responses`, `GET /v1/models`, `/livez`, `/readyz`
(200 after load and warmup) and `/metrics` (Prometheus).
`GET`/`HEAD /.well-known/openapi.json` serves the public OpenAPI document for
them; other methods answer 405.

## Security model

The service does no authentication or authorization, and every endpoint,
including `/metrics` and the OpenAPI document, is open to anyone who can
reach the port. It listens on `0.0.0.0:8000` inside the container
(`WEVISONE_HOST`, `WEVISONE_PORT`). Publish the port only on a trusted
interface, as the quick start does with `127.0.0.1`, or put it behind a
reverse proxy or OpenAI-compatible gateway that authenticates callers. Never
expose it directly to the internet: each request spends GPU time.

The model is loaded with `trust_remote_code=True` from the Hugging Face
revision pinned in `WEVISONE_HF_REVISION`. If you change `WEVISONE_HF_REPO` or
the revision, review the code that repository ships. `HF_TOKEN` is read from
the environment only if the model repository needs it.

## Development

```sh
uv sync --frozen --group dev   # light deps only; no torch/vLLM
uv run pytest -q               # validation, result shape, OpenAI SDK parsing
```

Against a running service (`OPENAI_API_KEY` is only needed when a gateway
in front of the service checks it):

```sh
python3 smoke_test.py --url http://127.0.0.1:8000                     # in the container
OPENAI_API_KEY=unused uv run scripts/acceptance.py --base-url http://127.0.0.1:8000/v1 --photo ...
OPENAI_API_KEY=unused uv run scripts/bench.py --base-url http://127.0.0.1:8000/v1 --photo ...   # p50/p95
```

## Licence

WeVisOne is licensed under the GNU Affero General Public License v3.0 or
later (`AGPL-3.0-or-later`); see [LICENSE](LICENSE). Copyright Carlos G.
Sarmiento.

The WeVisOne-VL code ([Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL))
and model weights ([tencent/WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B))
are Apache-2.0 and are not part of this repository: the code is fetched when
the image is built and the weights when the service first starts. The base
image and the libraries the image installs keep their own licences.
