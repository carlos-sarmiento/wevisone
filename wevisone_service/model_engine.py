"""Real runtime: upstream WeVisOne-VL with an in-process vLLM engine.

Upstream's backend="vllm" generates text with vLLM and keeps a Transformers
copy of the model for teacher-forced <OBJ> hidden states, which feed the
9.6M mask decoder. We reuse upstream's model, processor, prompts and
decode_masks unchanged, but build the vLLM engine ourselves so that it
loads the same pinned local snapshot and stays inside the GPU budget.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog
from PIL import Image, ImageDraw

from .config import Settings
from .engine import Job, Prediction
from .protocol import MASK_TASKS, labels_from_query

log = structlog.get_logger()

LIST_TASKS = {"detection", "point"}


def snapshot(settings: Settings) -> str:
    from huggingface_hub import snapshot_download

    target = Path(settings.model_dir) / settings.hf_repo.replace("/", "--") / settings.hf_revision
    if (target / "config.json").is_file() and (target / "mask_decoder.pt").is_file():
        return str(target)
    log.info("model_download_started", repo=settings.hf_repo, revision=settings.hf_revision)
    path = snapshot_download(
        repo_id=settings.hf_repo,
        revision=settings.hf_revision,
        local_dir=str(target),
        token=os.environ.get("HF_TOKEN") or None,
    )
    log.info("model_download_finished", path=path)
    return str(target)


class WeVisOneEngine:
    def __init__(self, settings: Settings) -> None:
        import torch
        from wevisone_vl import WeVisOneVL
        from wevisone_vl.engine import SYSTEM_PROMPT, parse_seg_boxes
        from wevisone_vl.prompts import build_prompt

        self.settings = settings
        self.torch = torch
        self._system_prompt = SYSTEM_PROMPT
        self._parse_seg_boxes = parse_seg_boxes
        self._build_prompt = build_prompt
        path = snapshot(settings)

        self.llm = None
        if settings.backend == "vllm":
            from vllm import LLM, SamplingParams

            self._sampling_cls = SamplingParams
            # Built before the Transformers copy, as upstream does, so vLLM's
            # memory profiling sees an otherwise idle process.
            self.llm = LLM(
                model=path,
                tokenizer=path,
                # vLLM 0.32 removed "slow"; with Transformers 5 the slow and
                # fast loaders resolve to the same Qwen2 tokenizer anyway.
                tokenizer_mode="hf",
                dtype=settings.dtype,
                trust_remote_code=True,
                max_model_len=settings.max_model_len,
                max_num_seqs=settings.max_num_seqs,
                max_num_batched_tokens=settings.max_model_len * 2,
                gpu_memory_utilization=settings.gpu_memory_utilization,
                kv_cache_memory_bytes=settings.kv_cache_memory_bytes,
                enable_prefix_caching=False,
                limit_mm_per_prompt={"image": 1, "video": 0},
                mm_processor_cache_gb=0,
                mm_processor_kwargs={"min_pixels": settings.min_pixels, "max_pixels": settings.max_pixels},
                enforce_eager=settings.enforce_eager,
                seed=0,
            )

        # Transformers copy plus the mask decoder (upstream's own loader).
        self.wv = WeVisOneVL(
            path,
            backend="transformers",
            device="cuda" if torch.cuda.is_available() else "cpu",
            dtype=settings.dtype,
            min_pixels=settings.min_pixels,
            max_pixels=settings.max_pixels,
        )
        self.description = f"{settings.hf_repo}@{settings.hf_revision[:7]} backend={settings.backend}"

    # -- generation -------------------------------------------------------

    def _prompt(self, job: Job) -> str:
        query: Any = labels_from_query(job.query) if job.task in LIST_TASKS else job.query
        return self._build_prompt(job.task, query, image_size=job.image.size)

    def run_batch(self, jobs: list[Job]) -> list[Prediction | Exception]:
        prompts = [self._prompt(job) for job in jobs]
        if self.llm is not None:
            generated = self._generate_vllm(jobs, prompts)
        else:
            generated = [self._generate_hf(job, prompt) for job, prompt in zip(jobs, prompts)]
        outcomes: list[Prediction | Exception] = []
        for job, prompt, (text, n_in, n_out) in zip(jobs, prompts, generated):
            prediction = Prediction(text=text, input_tokens=n_in, output_tokens=n_out)
            try:
                if job.task in MASK_TASKS and "<OBJ>" in text:
                    boxes = self._parse_seg_boxes(text)[: self.settings.max_masks]
                    if boxes:
                        prediction.mask_boxes, prediction.masks = self.wv.decode_masks(
                            job.image, prompt, text, boxes=boxes
                        )
                        self._after_masks()
            except Exception as exc:  # noqa: BLE001 - this job only
                outcomes.append(exc)
                continue
            outcomes.append(prediction)
        return outcomes

    def _generate_vllm(self, jobs: list[Job], prompts: list[str]) -> list[tuple[str, int, int]]:
        requests = []
        params = []
        for job, prompt in zip(jobs, prompts):
            messages = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": [{"type": "image", "image": job.image}, {"type": "text", "text": prompt}]},
            ]
            chat = self.wv.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            requests.append({"prompt": chat, "multi_modal_data": {"image": job.image}})
            params.append(
                self._sampling_cls(
                    max_tokens=job.max_new_tokens,
                    temperature=0.0,
                    repetition_penalty=self.settings.repetition_penalty,
                    skip_special_tokens=False,
                    stop=["<|im_end|>"],
                )
            )
        outputs = self.llm.generate(requests, sampling_params=params, use_tqdm=False)
        results = []
        for output in outputs:
            completion = output.outputs[0] if output.outputs else None
            text = completion.text if completion else ""
            results.append(
                (
                    _clean(text),
                    len(output.prompt_token_ids or []),
                    len(completion.token_ids) if completion else 0,
                )
            )
        return results

    def _generate_hf(self, job: Job, prompt: str) -> tuple[str, int, int]:
        with self.torch.inference_mode():
            inputs = self.wv._inputs(self.wv._messages(job.image, prompt), job.image, generation=True)
            sequences = self.wv.model.generate(
                **inputs,
                max_new_tokens=job.max_new_tokens,
                repetition_penalty=self.settings.repetition_penalty,
                use_cache=True,
                do_sample=False,
            )
        n_in = int(inputs["input_ids"].shape[1])
        new_tokens = sequences[:, n_in:]
        text = self.wv.processor.batch_decode(
            new_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[0]
        return _clean(text), n_in, int(new_tokens.shape[1])

    def _after_masks(self) -> None:
        from . import metrics

        if self.torch.cuda.is_available():
            if self.settings.empty_cache_after_masks:
                self.torch.cuda.empty_cache()
            metrics.GPU_ALLOCATED.set(self.torch.cuda.memory_allocated())
            metrics.GPU_RESERVED.set(self.torch.cuda.memory_reserved())

    # -- warmup -----------------------------------------------------------

    def warmup(self) -> None:
        image = Image.new("RGB", (1920, 1080), (120, 130, 140))
        draw = ImageDraw.Draw(image)
        draw.rectangle((700, 300, 1200, 800), fill=(200, 40, 40))
        from .protocol import fit_pixels

        image = fit_pixels(image, self.settings.max_pixels)
        self.run_batch([Job("referring", "the red square", image, 64)])
        # Exercise the teacher-forced mask path regardless of the answer.
        fake = "<ref>the red square</ref><box><364><277><625><740><OBJ></box>"
        prompt = self._build_prompt("matting", "the red square", image_size=image.size)
        self.wv.decode_masks(image, prompt, fake)
        self._after_masks()


def _clean(text: str) -> str:
    return text.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
