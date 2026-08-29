from __future__ import annotations

import time
from pathlib import Path


class Qwen3VLBackend:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        *,
        max_image_tokens: int = 640,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("install ClaimLens dependencies before loading the VLM") from exc
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.size = {
                "longest_edge": max_image_tokens * 32 * 32,
                "shortest_edge": 128 * 32 * 32,
            }
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
        self.model.eval()

    def generate(
        self,
        visual_sources: list[tuple[str, Path]],
        prompt: str,
        *,
        max_new_tokens: int = 500,
        seed: int = 0,
    ) -> tuple[str, float]:
        self.torch.manual_seed(seed)
        content = []
        for source_id, path in visual_sources:
            content.append({"type": "text", "text": f"Visual source {source_id}:"})
            resolved = path.resolve()
            if not resolved.is_file():
                raise ValueError(f"image source does not exist: {resolved}")
            # Transformers 4.57 accepts absolute local paths here, but not file:// URIs.
            content.append({"type": "image", "image": str(resolved)})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        latency = time.perf_counter() - started
        trimmed = [output[len(source) :] for source, output in zip(inputs.input_ids, generated)]
        text = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return text, latency
