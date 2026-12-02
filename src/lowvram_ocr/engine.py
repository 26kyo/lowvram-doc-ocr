"""Low-VRAM PaddleOCR-VL local inference wrapper and image crop helper."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def crop_and_resize(
    arr: np.ndarray,
    y0: int,
    y1: int,
    max_w: int = 1024,
    gamma: float = 1.0,
    gamma_from_ratio: float = 0.0,
) -> Image.Image:
    """Crop vertical slice [y0, y1), optionally darken faint text via gamma, and cap width."""
    h = arr.shape[0]
    sub = arr[max(0, y0) : min(h, y1), :, :].copy()
    if gamma > 1.0 and sub.shape[0] > 40:
        sub_f = sub.astype(np.float32)
        cut = min(sub_f.shape[0] - 1, max(0, int(sub_f.shape[0] * gamma_from_ratio)))
        norm = np.clip(sub_f[cut:] / 245.0, 0.0, 1.0)
        sub_f[cut:] = np.clip((norm ** gamma) * 255.0, 0, 255)
        sub = sub_f.astype(np.uint8)
    im = Image.fromarray(sub, mode="RGB")
    if im.width > max_w:
        im = im.resize((max_w, max(1, round(im.height * max_w / im.width))), Image.Resampling.LANCZOS)
    return im


class OCREngine:
    """Wrapper around local PaddleOCR-VL weights using ~2.2-2.5 GB VRAM in bfloat16."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "auto",
        dtype: str = "bf16",
        offline: bool = True,
    ) -> None:
        self.model_dir = str(model_dir)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if offline and Path(self.model_dir).exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        torch_dtype = torch.float32 if self.device == "cpu" else _DTYPE_MAP[dtype]
        attn_impl = "sdpa" if self.device.startswith("cuda") else "eager"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
            dtype=torch_dtype,
            attn_implementation=attn_impl,
        ).to(self.device).eval()
        self.model.config.use_cache = True
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.use_cache = True
        self.processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)

        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    def infer(self, img: Image.Image, prompt: str, max_new_tokens: int = 1024) -> str:
        """Run deterministic PaddleOCR-VL inference on an RGB image."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.05,
            )
        return self.processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

    def peak_vram_gb(self) -> float:
        if not self.device.startswith("cuda"):
            return 0.0
        return torch.cuda.max_memory_allocated() / (1024 ** 3)

    def clear_cache(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
