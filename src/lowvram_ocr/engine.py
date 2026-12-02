"""Low-VRAM PaddleOCR-VL local inference wrapper, GPU capability matching, and diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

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


def normalize_device(device: str) -> str:
    """Resolve 'auto'/'cuda' into an explicit torch device string."""
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


def resolve_dtype(
    device: str,
    dtype: str,
    *,
    is_rocm: bool,
    bf16_ok: bool,
    capability: tuple[int, int] | None,
) -> torch.dtype:
    """Pick optimal torch dtype for the active GPU generation or explicit override."""
    if device == "cpu":
        return torch.float32
    if dtype != "auto":
        return _DTYPE_MAP[dtype]
    if is_rocm:
        return torch.bfloat16 if bf16_ok else torch.float16
    major = capability[0] if capability else 0
    if major >= 8 and bf16_ok:
        return torch.bfloat16
    if major >= 7:
        return torch.float16
    return torch.float32


def resolve_attn(device: str, attn: str) -> str:
    """Pick SDPA on GPU and eager on CPU unless explicitly overridden."""
    if attn != "auto":
        return attn
    return "sdpa" if device.startswith("cuda") else "eager"


def _device_index(device: str) -> int:
    if ":" in device:
        return int(device.split(":", 1)[1])
    return 0


def _query_gpu_props(device: str) -> tuple[bool, bool, tuple[int, int] | None, str]:
    if not device.startswith("cuda"):
        return False, False, None, "CPU"
    idx = _device_index(device)
    is_rocm = bool(getattr(torch.version, "hip", None))
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(idx))
    name = torch.cuda.get_device_name(idx)
    return is_rocm, bf16_ok, cap, name


def verify_device_kernel(device: str, torch_dtype: torch.dtype) -> None:
    """Run a tiny matmul to fail fast with a clear wheel-mismatch message before loading weights."""
    if device == "cpu":
        return
    try:
        a = torch.zeros((2, 2), device=device, dtype=torch_dtype)
        _ = a @ a
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        raise RuntimeError(
            f"GPU kernel check failed on {device} ({torch_dtype}): {exc}. "
            "On Linux/WSL2, run `bash scripts/setup_linux.sh` to install the matching PyTorch wheel "
            "(for RTX 50xx / Blackwell sm_120, PyTorch cu128 >= 2.7 is required)."
        ) from exc


def collect_environment_report(
    device: str = "auto",
    dtype: str = "auto",
    attn: str = "auto",
) -> dict:
    """Inspect Python, PyTorch, attached GPUs, poppler tools, and kernel readiness."""
    resolved_dev = normalize_device(device)
    cuda_avail = torch.cuda.is_available()
    gpus: list[dict] = []
    if cuda_avail:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "vram_gb": round(props.total_memory / (1024 ** 3), 2),
                }
            )

    is_rocm, bf16_ok, cap, _ = _query_gpu_props(resolved_dev) if cuda_avail or resolved_dev == "cpu" else (False, False, None, "CPU")
    torch_dtype = resolve_dtype(resolved_dev, dtype, is_rocm=is_rocm, bf16_ok=bf16_ok, capability=cap)
    attn_impl = resolve_attn(resolved_dev, attn)

    kernel_ok = True
    kernel_error = ""
    if resolved_dev.startswith("cuda") and not cuda_avail:
        kernel_ok = False
        kernel_error = "CUDA device requested but torch.cuda.is_available() is False."
    else:
        try:
            verify_device_kernel(resolved_dev, torch_dtype)
        except RuntimeError as exc:
            kernel_ok = False
            kernel_error = str(exc)

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "hip_version": getattr(torch.version, "hip", None),
        "arch_list": torch.cuda.get_arch_list() if cuda_avail else [],
        "gpus": gpus,
        "resolved_device": resolved_dev,
        "resolved_dtype": str(torch_dtype).replace("torch.", ""),
        "resolved_attn": attn_impl,
        "kernel_ok": kernel_ok,
        "kernel_error": kernel_error,
        "pdftoppm": bool(shutil.which("pdftoppm")),
        "pdfimages": bool(shutil.which("pdfimages")),
    }


class OCREngine:
    """Wrapper around local PaddleOCR-VL weights with automatic per-GPU dtype/attention selection."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "auto",
        dtype: str = "auto",
        attn: str = "auto",
        offline: bool = True,
    ) -> None:
        self.model_dir = str(model_dir)
        self.device = normalize_device(device)

        if offline and Path(self.model_dir).exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        is_rocm, bf16_ok, cap, gpu_name = _query_gpu_props(self.device)
        torch_dtype = resolve_dtype(
            self.device,
            dtype,
            is_rocm=is_rocm,
            bf16_ok=bf16_ok,
            capability=cap,
        )
        attn_impl = resolve_attn(self.device, attn)
        verify_device_kernel(self.device, torch_dtype)

        self.dtype_name = str(torch_dtype).replace("torch.", "")
        self.attn_impl = attn_impl
        if self.device.startswith("cuda") and cap is not None:
            self.hardware_summary = f"{self.device} | {gpu_name} (sm_{cap[0]}{cap[1]}) | {self.dtype_name} | {attn_impl}"
        else:
            self.hardware_summary = f"{self.device} | {self.dtype_name} | {attn_impl}"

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
            torch.cuda.reset_peak_memory_stats(self.device)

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
        return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)

    def clear_cache(self) -> None:
        if self.device.startswith("cuda"):
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
