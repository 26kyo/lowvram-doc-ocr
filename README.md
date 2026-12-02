# lowvram-doc-ocr

Low-VRAM (~2.3 GB) local PDF and scanned-image OCR workflow powered by [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL), outputting clean Markdown and LaTeX JSON with resumable checkpoints and pluggable layout profiles.

## Highlights

- **Consumer-GPU friendly**: Runs in `bfloat16` + SDPA + KV cache at **~2.25 GB peak VRAM** (verified across 378 scanned pages on an 8 GB RTX 4060 at **10.52 s/page**, `361/378` balanced LaTeX, `0` garbled characters).
- **Generic by default**: Works out-of-the-box on any `.pdf`, image file, or image directory (`--profile generic`), supporting `ocr`, `formula`, and `ocr+formula` modes with optional `--formula-crop` and `--enhance-faint` gamma darkening.
- **Pluggable layout profiles**: Ships with `generic` and `factor-calendar` (4-strip color-anchored card extractor), or pass any custom `--profile path/to/my_profile.py`.
- **Resumable & auditable**: Streams per-page progress to `pages.jsonl`, compiles `result.json` + `result.md`, and flags unbalanced LaTeX or incomplete pages via `lowvram-ocr audit`.

## Quickstart

### 1. Install dependencies (Linux & WSL2)

Requires Python >= 3.12 and `poppler-utils` (`pdftoppm` / `pdfimages`) for PDF inputs:

```bash
sudo apt install -y poppler-utils
bash scripts/setup_linux.sh
```

`scripts/setup_linux.sh` automatically detects your GPU generation (NVIDIA Pascal through Blackwell RTX 50xx, AMD ROCm, or CPU), installs the matching PyTorch wheel (`cu124`/`cu126`/`cu128`/`rocm6.2`), and runs `lowvram-ocr doctor` to verify GPU kernels.

| Hardware | PyTorch Wheel | Auto Precision (`--dtype auto`) | Notes |
| :--- | :--- | :--- | :--- |
| RTX 50xx (`sm_120`, Blackwell) | `cu128` (`torch >= 2.7`) | `bfloat16` + `sdpa` | Requires host NVIDIA driver CUDA >= 12.8 |
| RTX 30/40, A100, H100, L40S (`sm_80-90`) | `cu124`–`cu128` | `bfloat16` + `sdpa` | ~2.25 GB peak VRAM |
| RTX 20, GTX 16, T4, V100 (`sm_70-75`) | `cu121`–`cu128` | `float16` + `sdpa` | Automatic fp16 without overflow |
| GTX 10xx, P100 (`sm_60-61`) | `cu124` (`torch == 2.6.0`) | `float32` + `sdpa` | Safe fp32 fallback (~4.5 GB VRAM) |
| AMD ROCm (`/dev/kfd`) | `rocm6.2` | `bfloat16` or `float16` | Auto-detected via `rocm-smi` / `/dev/kfd` |
| CPU | `cpu` | `float32` + `eager` | Slow fallback when no GPU is present |

On multi-GPU machines or 4–6 GB cards, pass `--device cuda:1` and/or `--max-width 768`. Run `uv run lowvram-ocr doctor` anytime to inspect active GPUs and kernel status.

### 2. Download PaddleOCR-VL (~2.0 GB)

```bash
uv run python scripts/download_model.py --source modelscope --out models/PaddleOCR-VL
# Or from Hugging Face:
# uv run python scripts/download_model.py --source hf --out models/PaddleOCR-VL
```

### 3. Run OCR

```bash
# Any PDF or image directory (generic profile)
uv run lowvram-ocr run path/to/document.pdf --out out/

# Extract both full-page text and LaTeX formulas (optionally crop formula region)
uv run lowvram-ocr run examples/sample_page.png \
  --out out_demo/ \
  --profile generic \
  --mode ocr+formula \
  --formula-crop 0.14,0.48

# Fixed-layout card profile (e.g. 4-strip color-anchored cards)
uv run lowvram-ocr run path/to/pages/ --out out_cards/ --profile factor-calendar --pages 1-5

# Audit quality & flagged pages
uv run lowvram-ocr audit out_demo/result.json
```

If your model lives outside `./models/PaddleOCR-VL`, pass `--model-dir` or set `LOWVRAM_OCR_MODEL_DIR`.

## Custom Layout Profiles

Pass `--profile path/to/custom.py` where `custom.py` defines `extract_page`:

```python
from pathlib import Path
from lowvram_ocr.engine import OCREngine, crop_and_resize
from lowvram_ocr.profiles.generic import build_generic_record

def extract_page(page: int, img_path: Path, engine: OCREngine, **kwargs) -> dict:
    ...
    return build_generic_record(page=page, source=img_path.name, ocr_text=text, formula_raw=frm, mode="ocr+formula")
```

## Output Schema

Every page in `result.json` follows one consistent contract:

```json
{
  "page": 1,
  "source": "sample_page.png",
  "profile": "generic",
  "title": "Annualized Volatility & Sharpe Ratio",
  "markdown": "...",
  "text": "...",
  "formulas_latex": ["..."],
  "latex_balanced": true,
  "needs_review": false,
  "fields": {"mode": "ocr+formula"}
}
```

See [examples/sample_page.png](examples/sample_page.png), [examples/sample_generic.json](examples/sample_generic.json), [examples/sample_generic.md](examples/sample_generic.md), and [examples/sample_factor_profile.json](examples/sample_factor_profile.json) for real RTX 4060 outputs (synthetic textbook math, zero copyrighted content).

## License

MIT
