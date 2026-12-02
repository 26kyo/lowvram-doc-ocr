"""Generic layout-agnostic OCR + optional formula extraction profile."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from PIL import Image

from ..engine import OCREngine, crop_and_resize
from ..latex_clean import clean_paddle_latex, extract_formulas_from_markdown, is_latex_balanced


def _derive_title(markdown: str, page: int) -> str:
    for line in markdown.splitlines():
        cleaned = re.sub(r"^#+\s*", "", line).strip("* ").strip()
        if cleaned and not cleaned.startswith("$$"):
            return cleaned[:80]
    return f"Page {page}"


def build_generic_record(
    page: int,
    source: str,
    ocr_text: str,
    formula_raw: str = "",
    mode: str = "ocr",
) -> dict:
    """Assemble generic OCR and formula outputs into the unified page record schema."""
    ocr_clean = ocr_text.strip()
    if mode == "formula":
        formulas = clean_paddle_latex(formula_raw)
        markdown = "\n\n".join(f"$${f}$$" for f in formulas) or formula_raw.strip()
    elif mode == "ocr+formula":
        formulas = clean_paddle_latex(formula_raw) or extract_formulas_from_markdown(ocr_clean)
        if formulas and "$$" not in ocr_clean and r"\[" not in ocr_clean:
            formula_block = "\n\n".join(f"$${f}$$" for f in formulas)
            markdown = f"{ocr_clean}\n\n### Formulas\n\n{formula_block}".strip()
        else:
            markdown = ocr_clean
    else:
        markdown = ocr_clean
        formulas = extract_formulas_from_markdown(markdown)

    balanced = all(is_latex_balanced(f) for f in formulas) if formulas else True
    needs_review = (not balanced) or ("\ufffd" in markdown) or (len(markdown.strip()) < 20)

    return {
        "page": page,
        "source": source,
        "profile": "generic",
        "title": _derive_title(markdown, page),
        "markdown": markdown,
        "text": ocr_clean or markdown,
        "formulas_latex": formulas,
        "latex_balanced": balanced,
        "needs_review": needs_review,
        "fields": {"mode": mode},
    }


def extract_page(
    page: int,
    img_path: Path,
    engine: OCREngine,
    *,
    mode: str = "ocr",
    enhance_faint: bool = False,
    max_width: int = 1024,
    formula_crop: tuple[float, float] | None = None,
) -> dict:
    """Extract a general document page using PaddleOCR-VL without color/template assumptions."""
    arr = np.asarray(Image.open(img_path).convert("RGB"))
    h = arr.shape[0]
    gamma = 1.8 if enhance_faint else 1.0

    ocr_text = ""
    if mode in ("ocr", "ocr+formula"):
        full_im = crop_and_resize(arr, 0, h, max_w=max_width, gamma=gamma, gamma_from_ratio=0.0)
        ocr_text = engine.infer(full_im, "OCR:", max_new_tokens=1536)

    formula_raw = ""
    if mode in ("formula", "ocr+formula"):
        y0 = int(h * formula_crop[0]) if formula_crop else 0
        y1 = int(h * formula_crop[1]) if formula_crop else h
        frm_im = crop_and_resize(arr, y0, y1, max_w=max_width, gamma=1.0)
        formula_raw = engine.infer(frm_im, "Formula Recognition:", max_new_tokens=512)

    return build_generic_record(
        page=page,
        source=img_path.name,
        ocr_text=ocr_text,
        formula_raw=formula_raw,
        mode=mode,
    )
