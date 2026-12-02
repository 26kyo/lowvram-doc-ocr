"""4-strip color-anchored layout profile for the Quant Factor Calendar."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from PIL import Image

from ..engine import OCREngine, crop_and_resize
from ..latex_clean import clean_paddle_latex, is_latex_balanced

_DATE_CUE_RE = re.compile(
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d+\s*月|星期[一二三四五六日天]|正|腊|冬|闰|初[一二三四五六七八九十]|廿|卅)"
)
_CATEGORY_RE = re.compile(
    r"^(?:[\w\u4e00-\u9fff]+[-—–][\w\u4e00-\u9fff]*(?:类|因子|注意力|溢出|动量|分布|流动性|波动率|风险|估值|成长|质量|反转|情绪)[\w\u4e00-\u9fff]*)$"
)


def find_card_anchors(arr: np.ndarray) -> tuple[bool, int, int, int]:
    """Locate red header banner, title-end whitespace, and warm-orange '其中' heading."""
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)

    red_mask = (r > 150) & (r - g > 60) & (r - b > 60)
    red_rows = np.where(red_mask[: int(h * 0.35), :].mean(axis=1) > 0.30)[0]
    if len(red_rows) == 0 or red_mask[int(h * 0.35) : int(h * 0.75), :].mean() > 0.12:
        return False, 0, 0, h
    y_red_end = min(h - 1, int(red_rows[-1]) + 5)

    orange_mask = (r > 155) & (g > 65) & (g < 220) & (r - b > 35) & (r - g < 115)
    left_orange = orange_mask[:, int(w * 0.04) : int(w * 0.32)].sum(axis=1)
    search_start = y_red_end + int(h * 0.105)
    cand = np.where(left_orange[search_start : int(h * 0.80)] >= 6)[0]
    y_qizhong = (search_start + int(cand[0]) - 15) if len(cand) else int(h * 0.52)

    gray = arr.mean(axis=2)
    dark_row = (gray[:, int(w * 0.08) : int(w * 0.92)] < 200).mean(axis=1)
    y_title_end = min(y_qizhong - 20, y_red_end + int(h * 0.095))
    for y in range(y_red_end + int(h * 0.07), min(y_qizhong - 20, y_red_end + int(h * 0.16))):
        if dark_row[y : y + 14].max() < 0.004:
            y_title_end = y + 7
            break

    y_title_end = max(y_red_end + 40, min(y_title_end, y_qizhong - 10))
    return True, y_red_end, y_title_end, y_qizhong


def _clean_date_text(hdr_raw: str) -> str:
    parts: list[str] = []
    seen_solar_day = False
    for raw_line in hdr_raw.splitlines():
        ln = raw_line.strip()
        if not ln or "日期" in ln or "事件" in ln:
            continue
        for seg in [p.strip() for p in ln.split("|") if p.strip()]:
            if not _DATE_CUE_RE.search(seg) and not re.fullmatch(r"\d{1,2}", seg):
                continue
            if re.search(r"\d+\s*月", seg):
                if seen_solar_day:
                    return " | ".join(parts)
                seen_solar_day = True
            if seg not in parts:
                parts.append(seg)
    return " | ".join(parts)


def _clean_title_category(title_raw: str, body_lines: list[str]) -> tuple[str, str]:
    title_parts: list[str] = []
    category = ""
    raw_segs = [
        seg.strip("* ")
        for ln in title_raw.splitlines()
        for seg in re.sub(r"^#+\s*", "", ln).split("|")
        if seg.strip("* ")
    ]
    for c in raw_segs:
        if "日期" in c or _DATE_CUE_RE.fullmatch(c):
            continue
        if _CATEGORY_RE.search(c) or (re.search(r"[-—–]", c) and ("因子" in c or c.endswith("类")) and len(c) <= 22):
            category = c
        else:
            title_parts.append(c)
    title = "".join(title_parts) if len(title_parts) > 1 and title_parts[1].startswith(("(", "（")) else " ".join(title_parts)
    if not category:
        for ln in body_lines[:5]:
            c = re.sub(r"^#+\s*", "", ln).strip("* ")
            if (_CATEGORY_RE.search(c) or ("-" in c and c.endswith("类"))) and c != title:
                category = c
                break
    return title.strip(), category


def _section_slice(lines: list[str], start_pat: str, end_pats: tuple[str, ...]) -> str:
    start_idx = next((i for i, ln in enumerate(lines) if re.search(start_pat, ln)), None)
    if start_idx is None:
        return ""
    end_idx = len(lines)
    for j in range(start_idx + 1, len(lines)):
        if any(re.search(ep, lines[j]) for ep in end_pats):
            end_idx = j
            break
    head_rem = re.sub(start_pat, "", lines[start_idx]).strip(" :：—-】")
    seg_lines = ([head_rem] if head_rem else []) + [ln for ln in lines[start_idx + 1 : end_idx] if ln]
    return "\n".join(seg_lines).strip()


def parse_strips_to_record(
    page: int,
    date_raw: str,
    title_raw: str,
    formula_raw: str,
    body_raw: str,
    source: str = "",
) -> dict:
    """Assemble 4-strip outputs into the unified OCR schema with calendar fields."""
    body_clean = body_raw.strip()
    lines = [ln.strip() for ln in body_clean.splitlines()]
    non_empty = [ln for ln in lines if ln]

    date_str = _clean_date_text(date_raw)
    title, category = _clean_title_category(title_raw, non_empty)
    formulas = clean_paddle_latex(formula_raw)

    def_block = _section_slice(lines, r"^(?:[#>\-\s—]*其中)\b[:：]?", (r"^(?:[#>\-\s—]*说明)\b", r"参考文献"))
    definitions = [re.sub(r"^[-*•]\s*", "", ln).strip() for ln in def_block.splitlines() if ln.strip()]
    explanation = _section_slice(lines, r"^(?:[#>\-\s—]*说明)\b[:：]?", (r"参考文献",))
    reference = _section_slice(lines, r"^(?:[#>\-\s—]*【?\s*参考文献\s*】?)\s*[:：]?", ())

    sections: list[str] = []
    md_sections: list[str] = []
    if date_str:
        sections.append(date_str)
        md_sections.append(f"*{date_str}*")
    if title:
        heading = f"{title} [{category}]" if category else title
        sections.append(heading)
        md_sections.append(f"## {heading}")
    if formulas:
        frm_block = "\n".join(f"$${f}$$" for f in formulas)
        sections.append(frm_block)
        md_sections.append(frm_block)
    if definitions:
        sections.append("其中\n" + "\n".join(definitions))
        md_sections.append("### 其中\n\n" + "\n".join(f"- {d}" for d in definitions))
    if explanation:
        sections.append("说明\n" + explanation)
        md_sections.append("### 说明\n\n" + explanation)
    if reference:
        sections.append("【参考文献】\n" + reference)
        md_sections.append("### 参考文献\n\n" + reference)

    full_text = "\n\n".join(sections).strip() or body_clean
    markdown = "\n\n".join(md_sections).strip() or body_clean
    balanced = all(is_latex_balanced(f) for f in formulas) if formulas else True
    has_garbled = "\ufffd" in full_text
    needs_review = (not balanced) or has_garbled or (bool(date_str) and not formulas and bool(definitions)) or (len(full_text) < 40)

    return {
        "page": page,
        "source": source,
        "profile": "factor-calendar",
        "title": title or f"Page {page}",
        "markdown": markdown,
        "text": full_text,
        "formulas_latex": formulas,
        "latex_balanced": balanced,
        "needs_review": needs_review,
        "fields": {
            "date": date_str,
            "category": category,
            "definitions": definitions,
            "explanation": explanation,
            "reference": reference,
        },
    }


def extract_page(
    page: int,
    img_path: Path,
    engine: OCREngine,
    *,
    mode: str = "ocr",
    enhance_faint: bool = True,
    max_width: int = 1000,
    formula_crop: tuple[float, float] | None = None,
) -> dict:
    """Extract one calendar page using 4 color-anchored strips (or 1 pass for covers)."""
    del mode, max_width, formula_crop
    arr = np.asarray(Image.open(img_path).convert("RGB"))
    has_banner, y_red_end, y_title_end, y_qizhong = find_card_anchors(arr)

    if not has_banner:
        cover_im = crop_and_resize(arr, 0, arr.shape[0], max_w=900)
        cover_txt = engine.infer(cover_im, "OCR:", max_new_tokens=256)
        first_line = next((ln.strip() for ln in cover_txt.splitlines() if ln.strip()), f"Page {page}")
        return {
            "page": page,
            "source": img_path.name,
            "profile": "factor-calendar",
            "title": first_line[:40],
            "markdown": cover_txt,
            "text": cover_txt,
            "formulas_latex": [],
            "latex_balanced": True,
            "needs_review": len(cover_txt) < 10,
            "fields": {
                "date": "",
                "category": "封面/目录",
                "definitions": [],
                "explanation": "",
                "reference": "",
            },
        }

    date_raw = engine.infer(crop_and_resize(arr, 0, y_red_end, max_w=760), "OCR:", max_new_tokens=48)
    title_raw = engine.infer(crop_and_resize(arr, y_red_end, y_title_end, max_w=900), "OCR:", max_new_tokens=64)
    formula_raw = engine.infer(
        crop_and_resize(arr, y_title_end, y_qizhong, max_w=1000),
        "Formula Recognition:",
        max_new_tokens=384,
    )
    body_raw = engine.infer(
        crop_and_resize(
            arr,
            0,
            arr.shape[0],
            max_w=760,
            gamma=2.2 if enhance_faint else 1.0,
            gamma_from_ratio=0.84,
        ),
        "OCR:",
        max_new_tokens=1152,
    )
    return parse_strips_to_record(page, date_raw, title_raw, formula_raw, body_raw, source=img_path.name)
