"""Zero-GPU unit tests for LaTeX cleaning, input discovery, profiles, and runner."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lowvram_ocr.engine import normalize_device, resolve_attn, resolve_dtype
from lowvram_ocr.input_pages import collect_input_pages, parse_page_spec
from lowvram_ocr.latex_clean import (
    clean_paddle_latex,
    extract_formulas_from_markdown,
    is_latex_balanced,
)
from lowvram_ocr.profiles import resolve_profile
from lowvram_ocr.profiles.factor_calendar import find_card_anchors, parse_strips_to_record
from lowvram_ocr.profiles.generic import build_generic_record
from lowvram_ocr.runner import compile_outputs, summarize_records


class LatexCleanTests(unittest.TestCase):
    def test_clean_paddle_latex_strips_aligned_and_merges_spaced_tokens(self) -> None:
        raw = r"""\[
        \begin{aligned}
        & \operatorname{C o v}(X, Y) = \frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y}) \\
        & S h a r p e = \frac{R_p - R_f}{\sigma_p}
        \end{aligned}
        \]"""
        out = clean_paddle_latex(raw)
        self.assertEqual(
            out,
            [
                r"\Cov(X, Y) = \frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})",
                r"Sharpe = \frac{R_p - R_f}{\sigma_p}",
            ],
        )

    def test_clean_paddle_latex_skips_prose_lines(self) -> None:
        raw = "其中\n① 代表样本均值\n\\mu = \\frac{1}{N} \\sum x_i"
        self.assertEqual(clean_paddle_latex(raw), [r"\mu = \frac{1}{N} \sum x_i"])

    def test_is_latex_balanced(self) -> None:
        self.assertTrue(is_latex_balanced(r"\left( \frac{a}{\{b + c\}} \right)"))
        self.assertFalse(is_latex_balanced(r"\left( \frac{a}{b} "))
        self.assertFalse(is_latex_balanced(r"\frac{a}{b}}"))

    def test_extract_formulas_from_markdown(self) -> None:
        md = "Text\n\n$$a = b + c$$\n\nInline \\(x_t = y_t^2\\) end."
        self.assertEqual(extract_formulas_from_markdown(md), ["a = b + c", "x_t = y_t^2"])


class InputPagesTests(unittest.TestCase):
    def test_parse_page_spec(self) -> None:
        self.assertEqual(parse_page_spec("1, 3, 5-7"), {1, 3, 5, 6, 7})
        with self.assertRaises(ValueError):
            parse_page_spec("10-5")
        with self.assertRaises(ValueError):
            parse_page_spec("0")

    def test_collect_input_pages_natural_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("page-10.png", "page-2.png", "page-1.png", "notes.txt"):
                (root / name).write_bytes(b"stub")
            pages = collect_input_pages(root)
            self.assertEqual([pg for pg, _ in pages], [1, 2, 10])


class ProfilesAndRunnerTests(unittest.TestCase):
    def test_build_generic_record_modes(self) -> None:
        rec = build_generic_record(
            page=1,
            source="doc.png",
            ocr_text="Annualized Volatility\n\nThis metric scales daily standard deviation.",
            formula_raw=r"\sigma_{ann} = \sqrt{252} \cdot \sigma_{daily}",
            mode="ocr+formula",
        )
        self.assertEqual(rec["profile"], "generic")
        self.assertEqual(rec["title"], "Annualized Volatility")
        self.assertTrue(rec["latex_balanced"])
        self.assertFalse(rec["needs_review"])
        self.assertIn("$$\\sigma_{ann} = \\sqrt{252} \\cdot \\sigma_{daily}$$", rec["markdown"])

    def test_find_card_anchors_on_synthetic_card_and_cover(self) -> None:
        card = np.full((1000, 800, 3), 255, dtype=np.uint8)
        card[20:100, :, :] = [210, 40, 40]  # Red header banner
        card[140:170, 100:500, :] = [20, 20, 20]  # Title ink
        card[350:370, 50:120, :] = [225, 130, 45]  # Orange section cue
        has_banner, y_red_end, y_title_end, y_qizhong = find_card_anchors(card)
        self.assertTrue(has_banner)
        self.assertGreater(y_red_end, 95)
        self.assertGreater(y_title_end, y_red_end)
        self.assertGreater(y_qizhong, y_title_end)

        cover = np.full((1000, 800, 3), [200, 30, 30], dtype=np.uint8)
        self.assertEqual(find_card_anchors(cover), (False, 0, 0, 1000))

    def test_parse_strips_to_record_unified_schema(self) -> None:
        rec = parse_strips_to_record(
            page=3,
            date_raw="Jan. | 星期三 | 1月 01",
            title_raw="Sharpe Ratio | 绩效-风险调整类",
            formula_raw=r"SR = \frac{R_p - R_f}{\sigma_p}",
            body_raw="其中\n- Rp 为组合收益\n说明\n衡量单位风险超额收益。\n【参考文献】\nSharpe, W., 1966.",
            source="page-003.jpg",
        )
        self.assertEqual(rec["profile"], "factor-calendar")
        self.assertEqual(rec["fields"]["category"], "绩效-风险调整类")
        self.assertEqual(len(rec["formulas_latex"]), 1)
        self.assertFalse(rec["needs_review"])

    def test_resolve_custom_profile_and_runner_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof_file = root / "custom_prof.py"
            prof_file.write_text("def extract_page(page, img_path, engine, **kw): return {'page': page}\n", encoding="utf-8")
            name, fn = resolve_profile(str(prof_file))
            self.assertEqual(name, "custom_prof")
            self.assertEqual(fn(7, None, None)["page"], 7)

            records = {
                2: {"page": 2, "source": "p2.png", "markdown": "ok " * 20, "text": "ok " * 20, "formulas_latex": [], "latex_balanced": True, "needs_review": False},
                1: {
                    "page": 1,
                    "source": "p1.png",
                    "markdown": "$$x={1$$ " + "note " * 10,
                    "text": "$$x={1$$ " + "note " * 10,
                    "formulas_latex": ["x={1"],
                    "latex_balanced": False,
                    "needs_review": True,
                },
            }
            json_path, md_path = compile_outputs(records, root)
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual([r["page"] for r in loaded], [1, 2])
            self.assertIn("<!-- page 1 (p1.png) -->", md_path.read_text(encoding="utf-8"))
            summary = summarize_records(loaded)
            self.assertEqual(summary["needs_review"], 1)
            self.assertEqual(summary["review_pages"], [(1, ["unbalanced_latex"])])


class RuntimeSelectionTests(unittest.TestCase):
    def test_resolve_dtype_by_gpu_generation(self) -> None:
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=False, bf16_ok=True, capability=(12, 0)), torch.bfloat16)
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=False, bf16_ok=True, capability=(8, 9)), torch.bfloat16)
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=False, bf16_ok=False, capability=(7, 5)), torch.float16)
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=False, bf16_ok=False, capability=(6, 1)), torch.float32)
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=True, bf16_ok=True, capability=(9, 4)), torch.bfloat16)
        self.assertEqual(resolve_dtype("cuda:0", "auto", is_rocm=True, bf16_ok=False, capability=(9, 0)), torch.float16)
        self.assertEqual(resolve_dtype("cuda:0", "fp16", is_rocm=False, bf16_ok=True, capability=(8, 9)), torch.float16)
        self.assertEqual(resolve_dtype("cpu", "auto", is_rocm=False, bf16_ok=False, capability=None), torch.float32)

    def test_resolve_attn_and_device_normalization(self) -> None:
        self.assertEqual(resolve_attn("cuda:0", "auto"), "sdpa")
        self.assertEqual(resolve_attn("cpu", "auto"), "eager")
        self.assertEqual(resolve_attn("cuda:0", "eager"), "eager")
        self.assertEqual(normalize_device("cuda"), "cuda:0")
        self.assertEqual(normalize_device("cuda:2"), "cuda:2")
        self.assertEqual(normalize_device("cpu"), "cpu")


if __name__ == "__main__":
    unittest.main()
