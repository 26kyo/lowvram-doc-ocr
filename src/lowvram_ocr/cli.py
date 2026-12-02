"""Command-line interface for lowvram-doc-ocr."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .engine import collect_environment_report
from .profiles import PROFILES
from .runner import load_records_file, run_pipeline, summarize_records


def _parse_crop(spec: str | None) -> tuple[float, float] | None:
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--formula-crop must be 'y0,y1' normalized ratios in [0, 1]")
    y0, y1 = float(parts[0]), float(parts[1])
    if not (0.0 <= y0 < y1 <= 1.0):
        raise argparse.ArgumentTypeError("--formula-crop requires 0.0 <= y0 < y1 <= 1.0")
    return (y0, y1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lowvram-ocr",
        description="Low-VRAM (~2.3 GB) local PDF/image OCR to Markdown & LaTeX JSON using PaddleOCR-VL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run OCR extraction on an image, image directory, or PDF.")
    run_p.add_argument("input", type=Path, help="Path to a PDF, image file, or directory of page images.")
    run_p.add_argument("--out", type=Path, default=Path("out"), help="Output directory (default: out/).")
    run_p.add_argument(
        "--model-dir",
        default=os.environ.get("LOWVRAM_OCR_MODEL_DIR", "models/PaddleOCR-VL"),
        help="Local path or HF model ID for PaddleOCR-VL (default: $LOWVRAM_OCR_MODEL_DIR or models/PaddleOCR-VL).",
    )
    run_p.add_argument(
        "--profile",
        default="generic",
        help=f"Built-in profile ({', '.join(sorted(PROFILES))}) or path to custom .py profile.",
    )
    run_p.add_argument("--mode", choices=("ocr", "formula", "ocr+formula"), default="ocr")
    run_p.add_argument(
        "--formula-crop",
        default=None,
        help="Optional normalized vertical region 'y0,y1' (e.g. 0.15,0.50) for Formula Recognition.",
    )
    run_p.add_argument("--pages", default=None, help="1-based page filter, e.g. '1,3,10-12'.")
    run_p.add_argument("--enhance-faint", action="store_true", help="Apply gamma darkening for faint text.")
    run_p.add_argument("--max-width", type=int, default=1024, help="Max image width fed to model (default: 1024).")
    run_p.add_argument("--pdf-engine", choices=("pdftoppm", "pdfimages"), default="pdftoppm")
    run_p.add_argument("--dpi", type=int, default=200, help="DPI when rasterizing PDFs with pdftoppm.")
    run_p.add_argument("--device", default="auto", help="Torch device: auto, cuda, cuda:N, or cpu.")
    run_p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    run_p.add_argument("--attn", choices=("auto", "sdpa", "eager"), default="auto")
    run_p.add_argument("--overwrite", action="store_true", help="Ignore pages.jsonl checkpoint and rerun.")

    audit_p = sub.add_parser("audit", help="Inspect quality metrics and pages flagged for review.")
    audit_p.add_argument("path", type=Path, help="Path to result.json or pages.jsonl.")

    doc_p = sub.add_parser("doctor", help="Check Python, PyTorch, GPU compatibility, and Poppler tools.")
    doc_p.add_argument("--device", default="auto", help="Torch device to verify (default: auto).")
    doc_p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    doc_p.add_argument("--attn", choices=("auto", "sdpa", "eager"), default="auto")

    sub.add_parser("profiles", help="List built-in layout profiles and custom plugin contract.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        run_pipeline(
            args.input,
            out_dir=args.out,
            model_dir=args.model_dir,
            profile=args.profile,
            mode=args.mode,
            formula_crop=_parse_crop(args.formula_crop),
            pages_spec=args.pages,
            enhance_faint=args.enhance_faint,
            max_width=args.max_width,
            pdf_engine=args.pdf_engine,
            dpi=args.dpi,
            device=args.device,
            dtype=args.dtype,
            attn=args.attn,
            overwrite=args.overwrite,
        )
        return 0

    if args.command == "audit":
        records = load_records_file(args.path)
        summary = summarize_records(records)
        print(
            f"total={summary['total']} with_formulas={summary['with_formulas']} "
            f"balanced={summary['balanced']}/{summary['total']} needs_review={summary['needs_review']}"
        )
        for pg, reasons in summary["review_pages"]:
            print(f"  page {pg:03d}: {', '.join(reasons)}")
        return 0

    if args.command == "doctor":
        rep = collect_environment_report(device=args.device, dtype=args.dtype, attn=args.attn)
        print(f"Python: {rep['python']} | PyTorch: {rep['torch']} | CUDA: {rep['cuda_version']} | ROCm: {rep['hip_version']}")
        print(f"Poppler: pdftoppm={rep['pdftoppm']} pdfimages={rep['pdfimages']}")
        if rep["gpus"]:
            for g in rep["gpus"]:
                print(f"GPU[{g['index']}]: {g['name']} (sm_{g['capability'].replace('.', '')}, {g['vram_gb']} GB)")
        else:
            print("GPU: none detected (running CPU fallback)")
        print(f"Selected: device={rep['resolved_device']} dtype={rep['resolved_dtype']} attn={rep['resolved_attn']}")
        print(f"Kernel check: {'PASS' if rep['kernel_ok'] else 'FAIL'}")
        if rep["kernel_error"]:
            print(f"Error: {rep['kernel_error']}")
        return 0 if rep["kernel_ok"] else 1

    if args.command == "profiles":
        print("Built-in profiles:")
        for name in sorted(PROFILES):
            print(f"  - {name}")
        print("\nCustom profile: pass --profile path/to/my_profile.py exposing:")
        print("  def extract_page(page: int, img_path: Path, engine: OCREngine, **kwargs) -> dict")
        return 0

    return 1
