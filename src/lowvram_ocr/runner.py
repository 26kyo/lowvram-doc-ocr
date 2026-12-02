"""Resumable pipeline runner, output compilation, and quality audit helpers."""

from __future__ import annotations

import json
from pathlib import Path
import time

from .engine import OCREngine
from .input_pages import collect_input_pages, parse_page_spec
from .profiles import resolve_profile


def load_records_file(path: Path) -> list[dict]:
    """Load records from either a compiled JSON array or a JSONL checkpoint."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl" or not raw.startswith("["):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}, got {type(data).__name__}")
    return data


def load_checkpoint(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {int(rec["page"]): rec for rec in load_records_file(path)}


def compile_outputs(records: dict[int, dict], out_dir: Path) -> tuple[Path, Path]:
    """Write sorted result.json and merged result.md from checkpointed page records."""
    ordered = [records[pg] for pg in sorted(records)]
    json_path = out_dir / "result.json"
    md_path = out_dir / "result.md"

    json_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    md_chunks = [
        f"<!-- page {rec['page']} ({rec.get('source', '')}) -->\n\n{rec.get('markdown') or rec.get('text', '')}".strip()
        for rec in ordered
    ]
    md_path.write_text("\n\n---\n\n".join(md_chunks) + ("\n" if md_chunks else ""), encoding="utf-8")
    return json_path, md_path


def review_reasons(rec: dict) -> list[str]:
    reasons: list[str] = []
    if not rec.get("latex_balanced", True):
        reasons.append("unbalanced_latex")
    text = rec.get("text", "") or rec.get("markdown", "")
    if "\ufffd" in text:
        reasons.append("garbled_char")
    if len(text.strip()) < 40 and rec.get("needs_review"):
        reasons.append("short_text")
    fields = rec.get("fields") or {}
    if fields.get("date") and not rec.get("formulas_latex") and fields.get("definitions"):
        reasons.append("missing_formula")
    if rec.get("needs_review") and not reasons:
        reasons.append("flagged")
    return reasons


def summarize_records(records: list[dict]) -> dict:
    total = len(records)
    with_formulas = sum(1 for r in records if r.get("formulas_latex"))
    balanced = sum(1 for r in records if r.get("latex_balanced", True))
    flagged: list[tuple[int, list[str]]] = []
    for rec in records:
        if rec.get("needs_review"):
            flagged.append((int(rec["page"]), review_reasons(rec)))
    return {
        "total": total,
        "with_formulas": with_formulas,
        "balanced": balanced,
        "needs_review": len(flagged),
        "review_pages": flagged,
    }


def run_pipeline(
    input_path: Path,
    *,
    out_dir: Path,
    model_dir: str | Path,
    profile: str = "generic",
    mode: str = "ocr",
    formula_crop: tuple[float, float] | None = None,
    pages_spec: str | None = None,
    enhance_faint: bool = False,
    max_width: int = 1024,
    pdf_engine: str = "pdftoppm",
    dpi: int = 200,
    device: str = "auto",
    dtype: str = "auto",
    attn: str = "auto",
    overwrite: bool = False,
) -> dict:
    """Run resumable OCR extraction over a PDF, image directory, or single image."""
    profile_name, extract_fn = resolve_profile(profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "pages.jsonl"

    all_pages = collect_input_pages(
        input_path,
        pages_dir=out_dir / "pages",
        pdf_engine=pdf_engine,
        dpi=dpi,
    )
    page_map = dict(all_pages)
    if pages_spec:
        wanted = parse_page_spec(pages_spec)
        targets = [pg for pg in sorted(page_map) if pg in wanted]
        missing = sorted(wanted - set(targets))
        if missing:
            raise ValueError(f"Requested pages not found in input: {missing}")
    else:
        targets = sorted(page_map)

    if overwrite and checkpoint_path.exists():
        checkpoint_path.unlink()
    records = {} if overwrite else load_checkpoint(checkpoint_path)
    todo = [pg for pg in targets if pg not in records]

    print(
        f"profile={profile_name} total={len(targets)} cached={len(targets) - len(todo)} todo={len(todo)}",
        flush=True,
    )

    if todo:
        t_load = time.perf_counter()
        engine = OCREngine(model_dir=model_dir, device=device, dtype=dtype, attn=attn)
        print(
            f"Loaded {model_dir} [{engine.hardware_summary}] in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

        t_start = time.perf_counter()
        with checkpoint_path.open("a", encoding="utf-8") as fh:
            for idx, pg in enumerate(todo, start=1):
                t_pg = time.perf_counter()
                rec = extract_fn(
                    pg,
                    page_map[pg],
                    engine,
                    mode=mode,
                    enhance_faint=enhance_faint,
                    max_width=max_width,
                    formula_crop=formula_crop,
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                records[pg] = rec

                elapsed = time.perf_counter() - t_start
                avg = elapsed / idx
                eta_min = (len(todo) - idx) * avg / 60.0
                print(
                    f"[{idx}/{len(todo)}] page={pg:03d} dt={time.perf_counter() - t_pg:.2f}s "
                    f"avg={avg:.2f}s/p eta={eta_min:.1f}m peak_vram={engine.peak_vram_gb():.2f}GB "
                    f"formulas={len(rec['formulas_latex'])} bal={rec['latex_balanced']} "
                    f"title={rec['title']!r}",
                    flush=True,
                )
                if idx % 25 == 0:
                    engine.clear_cache()

    selected_records = {pg: records[pg] for pg in targets if pg in records}
    json_path, md_path = compile_outputs(selected_records, out_dir)
    summary = summarize_records([selected_records[pg] for pg in sorted(selected_records)])
    print(
        f"Saved {summary['total']} pages -> {json_path} & {md_path} | "
        f"with_formulas={summary['with_formulas']}, "
        f"balanced={summary['balanced']}/{summary['total']}, "
        f"needs_review={summary['needs_review']}",
        flush=True,
    )
    return summary
