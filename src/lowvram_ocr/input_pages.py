"""Input discovery, page range parsing, and PDF page extraction."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_INT_RE = re.compile(r"(\d+)")


def parse_page_spec(spec: str) -> set[int]:
    """Parse a 1-based page specification like '1,3,10-12' into a set of ints."""
    pages: set[int] = set()
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if "-" in token:
            parts = token.split("-", 1)
            start, end = int(parts[0]), int(parts[1])
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: {token!r}")
            pages.update(range(start, end + 1))
        else:
            pg = int(token)
            if pg < 1:
                raise ValueError(f"Page number must be >= 1, got {pg}")
            pages.add(pg)
    if not pages:
        raise ValueError(f"Empty page specification: {spec!r}")
    return pages


def _natural_sort_key(path: Path) -> tuple[int, str]:
    match = _INT_RE.search(path.stem)
    return (int(match.group(1)), path.name) if match else (10**9, path.name)


def _list_image_dir(directory: Path) -> list[tuple[int, Path]]:
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    files.sort(key=_natural_sort_key)
    if not files:
        return []
    nums = [int(m.group(1)) if (m := _INT_RE.search(p.stem)) else None for p in files]
    if all(n is not None and n >= 1 for n in nums) and len(set(nums)) == len(files):
        return [(int(n), p) for n, p in zip(nums, files) if n is not None]
    return list(enumerate(files, start=1))


def extract_pdf_pages(
    pdf_path: Path,
    pages_dir: Path,
    engine: str = "pdftoppm",
    dpi: int = 200,
) -> list[tuple[int, Path]]:
    """Extract PDF pages into 1-based image files via poppler tools."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    existing = _list_image_dir(pages_dir)
    if existing:
        return existing

    exe = shutil.which(engine)
    if exe is None:
        raise FileNotFoundError(
            f"Missing '{engine}' binary. Install poppler-utils (e.g. apt install poppler-utils)."
        )

    if engine == "pdftoppm":
        subprocess.run(
            [exe, "-png", "-r", str(dpi), str(pdf_path), str(pages_dir / "page")],
            check=True,
        )
    elif engine == "pdfimages":
        subprocess.run(
            [exe, "-j", str(pdf_path), str(pages_dir / "raw")],
            check=True,
        )
        raw_files = sorted(
            [p for p in pages_dir.glob("raw-*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=_natural_sort_key,
        )
        width = max(3, len(str(len(raw_files))))
        for idx, raw_path in enumerate(raw_files, start=1):
            raw_path.rename(pages_dir / f"page-{idx:0{width}d}{raw_path.suffix.lower()}")
    else:
        raise ValueError(f"Unsupported PDF engine: {engine!r}")

    pages = _list_image_dir(pages_dir)
    if not pages:
        raise RuntimeError(f"No page images extracted from {pdf_path} using {engine}")
    return pages


def collect_input_pages(
    input_path: Path,
    pages_dir: Path | None = None,
    pdf_engine: str = "pdftoppm",
    dpi: int = 200,
) -> list[tuple[int, Path]]:
    """Collect (1-based page number, image path) pairs from an image, directory, or PDF."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_dir():
        pages = _list_image_dir(input_path)
        if not pages:
            raise ValueError(f"No supported images found in directory: {input_path}")
        return pages
    if input_path.suffix.lower() == ".pdf":
        target_dir = pages_dir or (input_path.parent / f"{input_path.stem}_pages")
        return extract_pdf_pages(input_path, target_dir, engine=pdf_engine, dpi=dpi)
    if input_path.suffix.lower() in IMAGE_EXTS:
        return [(1, input_path)]
    raise ValueError(f"Unsupported input format: {input_path}")
