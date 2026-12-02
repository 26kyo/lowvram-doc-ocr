#!/usr/bin/env python3
"""Download PaddleOCR-VL weights locally from ModelScope or Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download PaddleOCR-VL model weights.")
    parser.add_argument("--source", choices=("modelscope", "hf"), default="modelscope")
    parser.add_argument("--repo", default="PaddlePaddle/PaddleOCR-VL")
    parser.add_argument("--out", type=Path, default=Path("models/PaddleOCR-VL"))
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        path = snapshot_download(model_id=args.repo, local_dir=str(out_dir))
    else:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=args.repo, local_dir=str(out_dir))

    print(f"Downloaded {args.repo} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
