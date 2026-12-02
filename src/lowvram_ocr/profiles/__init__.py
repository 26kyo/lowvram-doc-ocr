"""Pluggable layout profiles for generic documents and templated cards."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

from . import factor_calendar, generic

PROFILES: dict[str, Callable] = {
    "generic": generic.extract_page,
    "factor-calendar": factor_calendar.extract_page,
}


def resolve_profile(name_or_path: str) -> tuple[str, Callable]:
    """Resolve a built-in profile name or load a custom .py module exposing extract_page."""
    if name_or_path in PROFILES:
        return name_or_path, PROFILES[name_or_path]

    candidate = Path(name_or_path)
    if candidate.is_file() or name_or_path.endswith(".py"):
        if not candidate.is_file():
            raise FileNotFoundError(f"Profile script not found: {candidate}")
        spec = importlib.util.spec_from_file_location(f"lowvram_profile_{candidate.stem}", candidate)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load profile module from {candidate}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, "extract_page", None)
        if not callable(fn):
            raise AttributeError(f"Custom profile {candidate} must define callable extract_page(...)")
        return candidate.stem, fn

    available = ", ".join(sorted(PROFILES))
    raise ValueError(f"Unknown profile {name_or_path!r}. Available built-ins: {available} (or pass a .py path)")
