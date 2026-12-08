"""Environment variable helper for Ceivi Studio (曦微影像).

Reads `CEIVI_<SUFFIX>` first and transparently accepts legacy `PIXCAKE_<SUFFIX>`
aliases so existing deployment manifests continue to work during migration.
"""

from __future__ import annotations

import os
from typing import Optional


def ceivi_env(suffix: str, default: Optional[str] = None) -> Optional[str]:
    """Return `CEIVI_<suffix>` if set, else legacy `PIXCAKE_<suffix>`, else `default`."""
    primary = os.environ.get(f"CEIVI_{suffix}")
    if primary is not None:
        return primary
    legacy = os.environ.get(f"PIXCAKE_{suffix}")
    if legacy is not None:
        return legacy
    return default


def ceivi_env_str(suffix: str, default: str = "") -> str:
    val = ceivi_env(suffix, default)
    return default if val is None else val


def ceivi_env_int(suffix: str, default: int) -> int:
    val = ceivi_env(suffix)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def ceivi_env_float(suffix: str, default: float) -> float:
    val = ceivi_env(suffix)
    if val is None or not val.strip():
        return default
    return float(val.strip())
