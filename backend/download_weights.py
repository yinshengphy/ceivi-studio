#!/usr/bin/env python3
"""Pre-download and SHA-256 verify the 4 required open-source AI weights (+ verify 3 Pro-Max weights).

Usage:
  python3 backend/download_weights.py                 # Download & SHA-256 verify the 4 open-source weights
  python3 backend/download_weights.py --verify-only   # Strictly verify all 7 required weights (4 open-source + 3 Pro-Max)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import MODEL_SPECS  # noqa: E402
from core.model_manager import model_manager  # noqa: E402
from core.pro_models import PRO_MODEL_SPECS, pro_model_manager  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download & SHA-256 verify Ceivi Studio required weights (strict zero-fallback 7-model stack)"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; fail non-zero if any required weight is missing or fails SHA-256 verification",
    )
    args = parser.parse_args()

    ok = True
    for name, spec in MODEL_SPECS.items():
        wpath = model_manager.weight_path(name)
        if args.verify_only:
            if wpath.exists() and model_manager.verify_weight_integrity(name, wpath):
                mb = wpath.stat().st_size / (1024 * 1024)
                print(f"[verified] {name}: {wpath.name} ({mb:.1f} MB, SHA-256 OK)")
            else:
                print(f"[MISSING/CORRUPT] {name}: {wpath}")
                ok = False
            continue

        path = model_manager.ensure_weight(name, allow_download=bool(spec.get("auto_download", False)))
        if path and path.exists():
            mb = path.stat().st_size / (1024 * 1024)
            print(f"[ok]       {name}: {path} ({mb:.1f} MB, {spec['license']}, SHA-256 verified)")
        else:
            print(f"[fail]     {name}: download or SHA-256 verification failed")
            ok = False

    if args.verify_only:
        for name, spec in PRO_MODEL_SPECS.items():
            ppath = pro_model_manager.resolve_weight_path(name)
            if ppath and pro_model_manager.verify_weight(name, ppath):
                mb = ppath.stat().st_size / (1024 * 1024)
                print(f"[verified] {name}: {ppath.name} ({mb:.1f} MB, SHA-256 OK)")
            else:
                print(f"[MISSING/CORRUPT] {name}: expected {spec['filename']}")
                ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
