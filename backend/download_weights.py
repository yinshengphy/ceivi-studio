#!/usr/bin/env python3
"""Pre-download and SHA-256 verify 100% open-source AI weights for Ceivi Studio (曦微影像).

All downloaded and pre-mounted weights are verified against `backend/weights_manifest.json`.

Usage:
  python3 backend/download_weights.py                 # Download & SHA-256 verify core open-source weights
  python3 backend/download_weights.py --verify-only   # Verify existing weights against weights_manifest.json only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import MODEL_SPECS  # noqa: E402
from core.model_manager import model_manager  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & SHA-256 verify Ceivi Studio open-source weights")
    parser.add_argument(
        "--with-lama",
        action="store_true",
        help="Ensure LaMa ONNX (~198MB, Apache-2.0) is downloaded and verified",
    )
    parser.add_argument(
        "--with-modnet",
        action="store_true",
        help="Ensure MODNet ONNX (~25MB, Apache-2.0) is downloaded and verified",
    )
    parser.add_argument(
        "--with-birefnet-matting",
        action="store_true",
        help="Ensure BiRefNet-Matting Swin-L ONNX (~897MB, MIT) is downloaded and verified",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; fail non-zero if any present weight fails SHA-256 verification",
    )
    args = parser.parse_args()

    if args.with_lama:
        MODEL_SPECS["lama_inpaint"]["auto_download"] = True
    if args.with_modnet:
        MODEL_SPECS["modnet_portrait_matting"]["auto_download"] = True
    if args.with_birefnet_matting:
        MODEL_SPECS["birefnet_matting"]["auto_download"] = True

    ok = True
    for name, spec in MODEL_SPECS.items():
        wpath = model_manager.weight_path(name)
        if args.verify_only:
            if wpath.exists():
                if model_manager.verify_weight_integrity(name, wpath):
                    mb = wpath.stat().st_size / (1024 * 1024)
                    print(f"[verified] {name}: {wpath.name} ({mb:.1f} MB, SHA-256 OK)")
                else:
                    print(f"[CORRUPT]  {name}: {wpath.name} FAILED SHA-256 verification!")
                    ok = False
            else:
                print(f"[absent]   {name}: {wpath.name}")
            continue

        allow_dl = bool(spec.get("auto_download", False))
        path = model_manager.ensure_weight(name, allow_download=allow_dl)
        if path and path.exists():
            mb = path.stat().st_size / (1024 * 1024)
            print(f"[ok]       {name}: {path} ({mb:.1f} MB, {spec['license']}, SHA-256 verified)")
        elif not allow_dl:
            print(f"[info]     {name}: optional pre-exported ONNX ({spec['filename']}) not present; CV fallback active")
        else:
            print(f"[fail]     {name}: download or SHA-256 verification failed")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
