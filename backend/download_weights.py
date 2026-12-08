#!/usr/bin/env python3
"""Pre-download and SHA-256 verify 100% open-source AI weights for Ceivi Studio (曦微影像).

All downloaded and pre-mounted weights are verified against `backend/weights_manifest.json`.

Usage:
  python3 backend/download_weights.py                 # Download & SHA-256 verify core open-source weights
  python3 backend/download_weights.py --verify-only   # Verify existing weights against weights_manifest.json only
  python3 backend/download_weights.py --with-retouchformer --retouchformer-python /tmp/rf_venv/bin/python
                                                      # OPTIONAL: export RetouchFormer ONNX (deep retouch)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import MODEL_SPECS, WEIGHTS_DIR  # noqa: E402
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
    parser.add_argument(
        "--with-retouchformer",
        action="store_true",
        help=(
            "OPTIONAL deep retouch: export RetouchFormer (AAAI 2024, weights MIT) to ONNX via "
            "backend/tools/retouchformer/export_onnx.py (needs a Python with torch, see that README)"
        ),
    )
    parser.add_argument(
        "--retouchformer-python",
        default=os.environ.get("CEIVI_RETOUCHFORMER_PYTHON", ""),
        help="Python interpreter with torch for the RetouchFormer export (env CEIVI_RETOUCHFORMER_PYTHON)",
    )
    parser.add_argument(
        "--retouchformer-repin",
        action="store_true",
        help="Re-pin the exported RetouchFormer SHA-256 in weights_manifest.json (different torch version)",
    )
    args = parser.parse_args()

    if args.with_lama:
        MODEL_SPECS["lama_inpaint"]["auto_download"] = True
    if args.with_modnet:
        MODEL_SPECS["modnet_portrait_matting"]["auto_download"] = True
    if args.with_birefnet_matting:
        MODEL_SPECS["birefnet_matting"]["auto_download"] = True

    ok = True
    if args.with_retouchformer and not args.verify_only:
        ok = _ensure_retouchformer(args.retouchformer_python, args.retouchformer_repin) and ok

    for name, spec in MODEL_SPECS.items():
        if spec.get("optional") and name == "retouchformer":
            ok = _report_retouchformer(args.verify_only) and ok
            continue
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
            print(f"[info]     {name}: pre-exported ONNX ({spec['filename']}) not present (place in {WEIGHTS_DIR})")
        else:
            print(f"[fail]     {name}: download or SHA-256 verification failed")
            ok = False
    return 0 if ok else 1


RETOUCHFORMER_TOOL = BACKEND_DIR / "tools" / "retouchformer" / "export_onnx.py"


def _retouchformer_files() -> List[Path]:
    spec = MODEL_SPECS["retouchformer"]
    names = [spec["filename"]] + ([spec["filename_cuda"]] if spec.get("filename_cuda") else [])
    return [WEIGHTS_DIR / n for n in names]


def _report_retouchformer(verify_only: bool) -> bool:
    """Report the OPTIONAL RetouchFormer variants. Absence is never a failure; corruption is."""
    ok = True
    present = False
    for path in _retouchformer_files():
        if not path.exists():
            continue
        present = True
        mb = path.stat().st_size / (1024 * 1024)
        if model_manager.verify_weight_integrity("retouchformer", path):
            print(f"[verified] retouchformer: {path.name} ({mb:.1f} MB, SHA-256 OK, optional)")
        else:
            print(f"[CORRUPT]  retouchformer: {path.name} FAILED SHA-256 verification (deep retouch disabled)")
            ok = False
    if not present:
        print(
            "[optional] retouchformer: not exported; deep retouch disabled "
            "(python3 backend/download_weights.py --with-retouchformer --retouchformer-python <torch python>)"
        )
    return ok


def _ensure_retouchformer(python: str, repin: bool) -> bool:
    files = _retouchformer_files()
    if all(p.exists() for p in files):
        print("[ok]       retouchformer: ONNX variants already present (verifying below)")
        return True
    if not python:
        print(
            "[fail]     retouchformer: needs a Python interpreter with torch to export the ONNX.\n"
            "           See backend/tools/retouchformer/README.md, e.g.:\n"
            "             python3 -m venv /tmp/rf_venv && /tmp/rf_venv/bin/pip install -r "
            "backend/tools/retouchformer/requirements.txt\n"
            "             python3 backend/download_weights.py --with-retouchformer --retouchformer-python "
            "/tmp/rf_venv/bin/python"
        )
        return False
    cmd = [python, str(RETOUCHFORMER_TOOL), "--out-dir", str(WEIGHTS_DIR)]
    if repin:
        cmd.append("--update-manifest")
    print(f"[run]      {' '.join(cmd)}")
    rc = subprocess.call(cmd, cwd=str(BACKEND_DIR.parent))
    if rc != 0:
        print(f"[fail]     retouchformer: export tool exited with {rc}")
        return False
    if repin:
        model_manager.reload_manifest()
    return True


if __name__ == "__main__":
    raise SystemExit(main())
