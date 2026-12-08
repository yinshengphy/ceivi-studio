#!/usr/bin/env python3
"""Offline FP16 ONNX converter for safe CUDA models in Ceivi Studio (曦微影像).

Converts FP32 ONNX weights in `backend/weights/` into `<stem>_fp16.onnx` siblings for faster
Tensor Core execution and lower VRAM footprint on NVIDIA CUDA GPUs (e.g., RTX 2060 6GB).

Safe CUDA FP16 allowlist:
  - birefnet_matting          (birefnet_matting.onnx         -> birefnet_matting_fp16.onnx)
  - easyportrait_face_parsing (easyportrait_fpn_r50_512.onnx -> easyportrait_fpn_r50_512_fp16.onnx)
  - abpn_retouch_generator    (retouch_generator.onnx        -> retouch_generator_fp16.onnx)

Explicitly kept FP32 (refused by this tool):
  - lama_inpaint              (lama_fp32.onnx): Fast Fourier Convolution (FFT) ops lose
                               numerical stability or lack FP16 kernels; MUST stay FP32.

At runtime, when running on CUDA (`CEIVI_DEVICE=cuda` or auto-detected CUDA) and
`CEIVI_PREFER_FP16=1` (default), `backend/core/model_manager.py` automatically selects
`<stem>_fp16.onnx` whenever it exists alongside the FP32 weight, and verifies its SHA-256
against `backend/weights_manifest.json` whenever `variants.fp16` is pinned.

Usage (from a venv with `onnx`, `onnxconverter-common`, and optionally `onnxruntime` + `numpy`):
  python3 backend/tools/convert_fp16.py --weights-dir backend/weights --update-manifest --verify
  python3 backend/tools/convert_fp16.py --models easyportrait_face_parsing --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = THIS_DIR.parent

FP16_SAFE_MODELS: Dict[str, str] = {
    "birefnet_matting": "birefnet_matting.onnx",
    "easyportrait_face_parsing": "easyportrait_fpn_r50_512.onnx",
    "abpn_retouch_generator": "retouch_generator.onnx",
}

FP16_EXCLUDED_REASONS: Dict[str, str] = {
    "lama_inpaint": (
        "lama_inpaint MUST remain FP32: Fast Fourier Convolution (FFT) layers suffer severe "
        "numerical degradation or unsupported FP16 kernels."
    ),
    "ben2_matting": "ben2_base.onnx is already distributed in FP16 upstream.",
    "retouchformer": (
        "retouchformer has its own dedicated FP16 export pipeline with VQ codebook pinning; "
        "use backend/tools/retouchformer/export_onnx.py instead."
    ),
}

# Numerically sensitive ops kept in FP32 to avoid NaN/underflow in norms, softmax, and resizing.
FP16_OP_BLOCK_LIST: List[str] = [
    "LayerNormalization",
    "InstanceNormalization",
    "GroupNormalization",
    "BatchNormalization",
    "Softmax",
    "ReduceMean",
    "ReduceSum",
    "ReduceSumSquare",
    "Pow",
    "Sqrt",
    "Reciprocal",
    "Div",
    "Exp",
    "Erf",
    "Sigmoid",
    "Resize",
    "Range",
    "CumSum",
    "TopK",
    "NonMaxSuppression",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fp16_output_name(fp32_filename: str) -> str:
    p = Path(fp32_filename)
    return f"{p.stem}_fp16{p.suffix}"


def _fix_cast_types(model) -> int:
    """Re-align pre-existing Cast(to=FLOAT/FLOAT16) nodes with value_info after FP16 conversion."""
    from onnx import TensorProto

    vi_types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(model.graph.value_info) + list(model.graph.output)
        if vi.type.HasField("tensor_type")
    }
    float_types = (TensorProto.FLOAT, TensorProto.FLOAT16)
    fixed = 0
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        want = vi_types.get(node.output[0])
        if want not in float_types:
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i in float_types and attr.i != want:
                attr.i = want
                fixed += 1
    return fixed


def convert_onnx_to_fp16(
    src_path: Path,
    dst_path: Path,
    *,
    op_block_list: Sequence[str] = FP16_OP_BLOCK_LIST,
) -> Tuple[Path, int]:
    """Convert a single FP32 ONNX graph to mixed-precision FP16 (keep_io_types=True)."""
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src_path))
    model16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=list(op_block_list),
    )
    fixed_casts = _fix_cast_types(model16)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".tmp.onnx")
    onnx.save(model16, str(tmp_path))
    tmp_path.replace(dst_path)
    return dst_path, fixed_casts


def verify_fp16_parity(fp32_path: Path, fp16_path: Path) -> Dict[str, object]:
    """Check ORT loadability and (when CPU FP16 kernels exist) numerical parity against FP32."""
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess32 = ort.InferenceSession(str(fp32_path), so, providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(fp16_path), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    feeds = {}
    for inp in sess32.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        if len(shape) == 4 and shape[2] == 1 and shape[3] == 1:
            shape[2] = shape[3] = 512
        feeds[inp.name] = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)

    out32 = sess32.run(None, feeds)
    try:
        out16 = sess16.run(None, feeds)
    except Exception as exc:
        return {
            "ort_cpu_load_ok": True,
            "ort_cpu_run_ok": False,
            "note": f"FP16 session loaded cleanly; CPU execution skipped ({exc})",
        }

    diffs = []
    for a, b in zip(out32, out16):
        d = np.abs(a.astype(np.float32) - b.astype(np.float32))
        diffs.append({"max_abs": float(d.max()), "mean_abs": float(d.mean())})
    return {
        "ort_cpu_load_ok": True,
        "ort_cpu_run_ok": True,
        "outputs": diffs,
    }


def update_manifest_fp16(manifest_path: Path, model_name: str, fp32_path: Path, fp16_path: Path) -> None:
    """Record `variants.fp16` (and ensure `variants.fp32`) in `backend/weights_manifest.json`."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = data.setdefault("models", {})
    entry = models.get(model_name)
    if not isinstance(entry, dict):
        raise KeyError(f"Model {model_name!r} not found in {manifest_path}")

    variants = entry.setdefault("variants", {})
    if "fp32" not in variants:
        variants["fp32"] = {
            "filename": entry.get("filename", fp32_path.name),
            "sizeBytes": entry.get("sizeBytes", fp32_path.stat().st_size if fp32_path.exists() else 0),
            "sha256": entry.get("sha256") or (sha256_file(fp32_path) if fp32_path.exists() else ""),
        }
    variants["fp16"] = {
        "filename": fp16_path.name,
        "sizeBytes": fp16_path.stat().st_size,
        "sha256": sha256_file(fp16_path),
    }
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_target_models(requested: Optional[Sequence[str]]) -> List[str]:
    if not requested or requested == ["all"]:
        return list(FP16_SAFE_MODELS.keys())
    selected: List[str] = []
    for name in requested:
        if name in FP16_EXCLUDED_REASONS:
            raise ValueError(f"Refusing to convert {name!r}: {FP16_EXCLUDED_REASONS[name]}")
        if name not in FP16_SAFE_MODELS:
            allowed = ", ".join(FP16_SAFE_MODELS.keys())
            raise ValueError(f"Unknown or non-allowlisted model {name!r}. Safe CUDA FP16 models: {allowed}")
        if name not in selected:
            selected.append(name)
    return selected


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert safe Ceivi Studio CUDA ONNX weights to FP16 (<stem>_fp16.onnx)."
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help=f"Models to convert ({', '.join(FP16_SAFE_MODELS.keys())}, or 'all'). LaMa is explicitly excluded.",
    )
    ap.add_argument("--weights-dir", type=Path, default=BACKEND_DIR / "weights", help="Input FP32 weights directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: same as --weights-dir)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing *_fp16.onnx files")
    ap.add_argument("--verify", action="store_true", help="Verify ORT load and FP32-vs-FP16 numerical parity")
    ap.add_argument(
        "--update-manifest",
        action="store_true",
        help="Pin generated FP16 SHA-256 under variants.fp16 in weights_manifest.json",
    )
    ap.add_argument("--manifest", type=Path, default=BACKEND_DIR / "weights_manifest.json")
    args = ap.parse_args(argv)

    try:
        targets = resolve_target_models(args.models)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    out_dir = args.out_dir or args.weights_dir
    converted_any = False

    for name in targets:
        fp32_name = FP16_SAFE_MODELS[name]
        src_path = args.weights_dir / fp32_name
        dst_path = out_dir / fp16_output_name(fp32_name)
        if not src_path.exists():
            print(f"[skip]  {name}: FP32 source not found at {src_path}")
            continue
        if dst_path.exists() and not args.force:
            print(f"[skip]  {name}: {dst_path.name} already exists (pass --force to re-convert)")
        else:
            t0 = time.perf_counter()
            _, fixed = convert_onnx_to_fp16(src_path, dst_path)
            dt = time.perf_counter() - t0
            src_mb = src_path.stat().st_size / (1024 * 1024)
            dst_mb = dst_path.stat().st_size / (1024 * 1024)
            print(
                f"[ok]    {name}: {src_path.name} ({src_mb:.1f} MB) -> {dst_path.name} "
                f"({dst_mb:.1f} MB, {fixed} Cast re-aligned, {dt:.1f}s)"
            )
        converted_any = True

        if args.verify:
            rep = verify_fp16_parity(src_path, dst_path)
            print(f"[check] {name}: {json.dumps(rep)}")

        if args.update_manifest:
            update_manifest_fp16(args.manifest, name, src_path, dst_path)
            print(f"[pin]   {name}: pinned {dst_path.name} sha256={sha256_file(dst_path)} in {args.manifest}")

    if not converted_any:
        print(f"[info]  No matching FP32 weights found in {args.weights_dir}; nothing converted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
