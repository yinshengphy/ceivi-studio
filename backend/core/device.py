"""Strict Zero-Fallback Device & All-Resident ONNX Policy for Ceivi Studio / 曦微影像 (v3.1.0).

Zero-fallback policy:
  - 2 open-source models (MediaPipe Face Landmarker + MODNet Portrait Matting) — legacy MI-GAN & LaMa removed.
  - Self-trained & distilled Pro ONNX models (ColorNet v5, Parse-Pro-Max, RetouchNet-Commercial,
    FaceSculpt-Pro, BodySculpt-Pro, ClutterSeg M, EraseDiff INT8 UNet + Unified FP16 VAE, Clarity SR/Face).
  - Optimized for NVIDIA RTX 2060 6GB all-models-resident VRAM mode (~3.18 GB static weights).
  - Never silently downgrades CUDA -> CPU if CEIVI_DEVICE=cuda is explicitly requested.
  - Never falls back to legacy/backup models or classical OpenCV approximations.

Reads (legacy PIXCAKE_* aliases are also accepted):
  - CEIVI_DEVICE=auto|cuda|cpu (default: auto)
  - CEIVI_VRAM_LIMIT_MB=5000   (default: 5000 MB safe budget for 6GB RTX 2060 all-resident mode)
  - CEIVI_CPU_RAM_LIMIT_MB=2400
  - CEIVI_INPAINT_ENGINE=erasediff|auto
  - CEIVI_RESIDENT_ALL=auto|1|0 (default: 1 on CUDA GPUs >= 5.5GB VRAM)
  - CEIVI_CUDNN_CONV_ALGO_SEARCH=EXHAUSTIVE|HEURISTIC|DEFAULT|auto
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, List, Tuple

from core.env import ceivi_env_int, ceivi_env_str

logger = logging.getLogger("ceivi.device")

_VALID_CUDNN_SEARCH = ("EXHAUSTIVE", "HEURISTIC", "DEFAULT")

REQUIRED_OPEN_SOURCE_MODELS: Tuple[str, ...] = (
    "mediapipe_face_landmarker",
    "modnet_portrait_matting",
)


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda" | "cpu"
    requested_device: str
    gpu_name: str
    vram_total_mb: int
    vram_limit_mb: int
    cpu_ram_limit_mb: int
    matting_engine: str  # always "modnet"
    face_parsing_engine: str  # always "parse_promax"
    inpaint_engine: str  # "erasediff"
    strict_no_fallback: bool
    unload_heavy_after_use: bool
    fp16_capable: bool
    ort_available_providers: Tuple[str, ...]
    active_ort_provider: str


def _nvidia_smi(fields: str) -> str:
    return subprocess.check_output(
        [
            "nvidia-smi",
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        stderr=subprocess.DEVNULL,
        timeout=3,
        text=True,
    ).strip()


def cuda_free_memory_mib() -> int | None:
    """Read free VRAM on the first visible CUDA device, or report unavailable."""
    try:
        return int(_nvidia_smi("memory.free").splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _query_nvidia_smi() -> Tuple[str, int]:
    """Query GPU name and total VRAM (MB) via nvidia-smi without requiring PyTorch."""
    try:
        out = _nvidia_smi("name,memory.total")
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                return parts[0], int(float(parts[1]))
    except Exception:
        pass
    return "", 0


def _detect_ort_providers() -> Tuple[str, ...]:
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        return tuple(ort.get_available_providers())
    except Exception:
        return ("CPUExecutionProvider",)


def _resolve_inpaint_engine() -> str:
    req = ceivi_env_str("INPAINT_ENGINE", "erasediff").strip().lower()
    if req in ("auto", "erasediff", ""):
        return "erasediff"
    logger.warning("Legacy/unknown CEIVI_INPAINT_ENGINE=%r ignored; using 'erasediff'", req)
    return "erasediff"


def _resolve_unload_heavy_after_use(use_cuda: bool) -> bool:
    req = ceivi_env_str("UNLOAD_HEAVY_AFTER_USE", "auto").strip().lower()
    if req in ("1", "true", "yes", "on"):
        return True
    if req in ("0", "false", "no", "off"):
        return False
    return not use_cuda


def resolve_cudnn_conv_algo_search(fixed_shape: bool = True) -> str:
    """Resolve ORT CUDA `cudnn_conv_algo_search` mode from `CEIVI_CUDNN_CONV_ALGO_SEARCH`.

    Defaults to `EXHAUSTIVE` for fixed-shape sessions (faster steady-state Tensor Core kernels
    after one-time warmup) and `HEURISTIC` for dynamic-shape sessions (avoids per-shape autotune
    overhead). Explicit env values `EXHAUSTIVE`, `HEURISTIC`, or `DEFAULT` override globally.
    """
    raw = ceivi_env_str("CUDNN_CONV_ALGO_SEARCH", "").strip().upper()
    if raw in _VALID_CUDNN_SEARCH:
        return raw
    if raw and raw != "AUTO":
        logger.warning(
            "Ignoring invalid CEIVI_CUDNN_CONV_ALGO_SEARCH=%r (expected %s or AUTO)",
            raw,
            "/".join(_VALID_CUDNN_SEARCH),
        )
    return "EXHAUSTIVE" if fixed_shape else "HEURISTIC"


def required_model_names_for_device(info: DeviceInfo) -> Tuple[str, ...]:
    """Return the 2 required open-source models (MI-GAN & LaMa replaced by self-trained EraseDiff)."""
    _ = info
    return REQUIRED_OPEN_SOURCE_MODELS


def detect_device() -> DeviceInfo:
    """Detect execution hardware and lock strictly to the fixed production model stack."""
    requested = ceivi_env_str("DEVICE", "auto").strip().lower()
    if requested not in ("auto", "cuda", "cpu"):
        requested = "auto"

    default_vram_limit = ceivi_env_int("VRAM_LIMIT_MB", 5000)
    cpu_ram_limit = ceivi_env_int("CPU_RAM_LIMIT_MB", 2400)
    providers = _detect_ort_providers()
    has_ort_cuda = "CUDAExecutionProvider" in providers
    gpu_name, vram_total_mb = _query_nvidia_smi()

    use_cuda = False
    if requested == "cuda":
        if not has_ort_cuda:
            raise RuntimeError(
                "Strict mode: CEIVI_DEVICE=cuda was explicitly requested, but CUDAExecutionProvider "
                f"is unavailable (available providers: {providers}). Silent fallback to CPU is disabled."
            )
        use_cuda = True
    elif requested == "auto":
        use_cuda = has_ort_cuda and (bool(gpu_name) or has_ort_cuda)

    if use_cuda:
        effective_name = gpu_name or "NVIDIA CUDA GPU"
        if vram_total_mb > 0:
            safe_cap = max(1500, vram_total_mb - 900)
            vram_limit_mb = min(default_vram_limit, safe_cap)
        else:
            vram_limit_mb = default_vram_limit
    else:
        effective_name = "CPU (No CUDA GPU detected)"
        vram_limit_mb = default_vram_limit

    inpaint_engine = _resolve_inpaint_engine()
    unload_heavy = _resolve_unload_heavy_after_use(use_cuda)

    return DeviceInfo(
        device="cuda" if use_cuda else "cpu",
        requested_device=requested,
        gpu_name=effective_name,
        vram_total_mb=vram_total_mb if use_cuda else 0,
        vram_limit_mb=vram_limit_mb,
        cpu_ram_limit_mb=cpu_ram_limit,
        matting_engine="modnet",
        face_parsing_engine="parse_promax",
        inpaint_engine=inpaint_engine,
        strict_no_fallback=True,
        unload_heavy_after_use=unload_heavy,
        fp16_capable=use_cuda,
        ort_available_providers=providers,
        active_ort_provider="CUDAExecutionProvider" if use_cuda else "CPUExecutionProvider",
    )


def get_ort_providers_and_options(
    device_info: DeviceInfo,
    model_vram_limit_mb: int | None = None,
    *,
    fixed_shape: bool = True,
    arena_limit_mb: int | None = None,
    cudnn_conv_use_max_workspace: bool | None = None,
    cudnn_conv_algo_search: str | None = None,
) -> List[Any]:
    """Return strict ONNX Runtime provider list (no silent CUDA -> CPU downgrade)."""
    if device_info.device == "cuda":
        if "CUDAExecutionProvider" not in device_info.ort_available_providers:
            raise RuntimeError("Strict mode: CUDAExecutionProvider unavailable on CUDA device.")
        cap_mb = arena_limit_mb if arena_limit_mb is not None else min(
            device_info.vram_limit_mb,
            model_vram_limit_mb or device_info.vram_limit_mb,
        )
        max_ws = (
            "1"
            if (cudnn_conv_use_max_workspace if cudnn_conv_use_max_workspace is not None else fixed_shape)
            else "0"
        )
        algo_search = (
            cudnn_conv_algo_search
            if cudnn_conv_algo_search in _VALID_CUDNN_SEARCH
            else resolve_cudnn_conv_algo_search(fixed_shape=fixed_shape)
        )
        cuda_opts = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": int(max(512, cap_mb)) * 1024 * 1024,
            "cudnn_conv_algo_search": algo_search,
            "cudnn_conv_use_max_workspace": max_ws,
            "do_copy_in_default_stream": True,
        }
        return [("CUDAExecutionProvider", cuda_opts)]
    return ["CPUExecutionProvider"]


def create_ort_session_options(
    *,
    intra_threads: int = 4,
    inter_threads: int = 1,
    is_cuda: bool = False,
    enable_mem_pattern: bool | None = None,
    enable_mem_reuse: bool | None = None,
    enable_cpu_mem_arena: bool | None = None,
    graph_optimization_level: str | None = None,
):
    """Build tuned ONNX Runtime SessionOptions with thread and arena limits."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    lvl_map = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    opts.graph_optimization_level = lvl_map.get(
        (graph_optimization_level or "all").strip().lower(),
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    )
    opts.intra_op_num_threads = max(1, int(intra_threads))
    opts.inter_op_num_threads = max(1, int(inter_threads))
    if enable_mem_pattern is not None:
        opts.enable_mem_pattern = bool(enable_mem_pattern)
    elif is_cuda:
        opts.enable_mem_pattern = ceivi_env_str("ORT_MEM_PATTERN", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True if enable_cpu_mem_arena is None else bool(enable_cpu_mem_arena)
    opts.enable_mem_reuse = True if enable_mem_reuse is None else bool(enable_mem_reuse)
    return opts


DEVICE_INFO: DeviceInfo = detect_device()
