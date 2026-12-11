"""Strict Hardware-Best Device & Model Policy for Ceivi Studio / 曦微影像 (v3.0.0).

Zero-fallback policy:
  - Always selects the single best model supported by the detected hardware.
  - Never silently downgrades CUDA -> CPU if CEIVI_DEVICE=cuda is explicitly requested.
  - Never silently falls back to weaker models or classical OpenCV approximations.

Reads (legacy PIXCAKE_* aliases are also accepted):
  - CEIVI_DEVICE=auto|cuda|cpu (default: auto)
  - CEIVI_VRAM_LIMIT_MB=4500   (default: 4500 MB safe budget for 6GB RTX 2060)
  - CEIVI_CPU_RAM_LIMIT_MB=2400
  - CEIVI_MATTING_ENGINE=auto|birefnet_matting|ben2|birefnet_lite|modnet
  - CEIVI_FACE_PARSING_ENGINE=easyportrait
  - CEIVI_INPAINT_ENGINE=auto|migan|lama
  - CEIVI_CUDNN_CONV_ALGO_SEARCH=EXHAUSTIVE|HEURISTIC|DEFAULT|auto
    (default: EXHAUSTIVE for fixed-shape CUDA sessions, HEURISTIC for dynamic-shape sessions)
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, List, Tuple

from core.env import ceivi_env_int, ceivi_env_str

logger = logging.getLogger("ceivi.device")

_VALID_CUDNN_SEARCH = ("EXHAUSTIVE", "HEURISTIC", "DEFAULT")


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda" | "cpu"
    requested_device: str
    gpu_name: str
    vram_total_mb: int
    vram_limit_mb: int
    cpu_ram_limit_mb: int
    matting_engine: str  # "birefnet_matting" | "ben2" | "birefnet_lite" | "modnet"
    face_parsing_engine: str  # "easyportrait"
    inpaint_engine: str  # "auto" | "migan" | "lama"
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


def _resolve_matting_engine(use_cuda: bool, vram_limit_mb: int, cpu_ram_limit_mb: int) -> str:
    req = ceivi_env_str("MATTING_ENGINE", "auto").strip().lower()
    if req == "birefnet":
        return "birefnet_matting" if use_cuda else "birefnet_lite"
    if req in ("birefnet_matting", "ben2", "birefnet_lite", "modnet"):
        return req
    if use_cuda:
        # Strict hardware-best on CUDA GPU:
        # - >= 2000 MB VRAM (RTX 2060 6GB+): BiRefNet-Matting Swin-L 1024px (2025, MIT, ~1.65GB VRAM)
        # - < 2000 MB VRAM: BEN2 Base 1024px FP16 (2025, MIT, ~720MB VRAM)
        return "birefnet_matting" if vram_limit_mb >= 2000 else "ben2"
    # Strict hardware-best on CPU-only host:
    # - >= 4096 MB CPU RAM budget: BiRefNet-Lite 1024px (MIT)
    # - < 4096 MB CPU RAM budget (4GiB K3s pod): MODNet Portrait Matting (Apache-2.0, avoids OOM)
    return "birefnet_lite" if cpu_ram_limit_mb >= 4096 else "modnet"


def _resolve_face_parsing_engine() -> str:
    # Always EasyPortrait FPN-ResNet50 512x512 (WACV 2024, Apache-2.0) on both CUDA and CPU.
    return "easyportrait"


def _resolve_inpaint_engine() -> str:
    req = ceivi_env_str("INPAINT_ENGINE", "auto").strip().lower()
    if req in ("auto", "migan", "lama"):
        return req
    return "auto"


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
    """Return the exact set of hardware-best models strictly required for this device."""
    matting_map = {
        "birefnet_matting": "birefnet_matting",
        "ben2": "ben2_matting",
        "birefnet_lite": "birefnet_lite_matting",
        "modnet": "modnet_portrait_matting",
    }
    matting_model = matting_map[info.matting_engine]
    return (
        "mediapipe_face_landmarker",
        "mediapipe_selfie_multiclass",
        matting_model,
        "easyportrait_face_parsing",
        "abpn_retouch_generator",
        "abpn_local_detection",
        "abpn_local_inpainting",
        "migan_inpaint",
        "lama_inpaint",
    )


def retouchformer_cuda_limit_mib(info: DeviceInfo) -> int:
    requested = ceivi_env_int("RETOUCHFORMER_CUDA_LIMIT_MB", info.vram_limit_mb)
    hardware_cap = (
        max(info.vram_limit_mb, info.vram_total_mb - 1200)
        if info.vram_total_mb > 1200
        else info.vram_limit_mb
    )
    return max(1, min(requested, hardware_cap))


def detect_device() -> DeviceInfo:
    """Detect execution hardware and lock strictly to the best models supported by it."""
    requested = ceivi_env_str("DEVICE", "auto").strip().lower()
    if requested not in ("auto", "cuda", "cpu"):
        requested = "auto"

    default_vram_limit = ceivi_env_int("VRAM_LIMIT_MB", 4500)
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
            safe_cap = max(1500, vram_total_mb - 1200)
            vram_limit_mb = min(default_vram_limit, safe_cap)
        else:
            vram_limit_mb = default_vram_limit
    else:
        effective_name = "CPU (No CUDA GPU detected)"
        vram_limit_mb = default_vram_limit

    matting_engine = _resolve_matting_engine(use_cuda, vram_limit_mb, cpu_ram_limit)
    face_parsing_engine = _resolve_face_parsing_engine()
    inpaint_engine = _resolve_inpaint_engine()
    unload_heavy = _resolve_unload_heavy_after_use(use_cuda)

    return DeviceInfo(
        device="cuda" if use_cuda else "cpu",
        requested_device=requested,
        gpu_name=effective_name,
        vram_total_mb=vram_total_mb if use_cuda else 0,
        vram_limit_mb=vram_limit_mb,
        cpu_ram_limit_mb=cpu_ram_limit,
        matting_engine=matting_engine,
        face_parsing_engine=face_parsing_engine,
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
) -> List[Any]:
    """Return strict ONNX Runtime provider list (no silent CUDA -> CPU downgrade)."""
    if device_info.device == "cuda":
        if "CUDAExecutionProvider" not in device_info.ort_available_providers:
            raise RuntimeError("Strict mode: CUDAExecutionProvider unavailable on CUDA device.")
        cap_mb = arena_limit_mb if arena_limit_mb is not None else min(
            device_info.vram_limit_mb,
            model_vram_limit_mb or device_info.vram_limit_mb,
        )
        cuda_opts = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": int(cap_mb) * 1024 * 1024,
            "cudnn_conv_algo_search": resolve_cudnn_conv_algo_search(fixed_shape=fixed_shape),
            "do_copy_in_default_stream": True,
        }
        if cudnn_conv_use_max_workspace is not None:
            cuda_opts["cudnn_conv_use_max_workspace"] = "1" if cudnn_conv_use_max_workspace else "0"
        return [("CUDAExecutionProvider", cuda_opts)]
    return ["CPUExecutionProvider"]


def create_ort_session_options(
    intra_threads: int = 2,
    inter_threads: int = 1,
    is_cuda: bool = False,
    *,
    enable_mem_pattern: bool | None = None,
    enable_mem_reuse: bool | None = None,
):
    """Build CPU/GPU-friendly ONNX Runtime SessionOptions."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    if is_cuda:
        if enable_mem_pattern is None:
            # RTX 2060 6GB Pro-Max benchmark: enable_mem_pattern=False saves ~1.5 GB VRAM
            # (RetouchNet 768px: 1910->1076 MB, MI-GAN: 902->484 MB, ColorNet: 202->100 MB) at 0 ms cost.
            mem_pat_env = ceivi_env_str("ORT_MEM_PATTERN", "0").strip().lower()
            opts.enable_mem_pattern = mem_pat_env in ("1", "true", "yes", "on")
        else:
            opts.enable_mem_pattern = enable_mem_pattern
        opts.enable_cpu_mem_arena = True
    else:
        opts.enable_mem_pattern = False if enable_mem_pattern is None else enable_mem_pattern
        opts.enable_cpu_mem_arena = False
    if enable_mem_reuse is not None:
        opts.enable_mem_reuse = enable_mem_reuse
    return opts


# Singleton cached device info
DEVICE_INFO: DeviceInfo = detect_device()
