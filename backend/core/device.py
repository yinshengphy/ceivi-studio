"""Unified hardware & device detection for Linux RTX 2060 (6GB VRAM) and CPU VMs.

Reads:
  - PIXCAKE_DEVICE=auto|cuda|cpu (default: auto)
  - PIXCAKE_VRAM_LIMIT_MB=4500   (default: 4500 MB safe budget for 6GB RTX 2060)
  - PIXCAKE_MATTING_ENGINE=auto|ben2|birefnet_matting|birefnet_lite|birefnet|modnet
  - PIXCAKE_FACE_PARSING_ENGINE=auto|easyportrait|mediapipe
  - PIXCAKE_POSE_ENGINE=auto|rtmw|mediapipe
  - PIXCAKE_INPAINT_ENGINE=auto|migan|lama
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Any, List, Tuple

logger = logging.getLogger("pixcake.device")


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda" | "cpu"
    requested_device: str
    gpu_name: str
    vram_total_mb: int
    vram_limit_mb: int
    cpu_ram_limit_mb: int
    matting_engine: str  # "ben2" | "birefnet_matting" | "birefnet_lite" | "modnet"
    face_parsing_engine: str  # "easyportrait" | "mediapipe"
    pose_engine: str  # "rtmw" | "mediapipe"
    inpaint_engine: str  # "auto" | "migan" | "lama"
    unload_heavy_after_use: bool
    fp16_capable: bool
    ort_available_providers: Tuple[str, ...]
    active_ort_provider: str


def _query_nvidia_smi() -> Tuple[str, int]:
    """Query GPU name and total VRAM (MB) via nvidia-smi without requiring PyTorch."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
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


def _resolve_matting_engine(use_cuda: bool) -> str:
    req = os.environ.get("PIXCAKE_MATTING_ENGINE", "auto").strip().lower()
    if req == "birefnet":
        return "birefnet_lite"
    if req in ("ben2", "birefnet_matting", "birefnet_lite", "modnet"):
        return req
    # On RTX 2060 CUDA: BEN2 Base 1024px FP16 (2025, MIT) runs on Tensor Cores (~50ms, ~720MB VRAM).
    # On CPU-first K3s pods: ear-guarded MODNet runs in ~0.35-2s (~143MB RSS).
    return "ben2" if use_cuda else "modnet"


def _resolve_face_parsing_engine() -> str:
    req = os.environ.get("PIXCAKE_FACE_PARSING_ENGINE", "auto").strip().lower()
    if req in ("easyportrait", "mediapipe"):
        return req
    # EasyPortrait FPN-ResNet50 512px (WACV 2024, Apache-2.0) runs cleanly on both CUDA (~15ms) and CPU (~1.2s).
    return "easyportrait"


def _resolve_pose_engine(use_cuda: bool) -> str:
    req = os.environ.get("PIXCAKE_POSE_ENGINE", "auto").strip().lower()
    if req in ("rtmw", "mediapipe"):
        return req
    # On CUDA GPU: YOLOX-m + RTMW-x 133-keypoint multi-person whole-body pose (~22ms total).
    # On CPU-first pods: lightweight MediaPipe Pose Lite keeps cold analysis snappy.
    return "rtmw" if use_cuda else "mediapipe"


def _resolve_inpaint_engine() -> str:
    req = os.environ.get("PIXCAKE_INPAINT_ENGINE", "auto").strip().lower()
    if req in ("auto", "migan", "lama"):
        return req
    return "auto"


def _resolve_unload_heavy_after_use(use_cuda: bool) -> bool:
    req = os.environ.get("PIXCAKE_UNLOAD_HEAVY_AFTER_USE", "auto").strip().lower()
    if req in ("1", "true", "yes", "on"):
        return True
    if req in ("0", "false", "no", "off"):
        return False
    # On CPU, release heavy on-demand ONNX sessions right after use so pod RSS stays compact.
    return not use_cuda


def detect_device() -> DeviceInfo:
    """Detect best execution device respecting PIXCAKE_DEVICE and RTX 2060 6GB / CPU budgets."""
    requested = os.environ.get("PIXCAKE_DEVICE", "auto").strip().lower()
    if requested not in ("auto", "cuda", "cpu"):
        requested = "auto"

    default_vram_limit = int(os.environ.get("PIXCAKE_VRAM_LIMIT_MB", "4500"))
    cpu_ram_limit = int(os.environ.get("PIXCAKE_CPU_RAM_LIMIT_MB", "2400"))
    providers = _detect_ort_providers()
    has_ort_cuda = "CUDAExecutionProvider" in providers
    gpu_name, vram_total_mb = _query_nvidia_smi()

    use_cuda = False
    if requested == "cuda":
        if has_ort_cuda:
            use_cuda = True
        else:
            logger.warning(
                "PIXCAKE_DEVICE=cuda requested, but CUDAExecutionProvider is unavailable "
                "(available: %s). Falling back safely to CPUExecutionProvider.",
                providers,
            )
    elif requested == "auto":
        use_cuda = has_ort_cuda and (bool(gpu_name) or has_ort_cuda)

    matting_engine = _resolve_matting_engine(use_cuda)
    face_parsing_engine = _resolve_face_parsing_engine()
    pose_engine = _resolve_pose_engine(use_cuda)
    inpaint_engine = _resolve_inpaint_engine()
    unload_heavy = _resolve_unload_heavy_after_use(use_cuda)

    if use_cuda:
        effective_name = gpu_name or "NVIDIA CUDA GPU"
        # Respect physical VRAM with safety margin for display/CUDA context (~1.2GB)
        if vram_total_mb > 0:
            safe_cap = max(1500, vram_total_mb - 1200)
            vram_limit_mb = min(default_vram_limit, safe_cap)
        else:
            vram_limit_mb = default_vram_limit
        return DeviceInfo(
            device="cuda",
            requested_device=requested,
            gpu_name=effective_name,
            vram_total_mb=vram_total_mb,
            vram_limit_mb=vram_limit_mb,
            cpu_ram_limit_mb=cpu_ram_limit,
            matting_engine=matting_engine,
            face_parsing_engine=face_parsing_engine,
            pose_engine=pose_engine,
            inpaint_engine=inpaint_engine,
            unload_heavy_after_use=unload_heavy,
            fp16_capable=True,  # RTX 2060 Turing & newer support FP16 Tensor Cores
            ort_available_providers=providers,
            active_ort_provider="CUDAExecutionProvider",
        )

    return DeviceInfo(
        device="cpu",
        requested_device=requested,
        gpu_name="CPU (No CUDA GPU detected)",
        vram_total_mb=0,
        vram_limit_mb=default_vram_limit,
        cpu_ram_limit_mb=cpu_ram_limit,
        matting_engine=matting_engine,
        face_parsing_engine=face_parsing_engine,
        pose_engine=pose_engine,
        inpaint_engine=inpaint_engine,
        unload_heavy_after_use=unload_heavy,
        fp16_capable=False,
        ort_available_providers=providers,
        active_ort_provider="CPUExecutionProvider",
    )


def get_ort_providers_and_options(
    device_info: DeviceInfo,
    model_vram_limit_mb: int | None = None,
) -> List[Any]:
    """Return ONNX Runtime provider list with VRAM cap for CUDAExecutionProvider."""
    if device_info.device == "cuda" and "CUDAExecutionProvider" in device_info.ort_available_providers:
        cap_mb = min(
            device_info.vram_limit_mb,
            model_vram_limit_mb or device_info.vram_limit_mb,
        )
        cuda_opts = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": int(cap_mb) * 1024 * 1024,
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": True,
        }
        return [
            ("CUDAExecutionProvider", cuda_opts),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def create_ort_session_options(
    intra_threads: int = 2,
    inter_threads: int = 1,
    is_cuda: bool = False,
):
    """Build CPU/GPU-friendly ONNX Runtime SessionOptions.

    Crucially disables ORT CPU memory arena & mem pattern on CPU-only pods so large
    intermediate tensors (e.g. BiRefNet/LaMa) are immediately returned to OS instead
    of accumulating multi-GB RSS arenas and triggering Linux OOM Killer (Exit 137).
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    if is_cuda:
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
    else:
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
    return opts


# Singleton cached device info
DEVICE_INFO: DeviceInfo = detect_device()
