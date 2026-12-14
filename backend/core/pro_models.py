"""Strict Self-Trained Pro-Max Model Registry & Session Manager (Zero-Fallback).

Manages the 3 required self-trained FP16 ONNX models baked into Ceivi Studio:
  1. `colornet_pro`   — ColorNet-Pro-Max v5 (256px 5-style 3-zone [skin/cloth/bg] 33^3 3D LUT, 70.3 MB)
  2. `parsematte_pro` — Parse-Pro-Max (ConvNeXt-Small 512px, 11-class + native 2ch glasses, 95.0 MB)
  3. `retouchnet_pro` — RetouchNet-Commercial (768px 2-output clean/delta skin retouch, 125.1 MB)

Strict zero-fallback guarantees:
  - Every Pro-Max model has exactly ONE pinned filename & SHA-256 checksum (all historical
    v1/v2/v4/teacher/4-head backup variants have been removed).
  - Always required: missing, tampered, or unloadable weights raise `StrictModelUnavailableError`
    (HTTP 503) and NEVER silently fall back to legacy open-source models or rule approximations.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import WEIGHTS_DIR
from core.device import (
    DEVICE_INFO,
    DeviceInfo,
    create_ort_session_options,
    cuda_free_memory_mib,
    get_ort_providers_and_options,
)
from core.env import ceivi_env_int, ceivi_env_str
from core.model_manager import StrictModelUnavailableError, compute_file_sha256

logger = logging.getLogger("ceivi.pro_models")

_FALSY = ("0", "false", "no", "off")

_COLORNET_V5_FILENAME = "colornet_promax_v5_multistyle_3zone.fp16.onnx"
_PARSE_PROMAX_FILENAME = "parse_promax_small_512.fp16.onnx"
_RETOUCHNET_COMMERCIAL_FILENAME = "retouchnet_commercial_768.fp16.onnx"
_COLORNET_VALID_STYLES: Tuple[int, ...] = (0, 1, 2, 3, 4)

# Single exact pinned SHA-256 weight per Pro-Max model (zero backup/legacy variants).
PRO_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "colornet_pro": {
        "license": "Self-Trained Research (ColorNet-Pro-Max v5 3-Layer Distilled + PPR10K + FiveK + Film)",
        "engine": "onnxruntime",
        "engine_name": "colornet_promax_v5",
        "fixed_shape": True,
        "estimated_vram_mb": 260,
        "filename": _COLORNET_V5_FILENAME,
        "default_filename": _COLORNET_V5_FILENAME,
        "sha256": "ee7576327e1d5b98a6b0b495a6d16f3cd8a5297b5887c9def647941f947f08ee",
        "styles": _COLORNET_VALID_STYLES,
        "lut_zones": 3,
        "channels": 6,
        "input_size": 256,
        "description": "Ceivi-ColorNet-Pro-Max v5 (256px single-pass 5-style [0..4], 10 sliders + 3-zone [skin/cloth/bg] 33^3 3D LUT, FP16)",
    },
    "parsematte_pro": {
        "license": "Self-Trained Research (CelebAMask-HQ / EasyPortrait / P3M-10k)",
        "engine": "onnxruntime",
        "engine_name": "parse_promax",
        "fixed_shape": True,
        "estimated_vram_mb": 400,
        "filename": _PARSE_PROMAX_FILENAME,
        "default_filename": _PARSE_PROMAX_FILENAME,
        "sha256": "8d2e11b83fe2b65dfdc103281b8c3d830a34ead14437158173607a58a42e7742",
        "input_size": 512,
        "native_glasses_2ch": True,
        "description": "Ceivi-Parse-Pro-Max (ConvNeXt-Small 512px, 11-class + native 2ch glasses [frame,lens], FP16)",
    },
    "retouchnet_pro": {
        "license": "Self-Trained Research (BeautyGRPO-Distilled Commercial Retouch + FFHQR)",
        "engine": "onnxruntime",
        "engine_name": "retouchnet_commercial",
        "fixed_shape": True,
        "estimated_vram_mb": 1200,
        "filename": _RETOUCHNET_COMMERCIAL_FILENAME,
        "default_filename": _RETOUCHNET_COMMERCIAL_FILENAME,
        "sha256": "d3ff85338d88694b632c03e1e5c1925c32b92f1e1725b1f199c81e935666ae88",
        "input_size": 768,
        "output_mode": "clean_delta",
        "description": "Ceivi-RetouchNet-Commercial (768px BeautyGRPO-distilled clean/delta skin retouch, FP16)",
    },
}

# Extended self-trained Pro models & PASS 0 clarity models (pinned SHA-256).
# Kept separate from strict 3-model `PRO_MODEL_SPECS` / `REQUIRED_PRO_MODELS` so zero-fallback core
# guarantees and health `pro_models` schema remain 100% backward-compatible.
# On RTX 2060 6GB CUDA, models with `preload=True` (and clarity models when `CEIVI_RESIDENT_ALL=1`)
# stay resident simultaneously in VRAM (~3.18 GB total static weights, >1.5 GB headroom).
OPTIONAL_PRO_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "facesculpt_pro": {
        "env_flag": "PRO_SCULPTFLOW",
        "license": "Self-Trained Research (Ceivi-FaceSculpt-Pro v1.2, ConvNeXt-Tiny 256px FP16)",
        "engine": "onnxruntime",
        "engine_name": "facesculpt_promax_256",
        "fixed_shape": False,  # dynamic batch N=1..4 faces
        "preload": True,
        "estimated_vram_mb": 150,
        "filename": "facesculpt_promax_256.fp16.onnx",
        "default_filename": "facesculpt_promax_256.fp16.onnx",
        "sha256": "e3476cad9d07966d49870b55a52a04280edaeb10b134ae370ecedb6e46c8a212",
        "input_size": 256,
        "child_threshold": 0.40,
        "description": "Ceivi-FaceSculpt-Pro (256px 3-basis face sculpting flow + age/gender/shape auto-weights, FP16, 54.8 MB)",
    },
    "bodysculpt_pro": {
        "env_flag": "PRO_SCULPTFLOW",
        "license": "Self-Trained Research (Ceivi-BodySculpt-Pro v1.2, ConvNeXt-Tiny 512px FP16)",
        "engine": "onnxruntime",
        "engine_name": "bodysculpt_promax_512",
        "fixed_shape": True,
        "preload": True,
        "estimated_vram_mb": 180,
        "filename": "bodysculpt_promax_512.fp16.onnx",
        "default_filename": "bodysculpt_promax_512.fp16.onnx",
        "sha256": "308767ad817b2f7eb09a9b56673a8174ff55d0c64ca0abafdb9ab012ee20164c",
        "input_size": 512,
        "description": "Ceivi-BodySculpt-Pro (512px 3-basis body flow + foot-anchored 1D leg params + bg reveal mask, FP16, 55.0 MB)",
    },
    "clutterseg_pro": {
        "env_flag": "PRO_CLUTTERSEG",
        "license": "Self-Trained / Fine-Tuned Research (Ceivi-ClutterSeg M 640px FP16)",
        "engine": "onnxruntime",
        "engine_name": "ceivi_clutterseg_m",
        "fixed_shape": True,
        "preload": False,
        "enable_cpu_mem_arena": False,
        "estimated_vram_mb": 140,
        "filename": "ceivi_clutterseg_m.fp16.onnx",
        "default_filename": "ceivi_clutterseg_m.fp16.onnx",
        "sha256": "f54c577028b57ff81cdb15e787614c17b625612c0a9e4572ba763b63023eecd4",
        "input_size": 640,
        "description": "Ceivi-ClutterSeg M (640px instance segmentation for automatic passerby & clutter detection with protagonist/prop protection, FP16, 42.9 MiB)",
    },
    "erasediff_unet": {
        "env_flag": "PRO_ERASEDIFF",
        "license": "Self-Trained Research (Ceivi-EraseDiff SD1.5-Inpaint + Rank-32 Object-Removal LoRA + 4-Step LCM, Per-Channel Weight-Only INT8)",
        "engine": "onnxruntime",
        "engine_name": "ceivi_erasediff_int8",
        "fixed_shape": True,
        "preload": False,
        "disabled_optimizers": ("ConstantFolding",),
        "cudnn_conv_use_max_workspace": False,
        "enable_cpu_mem_arena": False,
        "estimated_vram_mb": 950,
        "arena_limit_mb": 2600,
        "filename": "ceivi_erasediff_unet.int8.onnx",
        "default_filename": "ceivi_erasediff_unet.int8.onnx",
        "sha256": "4b20ff5e6d694b615b9f02f826ec97a771392ff87b94031f9c0696be3b24c0c8",
        "input_size": 64,
        "description": "Ceivi-EraseDiff 4-Step UNet (baked removal prompt, ZERO CLIP, opset-19 Weight-Only INT8, 822 MiB / ~940 MiB VRAM)",
    },
    "erasediff_vae": {
        "env_flag": "PRO_ERASEDIFF",
        "license": "Self-Trained / Distilled Research (Ceivi-EraseDiff Unified Enc+Dec FP16 VAE)",
        "engine": "onnxruntime",
        "engine_name": "ceivi_erasediff_vae_fp16",
        "fixed_shape": True,
        "preload": False,
        "cudnn_conv_use_max_workspace": False,
        "cudnn_conv_algo_search": "HEURISTIC",
        "enable_cpu_mem_arena": False,
        "estimated_vram_mb": 230,
        "arena_limit_mb": 2600,
        "filename": "ceivi_erasediff_vae.fp16.onnx",
        "default_filename": "ceivi_erasediff_vae.fp16.onnx",
        "sha256": "efc38cb5bc670c80c0ed8955ebb179ca9c28967d2ed48b6dff5d90334f48e4bf",
        "input_size": 512,
        "description": "Ceivi-EraseDiff Unified Single-File FP16 VAE (Encoder+Decoder via ONNX If branch, 160 MiB / ~218 MiB VRAM)",
    },
    "clarity_sr_pro": {
        "env_flag": "PRO_CLARITY",
        "license": "BSD-3-Clause (Real-ESRGAN-x2plus FP16 ONNX)",
        "engine": "onnxruntime",
        "engine_name": "realesrgan_x2",
        "fixed_shape": False,
        "preload": False,
        "estimated_vram_mb": 240,
        "filename": "real_esrgan_x2.fp16.onnx",
        "default_filename": "real_esrgan_x2.fp16.onnx",
        "sha256": "e0e9d002a4dabd23e2f87da20a1a676745097f9c77dcd7d32d359b679a55be48",
        "scale": 2,
        "description": "PASS 0 Whole-Image 2x Super-Resolution & Deblur (Real-ESRGAN-x2plus FP16, tiled, 33 MB)",
    },
    "clarity_face_pro": {
        "env_flag": "PRO_CLARITY",
        "license": "Research / Non-Commercial (GPEN-BFR-512 FP16 ONNX)",
        "engine": "onnxruntime",
        "engine_name": "gpen_bfr_512",
        "fixed_shape": True,
        "preload": False,
        "estimated_vram_mb": 280,
        "filename": "gpen_bfr_512.fp16.onnx",
        "default_filename": "gpen_bfr_512.fp16.onnx",
        "sha256": "4a2ee22e9656bdb37bb7b1a73c0d12030b25e0758507dad885b47dceadf9a487",
        "input_size": 512,
        "description": "PASS 0 High-Fidelity Face Restoration (GPEN-BFR-512 FP16, 80% blend + Parse-Pro-Max gating, 140 MB)",
    },
    "clarity_yunet": {
        "env_flag": "PRO_CLARITY",
        "license": "MIT (OpenCV Zoo YuNet 2023mar 5-point face detector, CPU 0 MB VRAM)",
        "engine": "opencv_yunet",
        "engine_name": "yunet_2023mar",
        "fixed_shape": False,
        "preload": False,
        "estimated_vram_mb": 0,
        "filename": "yunet_2023mar.onnx",
        "default_filename": "yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "description": "PASS 0 Fast 5-Point Face Landmark Detector (YuNet 228 KB, CPU-only)",
    },
}

ALL_PRO_MODEL_SPECS: Dict[str, Dict[str, Any]] = {**PRO_MODEL_SPECS, **OPTIONAL_PRO_MODEL_SPECS}

REQUIRED_PRO_MODELS: Tuple[str, ...] = ("colornet_pro", "parsematte_pro", "retouchnet_pro")

_BUNDLED_PRO_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "pro_weights"


def pro_weights_dir() -> Path:
    custom = ceivi_env_str("PRO_WEIGHTS_DIR", "").strip()
    if custom:
        return Path(custom)
    return WEIGHTS_DIR


def pro_weights_search_dirs() -> List[Path]:
    custom = ceivi_env_str("PRO_WEIGHTS_DIR", "").strip()
    if custom:
        return [Path(custom)]
    dirs = [WEIGHTS_DIR]
    if _BUNDLED_PRO_WEIGHTS_DIR != WEIGHTS_DIR:
        dirs.append(_BUNDLED_PRO_WEIGHTS_DIR)
    return dirs


def default_color_style() -> int:
    raw = ceivi_env_str("PRO_COLOR_STYLE", "").strip()
    if raw:
        try:
            val = int(raw)
            if val in _COLORNET_VALID_STYLES:
                return val
        except ValueError:
            pass
    return 0


class ProModelManager:
    """Thread-safe strict lifecycle & SHA-256 manager for the 3 required Pro-Max FP16 ONNX models."""

    def __init__(self, device_info: DeviceInfo = DEVICE_INFO) -> None:
        self.device_info = device_info
        self._global_lock = threading.Lock()
        self._locks: Dict[str, threading.Lock] = {}
        self._sessions: Dict[str, Any] = {}
        self._providers: Dict[str, str] = {}
        self._loaded_paths: Dict[str, Path] = {}
        self._verified_sha256: Dict[str, str] = {}
        self._errors: Dict[str, str] = {}
        self._last_used: Dict[str, float] = {}

    def _lock_for_key(self, key: str) -> threading.Lock:
        with self._global_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def verify_sha256_enabled(self) -> bool:
        return ceivi_env_str("VERIFY_WEIGHT_SHA256", "1").strip().lower() not in _FALSY

    def colornet_multistyle_order(self) -> Tuple[int, ...]:
        return _COLORNET_VALID_STYLES

    def colornet_lut_zones(self, style: Optional[int] = None) -> int:
        _ = style
        return 3

    def _session_key(self, name: str, style: Optional[int] = None) -> str:
        _ = style
        if name == "colornet_pro":
            return "colornet_pro:multistyle"
        return name

    def candidate_paths(self, name: str, style: Optional[int] = None) -> List[Path]:
        _ = style
        fname = ALL_PRO_MODEL_SPECS[name]["filename"]
        return [wdir / fname for wdir in pro_weights_search_dirs()]

    def resolve_weight_path(self, name: str, style: Optional[int] = None) -> Optional[Path]:
        for cand in self.candidate_paths(name, style=style):
            if cand.exists() and cand.stat().st_size > 10_000:
                return cand
        return None

    def expected_sha256(self, name: str, path: Path) -> Optional[str]:
        spec = ALL_PRO_MODEL_SPECS.get(name)
        if not spec or path.name != spec["filename"]:
            return None
        return str(spec["sha256"]).strip().lower()

    def verify_weight(self, name: str, path: Path) -> bool:
        if not path.exists() or path.stat().st_size <= 10_000:
            return False
        if not self.verify_sha256_enabled():
            return True
        expected = self.expected_sha256(name, path)
        if not expected:
            self._errors[name] = f"Unpinned Pro weight filename: {path.name}"
            logger.error(self._errors[name])
            return False
        st = path.stat()
        sig = f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{expected}"
        if self._verified_sha256.get(str(path.resolve())) == sig:
            return True
        actual = compute_file_sha256(path)
        if actual != expected:
            msg = (
                f"SHA-256 mismatch for Pro model {name} ({path.name}): "
                f"expected {expected[:16]}..., got {actual[:16]}..."
            )
            self._errors[name] = msg
            logger.error(msg)
            return False
        self._verified_sha256[str(path.resolve())] = sig
        self._errors.pop(name, None)
        return True

    def is_weight_ready(self, name: str) -> bool:
        path = self.resolve_weight_path(name)
        if path is None:
            return False
        return self.verify_weight(name, path)

    def missing_required_models(self) -> List[str]:
        return [name for name in REQUIRED_PRO_MODELS if not self.is_weight_ready(name)]

    def available_color_styles(self) -> List[int]:
        return list(_COLORNET_VALID_STYLES) if self.is_weight_ready("colornet_pro") else []

    def active_variant_engine_name(self, name: str, style: Optional[int] = None) -> str:
        _ = style
        return str(ALL_PRO_MODEL_SPECS[name]["engine_name"])

    def _use_cuda_for(self, name: str) -> bool:
        if self.device_info.device != "cuda":
            return False
        if name == "colornet_pro":
            dev_pref = ceivi_env_str("PRO_COLOR_DEVICE", "auto").strip().lower()
            if dev_pref == "cpu":
                return False
        return True

    def _create_session(self, name: str, path: Path) -> Tuple[Any, str]:
        import onnxruntime as ort

        spec = ALL_PRO_MODEL_SPECS[name]
        est_vram = int(spec.get("estimated_vram_mb", 512))
        cpu_threads = ceivi_env_int("ORT_THREADS", min(4, os.cpu_count() or 2))
        use_cuda = self._use_cuda_for(name)
        sess_opts = create_ort_session_options(
            intra_threads=max(1, cpu_threads),
            inter_threads=1,
            is_cuda=use_cuda,
            enable_cpu_mem_arena=spec.get("enable_cpu_mem_arena"),
        )
        if use_cuda:
            spec_arena = spec.get("arena_limit_mb")
            model_limit = int(spec_arena) if spec_arena is not None else (est_vram + 512)
            providers = get_ort_providers_and_options(
                self.device_info,
                model_vram_limit_mb=model_limit,
                fixed_shape=bool(spec.get("fixed_shape", True)),
                cudnn_conv_use_max_workspace=spec.get("cudnn_conv_use_max_workspace"),
                cudnn_conv_algo_search=spec.get("cudnn_conv_algo_search"),
            )
        else:
            providers = ["CPUExecutionProvider"]

        kwargs: Dict[str, Any] = {"sess_options": sess_opts, "providers": providers}
        disabled_opts = spec.get("disabled_optimizers")
        if disabled_opts:
            kwargs["disabled_optimizers"] = list(disabled_opts)

        sess = ort.InferenceSession(str(path), **kwargs)
        active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
        if use_cuda and active != "CUDAExecutionProvider":
            raise RuntimeError(
                f"Strict CUDA mode: Pro model '{name}' initialized with {active} instead of CUDAExecutionProvider."
            )
        return sess, active

    def get_session(self, name: str, style: Optional[int] = None) -> Optional[Any]:
        key = self._session_key(name, style=style)
        if key in self._sessions:
            self._last_used[key] = time.time()
            return self._sessions[key]

        with self._global_lock:
            if key in self._sessions:
                self._last_used[key] = time.time()
                return self._sessions[key]

            path = self.resolve_weight_path(name, style=style)
            if path is None:
                return None
            if not self.verify_weight(name, path):
                return None

            try:
                sess, provider = self._create_session(name, path)
                self._sessions[key] = sess
                self._providers[key] = provider
                self._loaded_paths[key] = path
                self._last_used[key] = time.time()
                self._errors.pop(name, None)
                logger.info(
                    "Loaded Pro model %s (%s, %.1f MB) via %s",
                    key,
                    path.name,
                    path.stat().st_size / (1024 * 1024),
                    provider,
                )
                return sess
            except Exception as exc:
                self._errors[name] = str(exc)
                logger.warning("Failed to load Pro model %s: %s", key, exc)
                return None

    def require_session(self, name: str, style: Optional[int] = None) -> Any:
        sess = self.get_session(name, style=style)
        if sess is not None:
            return sess
        key = self._session_key(name, style=style)
        cands = self.candidate_paths(name, style=style)
        err = self._errors.get(name) or f"weight file missing (expected {cands[0]})"
        raise StrictModelUnavailableError(key, err)

    def lock_for(self, name: str, style: Optional[int] = None) -> threading.Lock:
        return self._lock_for_key(self._session_key(name, style=style))

    def _warmup_session(self, key: str, sess: Any) -> None:
        try:
            import numpy as np

            dtype_map = {
                "tensor(float)": np.float32,
                "tensor(float16)": np.float16,
                "tensor(int64)": np.int64,
                "tensor(int32)": np.int32,
                "tensor(uint8)": np.uint8,
                "tensor(bool)": np.bool_,
            }
            feeds: Dict[str, Any] = {}
            for inp in sess.get_inputs():
                dt = dtype_map.get(getattr(inp, "type", ""), np.float32)
                if dt is np.bool_ and not inp.shape:
                    feeds[inp.name] = np.array(True, dtype=np.bool_)
                    continue
                shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
                arr = np.zeros(tuple(shape), dtype=dt)
                if inp.name == "timestep":
                    arr.fill(999)
                feeds[inp.name] = arr
            with self._lock_for_key(key):
                sess.run(None, feeds)
                # For unified EraseDiff VAE, warm both encode (True) and decode (False) branches
                if "is_encode" in feeds:
                    feeds["is_encode"] = np.array(False, dtype=np.bool_)
                    sess.run(None, feeds)
            logger.info("Warmed up Pro ONNX session %s (%s)", key, self._providers.get(key, "unknown"))
        except Exception as exc:
            logger.debug("Pro ONNX warmup skipped for %s: %s", key, exc)

    def is_resident_all_cuda(self) -> bool:
        if self.device_info.device != "cuda":
            return False
        raw = ceivi_env_str("RESIDENT_ALL", "auto").strip().lower()
        if raw in _FALSY:
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        if self.device_info.vram_limit_mb < 4200:
            return False
        return self.device_info.vram_total_mb == 0 or self.device_info.vram_total_mb >= 5500

    def _resident_all_cuda(self) -> bool:
        return self.is_resident_all_cuda()

    def prepare_cuda_headroom(
        self,
        *,
        keep: Sequence[str] = (),
        min_free_vram_mb: int = 1600,
    ) -> List[str]:
        """Evict heavy non-essential CUDA sessions when free VRAM is tight on shared-GPU pods."""
        if self.device_info.device != "cuda" or self.is_resident_all_cuda():
            return []
        excluded = set(keep)
        evicted: List[str] = []
        gc.collect()
        free_mb = cuda_free_memory_mib()
        if free_mb is not None and free_mb >= min_free_vram_mb:
            return []
        # Evict heaviest optional/retouch models first until free VRAM reaches target headroom
        priority = (
            "clarity_face_pro",
            "clarity_sr_pro",
            "clutterseg_pro",
            "retouchnet_pro",
            "erasediff_unet",
            "erasediff_vae",
            "bodysculpt_pro",
            "facesculpt_pro",
            "parsematte_pro",
            "colornet_pro",
        )
        for name in priority:
            key = self._session_key(name)
            if name in excluded or key in excluded:
                continue
            if self._providers.get(key) != "CUDAExecutionProvider":
                continue
            if self.unload_session(key):
                evicted.append(key)
                free_mb = cuda_free_memory_mib()
                if free_mb is not None and free_mb >= min_free_vram_mb:
                    break
        if evicted:
            logger.info(
                "Freed CUDA headroom (evicted=%s, free_vram=%s MiB)",
                ",".join(evicted),
                cuda_free_memory_mib(),
            )
        return evicted

    def warmup_active_models(self) -> List[str]:
        """Preload & warm up core Pro-Max + active extended ONNX models safely within VRAM/RAM budgets."""
        warmed: List[str] = []
        resident_all = self.is_resident_all_cuda()

        candidate_names: List[str] = list(REQUIRED_PRO_MODELS)
        for name, spec in OPTIONAL_PRO_MODEL_SPECS.items():
            if spec.get("engine") != "onnxruntime":
                continue
            if spec.get("preload", False) or resident_all:
                candidate_names.append(name)

        for name in candidate_names:
            if name in OPTIONAL_PRO_MODEL_SPECS and not self.is_active(name):
                continue
            path = self.resolve_weight_path(name)
            if path is None:
                continue
            sess = self.get_session(name)
            if sess is not None:
                key = self._session_key(name)
                if self._providers.get(key) == "CUDAExecutionProvider":
                    self._warmup_session(key, sess)
                warmed.append(key)
                gc.collect()
        return warmed

    def is_active(self, name: str) -> bool:
        """True when model weight is present & verified and not disabled by its optional env_flag."""
        spec = ALL_PRO_MODEL_SPECS.get(name)
        if not spec:
            return False
        env_flag = spec.get("env_flag")
        if env_flag and ceivi_env_str(str(env_flag), "auto").strip().lower() in _FALSY:
            return False
        return self.is_weight_ready(name)

    def is_clarity_active(self) -> bool:
        """True when at least one PASS 0 clarity enhancement model (SR or face) is active."""
        return self.is_active("clarity_sr_pro") or self.is_active("clarity_face_pro")

    def is_erasediff_active(self) -> bool:
        """True when both EraseDiff INT8 UNet and Unified FP16 VAE are verified & active."""
        return self.is_active("erasediff_unet") and self.is_active("erasediff_vae")

    def is_clutterseg_active(self) -> bool:
        """True when Ceivi-ClutterSeg M is verified & active."""
        return self.is_active("clutterseg_pro")

    def is_sculptflow_active(self) -> bool:
        """True when FaceSculpt-Pro or BodySculpt-Pro is verified & active."""
        return self.is_active("facesculpt_pro") or self.is_active("bodysculpt_pro")

    def unload_session(self, key: str) -> bool:
        lock = self._lock_for_key(key)
        with lock:
            inst = self._sessions.pop(key, None)
            self._providers.pop(key, None)
            self._loaded_paths.pop(key, None)
            if inst is not None:
                try:
                    if hasattr(inst, "close"):
                        inst.close()
                except Exception:
                    pass
                del inst
                gc.collect()
                _trim_process_heap()
                logger.info("Unloaded Pro model %s", key)
                return True
            return False

    def unload_cuda_models(self, exclude: Sequence[str] = ()) -> List[str]:
        if self.device_info.device != "cuda":
            return []
        excluded = set(exclude)
        evicted: List[str] = []
        for key in list(self._sessions.keys()):
            base = key.split(":", 1)[0]
            if key in excluded or base in excluded:
                continue
            if self._providers.get(key) == "CUDAExecutionProvider":
                if self.unload_session(key):
                    evicted.append(key)
        return evicted

    def current_estimated_vram_mb(self) -> int:
        total = 0
        for key in self._sessions:
            if self._providers.get(key) == "CUDAExecutionProvider":
                base = key.split(":", 1)[0]
                total += int(ALL_PRO_MODEL_SPECS.get(base, {}).get("estimated_vram_mb", 0))
        return total

    def active_engines_report(self) -> Dict[str, str]:
        clarity_parts: List[str] = []
        if self.is_active("clarity_sr_pro"):
            clarity_parts.append(OPTIONAL_PRO_MODEL_SPECS["clarity_sr_pro"]["engine_name"])
        if self.is_active("clarity_face_pro"):
            clarity_parts.append(OPTIONAL_PRO_MODEL_SPECS["clarity_face_pro"]["engine_name"])
        clarity_eng = "+".join(clarity_parts) if clarity_parts else "disabled"

        sculpt_parts: List[str] = []
        if self.is_active("facesculpt_pro"):
            sculpt_parts.append(OPTIONAL_PRO_MODEL_SPECS["facesculpt_pro"]["engine_name"])
        if self.is_active("bodysculpt_pro"):
            sculpt_parts.append(OPTIONAL_PRO_MODEL_SPECS["bodysculpt_pro"]["engine_name"])
        sculpt_eng = "+".join(sculpt_parts) if sculpt_parts else "disabled"

        return {
            "clarity": clarity_eng,
            "color": PRO_MODEL_SPECS["colornet_pro"]["engine_name"],
            "parsing": PRO_MODEL_SPECS["parsematte_pro"]["engine_name"],
            "matting": "modnet",
            "retouch": PRO_MODEL_SPECS["retouchnet_pro"]["engine_name"],
            "sculpt": sculpt_eng,
            "clutter": (
                OPTIONAL_PRO_MODEL_SPECS["clutterseg_pro"]["engine_name"]
                if self.is_clutterseg_active()
                else "disabled"
            ),
            "inpaint": (
                "ceivi_erasediff_int8+vae_fp16"
                if self.is_erasediff_active()
                else "disabled"
            ),
        }

    def status_report(self) -> Dict[str, Dict[str, Any]]:
        report: Dict[str, Dict[str, Any]] = {}
        for name, spec in PRO_MODEL_SPECS.items():
            key = self._session_key(name)
            path = self.resolve_weight_path(name)
            present = path is not None
            pinned = bool(path is not None and self.expected_sha256(name, path) is not None)
            ready = bool(present and self.verify_weight(name, path)) if present else False
            entry: Dict[str, Any] = {
                "active": ready,
                "required": True,
                "weightPresent": present,
                "weightFile": spec["filename"],
                "weightSizeMb": round(path.stat().st_size / (1024 * 1024), 2) if path is not None else 0.0,
                "sha256Pinned": pinned,
                "loaded": key in self._sessions,
                "provider": self._providers.get(key, "unloaded"),
                "estimatedVramMb": int(spec["estimated_vram_mb"]),
                "license": spec["license"],
                "description": spec["description"],
                "error": self._errors.get(name),
            }
            if name == "colornet_pro":
                entry["defaultStyle"] = default_color_style()
                entry["availableStyles"] = list(_COLORNET_VALID_STYLES) if ready else []
                entry["multistyle"] = True
                entry["lutZones"] = 3
            elif name == "parsematte_pro":
                entry["inputSize"] = int(spec["input_size"])
                entry["nativeGlasses2ch"] = True
            elif name == "retouchnet_pro":
                entry["inputSize"] = int(spec["input_size"])
                entry["outputMode"] = str(spec["output_mode"])
            report[name] = entry
        return report

    def extended_status_report(self) -> Dict[str, Dict[str, Any]]:
        """Status telemetry for extended self-trained & clarity Pro models (SculptFlow, ClutterSeg, EraseDiff, Clarity)."""
        report: Dict[str, Dict[str, Any]] = {}
        for name, spec in OPTIONAL_PRO_MODEL_SPECS.items():
            key = self._session_key(name)
            path = self.resolve_weight_path(name)
            present = path is not None
            ready = self.is_active(name)
            report[name] = {
                "active": ready,
                "weightPresent": present,
                "weightFile": spec["filename"],
                "weightSizeMb": round(path.stat().st_size / (1024 * 1024), 2) if path is not None else 0.0,
                "sha256Pinned": bool(spec.get("sha256")),
                "loaded": key in self._sessions,
                "provider": self._providers.get(key, "unloaded"),
                "preload": bool(spec.get("preload", False)),
                "estimatedVramMb": int(spec["estimated_vram_mb"]),
                "description": spec["description"],
                "error": self._errors.get(name),
            }
        return report

    def shutdown(self) -> None:
        for key in list(self._sessions.keys()):
            self.unload_session(key)


_LIBC = None


def _trim_process_heap() -> None:
    """Return freed glibc heap/arena pages back to the Linux kernel after unloading large ONNX models."""
    global _LIBC
    if not sys.platform.startswith("linux"):
        return
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(_LIBC, "malloc_trim", None)
        if trim_fn is not None:
            trim_fn(0)
    except Exception:
        pass


pro_model_manager = ProModelManager()
