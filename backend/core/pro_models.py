"""Optional Self-Trained Pro Model Registry & Session Manager (Non-Commercial Research).

Manages the three unified FP16 ONNX research models trained for Ceivi Studio:
  1. `colornet_pro`   — Stage 1b Ceivi-ColorNet-Pro (256px, 10 sliders + 33^3 residual 3D LUT, 4.6 MB)
  2. `parsematte_pro` — Stage 3 v2 Ceivi-ParseMatte-Pro (512px ConvNeXt-Tiny, 11-class + glasses + alpha, 56.6 MB)
  3. `retouchnet_pro` — Stage 2 v2 Ceivi-RetouchNet-Pro (512px NAFNet-32, 4-head serial retouch, 58.9 MB)

Design guarantees:
  - Strictly separated from commercial-safe open-source `MODEL_SPECS` / `weights_manifest.json`
    so public CI, license audits, and `required_model_names_for_device` remain 100% intact.
  - Zero-friction activation (`CEIVI_USE_PRO_MODELS=auto` default): each Pro model activates
    automatically when its SHA-256-verified `.fp16.onnx` weight is present in `CEIVI_PRO_WEIGHTS_DIR`
    (default: `CEIVI_WEIGHTS_DIR`).
  - Instant rollback: set `CEIVI_USE_PRO_MODELS=0` (or per-model `CEIVI_PRO_COLOR=0`,
    `CEIVI_PRO_PARSEMATTE=0`, `CEIVI_PRO_RETOUCH=0`) to revert immediately to the open-source stack.
  - Fail-closed when explicitly forced (`=1`): missing or corrupted weight raises
    `StrictModelUnavailableError` (HTTP 503).
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import WEIGHTS_DIR
from core.device import (
    DEVICE_INFO,
    DeviceInfo,
    create_ort_session_options,
    get_ort_providers_and_options,
)
from core.env import ceivi_env_int, ceivi_env_str
from core.model_manager import StrictModelUnavailableError, compute_file_sha256

logger = logging.getLogger("ceivi.pro_models")

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")

# Pinned SHA-256 checksums for verified ColorNet v5/v4, Pro-Max (P1/P2/P3) & legacy Stage 1b/2/3 FP16 ONNX exports.
PRO_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "colornet_pro": {
        "env_flag": "PRO_COLOR",
        "license": "Non-Commercial Research (ColorNet-Pro-Max v5 3-Layer Distilled + PPR10K + FiveK + Film)",
        "engine": "onnxruntime",
        "fixed_shape": True,
        "estimated_vram_mb": 260,
        "default_filename": "colornet_promax_v5_multistyle_3zone.fp16.onnx",
        "variants": {
            "colornet_promax_v5_multistyle_3zone.fp16.onnx": {
                "sha256": "ee7576327e1d5b98a6b0b495a6d16f3cd8a5297b5887c9def647941f947f08ee",
                "multistyle": True,
                "styles": (0, 1, 2, 3, 4),
                "lut_zones": 3,
                "dual_lut": False,
                "tri_lut": True,
                "channels": 6,
                "input_size": 256,
                "estimated_vram_mb": 260,
                "engine_name": "colornet_promax_v5",
            },
            "teacher1_base384_multistyle_3zone.fp16.onnx": {
                "sha256": "0fd91eb93bc802d057e54e1fe37d8766b81c0c6c0564bf5bdb5ca6bd979e531b",
                "multistyle": True,
                "styles": (0, 1, 2, 3, 4),
                "lut_zones": 3,
                "dual_lut": False,
                "tri_lut": True,
                "channels": 6,
                "input_size": 384,
                "estimated_vram_mb": 720,
                "engine_name": "colornet_promax_v5",
            },
            "colornet_promax_v4_multistyle_3zone.fp16.onnx": {
                "sha256": "93c120f9194c76dbb43d38327ae54f2ac29e78d2e7bcd7b238d68537587f831f",
                "multistyle": True,
                "styles": (0, 1, 2, 3, 4),
                "lut_zones": 3,
                "dual_lut": False,
                "tri_lut": True,
                "channels": 6,
                "input_size": 256,
                "estimated_vram_mb": 220,
                "engine_name": "colornet_promax_v4",
            },
            "colornet_promax_multistyle_4ch.fp16.onnx": {
                "sha256": "6f6b2cfc39c1987e4f78fd2951c8b60d42d226ebe072bec2e9529f47a83b9782",
                "multistyle": True,
                "styles": (3, 4, 0),
                "lut_zones": 2,
                "dual_lut": True,
                "tri_lut": False,
                "channels": 4,
                "estimated_vram_mb": 200,
                "engine_name": "colornet_promax",
            },
            "colornet_pro_lut_4ch.fp16.onnx": {
                "sha256": "d09a7dd056964fb91ec5e9b1b5a2f549c2085739b98b2e8560860c893b5dd732",
                "style": 0,
                "lut_zones": 1,
                "channels": 4,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s0_4ch.fp16.onnx": {
                "sha256": "d09a7dd056964fb91ec5e9b1b5a2f549c2085739b98b2e8560860c893b5dd732",
                "style": 0,
                "lut_zones": 1,
                "channels": 4,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_3ch.fp16.onnx": {
                "sha256": "22404758bb9062ce0e141bfb249b085caeba0040a795fe136cd9a2aa935697ad",
                "style": 0,
                "lut_zones": 1,
                "channels": 3,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s0_3ch.fp16.onnx": {
                "sha256": "22404758bb9062ce0e141bfb249b085caeba0040a795fe136cd9a2aa935697ad",
                "style": 0,
                "lut_zones": 1,
                "channels": 3,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s1_4ch.fp16.onnx": {
                "sha256": "1741bb370db5fc492d06ab0e2efcf2fbf1fb4ddc8e9296c633e934cfae41c8e3",
                "style": 1,
                "lut_zones": 1,
                "channels": 4,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s1_3ch.fp16.onnx": {
                "sha256": "746bf2e9cab6b07371e5265b0ca268a68a608cc21391973f161905379e6424b8",
                "style": 1,
                "lut_zones": 1,
                "channels": 3,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s2_4ch.fp16.onnx": {
                "sha256": "ab29b93ff2106af38ffc8b9341677bf7753187ae808dc5f5c8bb46d1b311732b",
                "style": 2,
                "lut_zones": 1,
                "channels": 4,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
            "colornet_pro_lut_s2_3ch.fp16.onnx": {
                "sha256": "f0732be3a3b079072afb43862503400c834fc08187608961057646eef58d945e",
                "style": 2,
                "lut_zones": 1,
                "channels": 3,
                "estimated_vram_mb": 70,
                "engine_name": "colornet_pro",
            },
        },
        "description": "Ceivi-ColorNet-Pro-Max v5 (3-Layer Distilled ConvNeXt 256px, 57-dim highlight telemetry, single-pass 5-style [0..4], 10 sliders + 3-zone [skin/cloth/bg] 33^3 3D LUT, FP16)",
    },
    "parsematte_pro": {
        "env_flag": "PRO_PARSEMATTE",
        "license": "Non-Commercial Research (CelebAMask-HQ / EasyPortrait / P3M-10k)",
        "engine": "onnxruntime",
        "fixed_shape": True,
        "estimated_vram_mb": 400,
        "default_filename": "parse_promax_small_512.fp16.onnx",
        "variants": {
            "parse_promax_small_512.fp16.onnx": {
                "sha256": "8d2e11b83fe2b65dfdc103281b8c3d830a34ead14437158173607a58a42e7742",
                "has_alpha": False,
                "native_glasses_2ch": True,
                "estimated_vram_mb": 400,
                "engine_name": "parse_promax",
            },
            "parsematte_tiny_512.fp16.onnx": {
                "sha256": "f0e33a6bbfee205e5c2e6bfde1b9adcb8e09119a46919a6be052e1a8a7533bd2",
                "has_alpha": True,
                "native_glasses_2ch": False,
                "estimated_vram_mb": 380,
                "engine_name": "parsematte_pro",
            },
        },
        "description": "Ceivi-Parse-Pro-Max (ConvNeXt-Small 512px, 11-class + native 2ch glasses [frame,lens], FP16)",
    },
    "retouchnet_pro": {
        "env_flag": "PRO_RETOUCH",
        "license": "Non-Commercial Research (BeautyGRPO-Distilled Commercial Retouch + FFHQR)",
        "engine": "onnxruntime",
        "fixed_shape": True,
        "estimated_vram_mb": 1200,
        "default_filename": "retouchnet_commercial_768.fp16.onnx",
        "variants": {
            "retouchnet_commercial_768.fp16.onnx": {
                "sha256": "d3ff85338d88694b632c03e1e5c1925c32b92f1e1725b1f199c81e935666ae88",
                "input_size": 768,
                "output_mode": "clean_delta",
                "estimated_vram_mb": 1200,
                "engine_name": "retouchnet_commercial",
            },
            "retouchnet_promax_768.fp16.onnx": {
                "sha256": "38c792bd2a6095793ea62a66684279b992f8a01e4a4f701dc980dd8047af42d9",
                "input_size": 768,
                "output_mode": "4head",
                "estimated_vram_mb": 1200,
                "engine_name": "retouchnet_promax",
            },
            "retouchnet_pro_512.fp16.onnx": {
                "sha256": "926bf39b5e6907fcf17794a1c33ade9fd3893d841a70fac81caa182a9196953c",
                "input_size": 512,
                "output_mode": "4head",
                "estimated_vram_mb": 520,
                "engine_name": "retouchnet_pro",
            },
        },
        "description": "Ceivi-RetouchNet-Commercial (768px BeautyGRPO-distilled clean/delta retouch, 100% pore retention, FP16)",
    },
}

_COLORNET_V5_FILENAME = "colornet_promax_v5_multistyle_3zone.fp16.onnx"
_COLORNET_V5_TEACHER_FILENAME = "teacher1_base384_multistyle_3zone.fp16.onnx"
_COLORNET_V4_FILENAME = "colornet_promax_v4_multistyle_3zone.fp16.onnx"
_COLORNET_V2_MULTISTYLE_FILENAME = "colornet_promax_multistyle_4ch.fp16.onnx"
_COLORNET_MULTISTYLE_FILENAMES = (
    _COLORNET_V5_FILENAME,
    _COLORNET_V5_TEACHER_FILENAME,
    _COLORNET_V4_FILENAME,
    _COLORNET_V2_MULTISTYLE_FILENAME,
)
_COLORNET_VALID_STYLES = (0, 1, 2, 3, 4)

_COLORNET_STYLE_CANDIDATES: Dict[int, Tuple[str, ...]] = {
    0: (
        _COLORNET_V5_FILENAME,
        _COLORNET_V5_TEACHER_FILENAME,
        _COLORNET_V4_FILENAME,
        _COLORNET_V2_MULTISTYLE_FILENAME,
        "colornet_pro_lut_4ch.fp16.onnx",
        "colornet_pro_lut_s0_4ch.fp16.onnx",
        "colornet_pro_lut_3ch.fp16.onnx",
        "colornet_pro_lut_s0_3ch.fp16.onnx",
    ),
    1: (
        _COLORNET_V5_FILENAME,
        _COLORNET_V5_TEACHER_FILENAME,
        _COLORNET_V4_FILENAME,
        "colornet_pro_lut_s1_4ch.fp16.onnx",
        "colornet_pro_lut_s1_3ch.fp16.onnx",
    ),
    2: (
        _COLORNET_V5_FILENAME,
        _COLORNET_V5_TEACHER_FILENAME,
        _COLORNET_V4_FILENAME,
        "colornet_pro_lut_s2_4ch.fp16.onnx",
        "colornet_pro_lut_s2_3ch.fp16.onnx",
    ),
    3: (
        _COLORNET_V5_FILENAME,
        _COLORNET_V5_TEACHER_FILENAME,
        _COLORNET_V4_FILENAME,
        _COLORNET_V2_MULTISTYLE_FILENAME,
    ),
    4: (
        _COLORNET_V5_FILENAME,
        _COLORNET_V5_TEACHER_FILENAME,
        _COLORNET_V4_FILENAME,
        _COLORNET_V2_MULTISTYLE_FILENAME,
    ),
}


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
    if "pro_model_manager" in globals() and pro_model_manager.is_colornet_multistyle_active():
        order = pro_model_manager.colornet_multistyle_order()
        return int(order[0]) if order else 0
    return 0


class ProModelManager:
    """Thread-safe lifecycle & integrity manager for optional self-trained Pro FP16 ONNX models."""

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

    def _flag_mode(self, name: str) -> str:
        """Return 'on' (forced), 'off' (disabled), or 'auto' (enable when verified weight exists)."""
        spec = PRO_MODEL_SPECS[name]
        per_model = ceivi_env_str(spec["env_flag"], "").strip().lower()
        if per_model in _FALSY:
            return "off"
        if per_model in _TRUTHY:
            return "on"
        if per_model == "auto":
            return "auto"

        global_flag = ceivi_env_str("USE_PRO_MODELS", "auto").strip().lower()
        if global_flag in _FALSY:
            return "off"
        if global_flag in _TRUTHY:
            return "on"
        return "auto"

    def variant_meta(self, name: str, path: Optional[Path]) -> Dict[str, Any]:
        spec = PRO_MODEL_SPECS.get(name)
        if not spec or path is None:
            return {}
        meta = spec["variants"].get(path.name)
        return dict(meta) if isinstance(meta, dict) else {}

    def active_colornet_multistyle_path(self) -> Optional[Path]:
        """Return the highest-priority verified unified multi-style ColorNet weight path, if any."""
        mode = self._flag_mode("colornet_pro")
        if mode == "off":
            return None
        for fname in _COLORNET_MULTISTYLE_FILENAMES:
            for wdir in pro_weights_search_dirs():
                cand = wdir / fname
                if cand.exists() and cand.stat().st_size > 10_000:
                    if self.verify_weight("colornet_pro", cand):
                        return cand
        return None

    def is_colornet_multistyle_active(self) -> bool:
        """Return True if a unified single-backbone multi-style ColorNet-Pro-Max weight is active."""
        return self.active_colornet_multistyle_path() is not None

    def colornet_multistyle_order(self) -> Tuple[int, ...]:
        path = self.active_colornet_multistyle_path()
        if path is not None:
            meta = self.variant_meta("colornet_pro", path)
            styles = meta.get("styles")
            if styles:
                return tuple(int(s) for s in styles)
        meta = PRO_MODEL_SPECS["colornet_pro"]["variants"].get(_COLORNET_V4_FILENAME, {})
        styles = meta.get("styles", (0, 1, 2, 3, 4))
        return tuple(int(s) for s in styles)

    def colornet_lut_zones(self, style: Optional[int] = None) -> int:
        """Return 3 (v4 skin/cloth/bg), 2 (v2 FG/BG), or 1 (Stage 1b global) for the active ColorNet weight."""
        path = self.resolve_weight_path("colornet_pro", style=style)
        if path is None:
            return 1
        meta = self.variant_meta("colornet_pro", path)
        if "lut_zones" in meta:
            return int(meta["lut_zones"])
        return 2 if meta.get("dual_lut") else 1

    def _session_key(self, name: str, style: Optional[int] = None) -> str:
        if name == "colornet_pro":
            s = default_color_style() if style is None else int(style)
            path = self.resolve_weight_path(name, style=s)
            if path is not None and self.variant_meta(name, path).get("multistyle"):
                return "colornet_pro:multistyle"
            return f"colornet_pro:s{s}"
        return name

    def candidate_paths(self, name: str, style: Optional[int] = None) -> List[Path]:
        if name == "colornet_pro":
            s = default_color_style() if style is None else int(style)
            fnames = list(_COLORNET_STYLE_CANDIDATES.get(s, _COLORNET_STYLE_CANDIDATES[0]))
        else:
            fnames = list(PRO_MODEL_SPECS[name]["variants"].keys())
        out: List[Path] = []
        for wdir in pro_weights_search_dirs():
            for fname in fnames:
                out.append(wdir / fname)
        return out

    def resolve_weight_path(self, name: str, style: Optional[int] = None) -> Optional[Path]:
        for cand in self.candidate_paths(name, style=style):
            if cand.exists() and cand.stat().st_size > 10_000:
                return cand
        return None

    def expected_sha256(self, name: str, path: Path) -> Optional[str]:
        spec = PRO_MODEL_SPECS.get(name)
        if not spec:
            return None
        meta = spec["variants"].get(path.name)
        if isinstance(meta, dict) and meta.get("sha256"):
            return str(meta["sha256"]).strip().lower()
        return None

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

    def is_forced(self, name: str) -> bool:
        return self._flag_mode(name) == "on"

    def is_disabled(self, name: str) -> bool:
        return self._flag_mode(name) == "off"

    def is_active(self, name: str, style: Optional[int] = None) -> bool:
        """Return True if this Pro model should be used for inference right now."""
        mode = self._flag_mode(name)
        if mode == "off":
            return False
        if mode == "on":
            return True
        # mode == "auto": active iff a valid, SHA-256 verified weight file exists
        path = self.resolve_weight_path(name, style=style)
        if path is None:
            return False
        if not self.verify_weight(name, path):
            return False
        return self._errors.get(name) is None

    def is_matting_active(self) -> bool:
        """Use ParseMatte-Pro for /api/matting only when the active variant includes an alpha head."""
        if not self.is_active("parsematte_pro"):
            return False
        path = self.resolve_weight_path("parsematte_pro")
        if path is not None and self.variant_meta("parsematte_pro", path).get("has_alpha") is False:
            # Parse-Pro-Max intentionally removes the alpha head; delegate /api/matting to 1024px BiRefNet/BEN2.
            return False
        mat_flag = ceivi_env_str("PRO_PARSEMATTE_MATTING", "auto").strip().lower()
        if mat_flag in _FALSY:
            return False
        if mat_flag in _TRUTHY:
            return True
        req_matting = ceivi_env_str("MATTING_ENGINE", "auto").strip().lower()
        # Yield only if user explicitly pinned a high-res 1024px matting engine
        if req_matting in ("ben2", "birefnet", "birefnet_matting", "birefnet_lite"):
            return False
        return True

    def available_color_styles(self) -> List[int]:
        if self.is_disabled("colornet_pro"):
            return []
        if self.is_colornet_multistyle_active():
            return list(self.colornet_multistyle_order())
        out: List[int] = []
        for s in (0, 1, 2):
            if self.is_active("colornet_pro", style=s):
                out.append(s)
        return out

    def active_variant_engine_name(self, name: str, style: Optional[int] = None) -> Optional[str]:
        if not self.is_active(name, style=style):
            return None
        path = self.resolve_weight_path(name, style=style)
        meta = self.variant_meta(name, path)
        return str(meta.get("engine_name") or name)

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

        spec = PRO_MODEL_SPECS[name]
        meta = self.variant_meta(name, path)
        est_vram = int(meta.get("estimated_vram_mb", spec.get("estimated_vram_mb", 512)))
        cpu_threads = ceivi_env_int("ORT_THREADS", min(4, os.cpu_count() or 2))
        use_cuda = self._use_cuda_for(name)
        sess_opts = create_ort_session_options(
            intra_threads=max(1, cpu_threads),
            inter_threads=1,
            is_cuda=use_cuda,
        )
        if use_cuda:
            providers = get_ort_providers_and_options(
                self.device_info,
                model_vram_limit_mb=est_vram + 512,
                fixed_shape=bool(spec.get("fixed_shape", True)),
            )
        else:
            providers = ["CPUExecutionProvider"]

        sess = ort.InferenceSession(str(path), sess_options=sess_opts, providers=providers)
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

    def _warmup_session(self, name: str, key: str, sess: Any) -> None:
        try:
            import numpy as np

            feeds: Dict[str, Any] = {}
            for inp in sess.get_inputs():
                shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
                feeds[inp.name] = np.zeros(tuple(shape), dtype=np.float32)
            with self._lock_for_key(key):
                sess.run(None, feeds)
            logger.info("Warmed up Pro ONNX session %s (%s)", key, self._providers.get(key, "unknown"))
        except Exception as exc:
            logger.debug("Pro ONNX warmup skipped for %s: %s", key, exc)

    def warmup_active_models(self) -> List[str]:
        """Preload & warm up all active Pro models (default style for ColorNet-Pro) at startup."""
        warmed: List[str] = []
        for name in PRO_MODEL_SPECS:
            if not self.is_active(name):
                continue
            style = default_color_style() if name == "colornet_pro" else None
            path = self.resolve_weight_path(name, style=style)
            if path is None:
                continue
            sess = self.get_session(name, style=style)
            if sess is not None:
                key = self._session_key(name, style=style)
                if self._providers.get(key) == "CUDAExecutionProvider":
                    self._warmup_session(name, key, sess)
                warmed.append(key)
        return warmed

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
                path = self._loaded_paths.get(key)
                meta = self.variant_meta(base, path)
                spec_vram = int(PRO_MODEL_SPECS.get(base, {}).get("estimated_vram_mb", 0))
                total += int(meta.get("estimated_vram_mb", spec_vram))
        return total

    def active_engines_report(self) -> Dict[str, str]:
        color_eng = self.active_variant_engine_name("colornet_pro") or "rule"
        parse_eng = self.active_variant_engine_name("parsematte_pro") or self.device_info.face_parsing_engine
        retouch_eng = self.active_variant_engine_name("retouchnet_pro") or "abpn"
        return {
            "color": color_eng,
            "parsing": parse_eng,
            "matting": "parsematte_pro" if self.is_matting_active() else self.device_info.matting_engine,
            "retouch": retouch_eng,
        }

    def status_report(self) -> Dict[str, Dict[str, Any]]:
        report: Dict[str, Dict[str, Any]] = {}
        for name, spec in PRO_MODEL_SPECS.items():
            style = default_color_style() if name == "colornet_pro" else None
            key = self._session_key(name, style=style)
            path = self.resolve_weight_path(name, style=style)
            meta = self.variant_meta(name, path)
            present = path is not None
            pinned = bool(path is not None and self.expected_sha256(name, path) is not None)
            active = self.is_active(name, style=style) and (present or not self.is_forced(name))
            entry: Dict[str, Any] = {
                "active": bool(active and present),
                "mode": self._flag_mode(name),
                "weightPresent": present,
                "weightFile": path.name if path is not None else spec["default_filename"],
                "weightSizeMb": round(path.stat().st_size / (1024 * 1024), 2) if path is not None else 0.0,
                "sha256Pinned": pinned,
                "loaded": key in self._sessions,
                "provider": self._providers.get(key, "unloaded"),
                "estimatedVramMb": int(meta.get("estimated_vram_mb", spec["estimated_vram_mb"])),
                "license": spec["license"],
                "description": spec["description"],
                "error": self._errors.get(name),
            }
            if name == "colornet_pro":
                entry["defaultStyle"] = default_color_style()
                entry["availableStyles"] = self.available_color_styles()
                entry["multistyle"] = bool(meta.get("multistyle", False))
                entry["dualLut"] = bool(meta.get("dual_lut", False))
                entry["lutZones"] = int(meta.get("lut_zones", 2 if meta.get("dual_lut") else 1))
            elif name == "parsematte_pro":
                entry["mattingActive"] = self.is_matting_active()
                entry["hasAlpha"] = bool(meta.get("has_alpha", True)) if present else False
                entry["nativeGlasses2ch"] = bool(meta.get("native_glasses_2ch", False))
            elif name == "retouchnet_pro":
                entry["inputSize"] = int(meta.get("input_size", 512))
                entry["outputMode"] = str(meta.get("output_mode", "4head"))
            report[name] = entry
        return report

    def shutdown(self) -> None:
        for key in list(self._sessions.keys()):
            self.unload_session(key)


pro_model_manager = ProModelManager()
