"""VRAM-safe strict zero-fallback ModelManager for Ceivi Studio (曦微影像).

Manages the 4 required single-responsibility open-source models:
  - `mediapipe_face_landmarker` (478 3D face landmarks)
  - `modnet_portrait_matting`   (portrait background alpha matting)
  - `migan_inpaint`             (local brush eraser <= 420px)
  - `lama_inpaint`              (wide-area eraser > 420px)

All legacy/fallback open-source models (MediaPipe Selfie, EasyPortrait, ABPN, BiRefNet, BEN2,
RetouchFormer) have been removed. Missing, corrupt, or unloadable models raise
`StrictModelUnavailableError` (HTTP 503 `model_unavailable`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.config import BACKEND_DIR, MODEL_SPECS, WEIGHTS_DIR
from core.device import (
    DEVICE_INFO,
    DeviceInfo,
    create_ort_session_options,
    get_ort_providers_and_options,
    required_model_names_for_device,
)
from core.env import ceivi_env_float, ceivi_env_int, ceivi_env_str

logger = logging.getLogger("ceivi.models")
WEIGHTS_MANIFEST_PATH = BACKEND_DIR / "weights_manifest.json"


class StrictModelUnavailableError(RuntimeError):
    """Raised when a required model cannot be verified, loaded, or executed.

    Under strict no-fallback mode, callers MUST NOT silently degrade to weaker models
    or classical CV approximations.
    """

    def __init__(self, model_name: str, reason: str, status_code: int = 503) -> None:
        self.model_name = model_name
        self.reason = reason
        self.status_code = status_code
        super().__init__(f"Required model '{model_name}' unavailable (strict no-fallback): {reason}")


def _load_weights_manifest() -> Dict[str, Dict[str, Any]]:
    try:
        if WEIGHTS_MANIFEST_PATH.exists():
            data = json.loads(WEIGHTS_MANIFEST_PATH.read_text(encoding="utf-8"))
            models = data.get("models", {})
            if isinstance(models, dict):
                return models
    except Exception as exc:
        logger.warning("Could not parse %s: %s", WEIGHTS_MANIFEST_PATH, exc)
    return {}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ModelManager:
    def __init__(self, device_info: DeviceInfo = DEVICE_INFO) -> None:
        self.device_info = device_info
        self._global_lock = threading.Lock()
        self._model_locks: Dict[str, threading.Lock] = {
            name: threading.Lock() for name in MODEL_SPECS
        }
        self._instances: Dict[str, Any] = {}
        self._providers_used: Dict[str, str] = {}
        self._last_used: Dict[str, float] = {}
        self._load_errors: Dict[str, str] = {}
        self._verified_sha256: Dict[str, str] = {}
        self._manifest: Dict[str, Dict[str, Any]] = _load_weights_manifest()
        self._idle_unload_sec = ceivi_env_float("HEAVY_IDLE_SEC", 0.0)

    def verify_sha256_enabled(self) -> bool:
        return ceivi_env_str("VERIFY_WEIGHT_SHA256", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def reload_manifest(self) -> None:
        self._manifest = _load_weights_manifest()
        self._verified_sha256.clear()

    def expected_sha256(self, name: str, path: Optional[Path] = None) -> Optional[str]:
        entry = self._manifest.get(name)
        if not entry or not entry.get("sha256"):
            return None
        fname = Path(path).name.removesuffix(".part") if path is not None else None
        if fname is not None and entry.get("filename") and fname != entry.get("filename"):
            return None
        return str(entry["sha256"]).strip().lower()

    def verify_weight_integrity(self, name: str, path: Path) -> bool:
        """Verify file SHA-256 strictly against pinned weights_manifest.json (fail-closed)."""
        if not self.verify_sha256_enabled():
            return True
        if not path.exists():
            return False
        expected = self.expected_sha256(name, path)
        if not expected:
            msg = f"Weight {name} ({Path(path).name}) missing from pinned weights_manifest.json (fail-closed)"
            self._load_errors[name] = msg
            logger.error(msg)
            return False
        st = path.stat()
        cache_sig = f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{expected}"
        if self._verified_sha256.get(name) == cache_sig:
            return True
        actual = compute_file_sha256(path)
        if actual != expected:
            msg = f"SHA-256 mismatch for {name} ({path.name}): expected {expected[:16]}..., got {actual[:16]}..."
            self._load_errors[name] = msg
            logger.error(msg)
            return False
        self._verified_sha256[name] = cache_sig
        return True

    def weight_path(self, name: str) -> Path:
        return WEIGHTS_DIR / MODEL_SPECS[name]["filename"]

    def ensure_weight(self, name: str, allow_download: bool = True) -> Optional[Path]:
        """Ensure weight file exists locally and matches pinned SHA-256; download if permitted."""
        spec = MODEL_SPECS[name]
        path = self.weight_path(name)
        if path.exists() and path.stat().st_size > 10_000:
            if self.verify_weight_integrity(name, path):
                return path
            logger.error("Refusing to use corrupted/unverified weight %s", path)
            return None
        downloads_enabled = ceivi_env_str("ALLOW_WEIGHT_DOWNLOADS", "1").strip() == "1"
        if not downloads_enabled or not allow_download or not spec.get("auto_download", False) or not spec.get("url"):
            return None

        tmp_path = path.with_suffix(path.suffix + ".part")
        url = spec["url"]
        logger.info("Downloading open-source weight %s from %s ...", name, url)
        try:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "CeiviStudio/3.0.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp_path.stat().st_size < 10_000:
                tmp_path.unlink(missing_ok=True)
                raise ValueError(f"Downloaded weight {name} unexpectedly small")
            if not self.verify_weight_integrity(name, tmp_path):
                tmp_path.unlink(missing_ok=True)
                raise ValueError(f"Downloaded weight {name} failed SHA-256 verification")
            tmp_path.replace(path)
            logger.info(
                "Cached & SHA-256 verified weight %s (%0.1f MB)",
                name,
                path.stat().st_size / (1024 * 1024),
            )
            return path
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            self._load_errors[name] = f"download_failed: {exc}"
            logger.warning(
                "Failed to download/verify %s (%s); strict no-fallback mode will raise HTTP 503 if required.",
                name,
                exc,
            )
            return None

    def resident_all_enabled(self) -> bool:
        raw = ceivi_env_str("RESIDENT_ALL", "auto").strip().lower()
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        # Default ON for CUDA GPUs (>= 5.5 GB VRAM, e.g. RTX 2060 6GB all-models-resident mode)
        return self.device_info.device == "cuda" and (
            self.device_info.vram_total_mb == 0 or self.device_info.vram_total_mb >= 5500
        )

    def is_loaded(self, name: str) -> bool:
        return name in self._instances

    def is_resident(self, name: str) -> bool:
        spec = MODEL_SPECS[name]
        if self.device_info.device == "cuda" and self.resident_all_enabled():
            return True
        if self.device_info.device == "cuda" and "resident_on_cuda" in spec:
            return bool(spec["resident_on_cuda"])
        return bool(spec.get("resident", False))

    def current_rss_mb(self) -> float:
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return round(int(line.split()[1]) / 1024.0, 1)
        except Exception:
            pass
        return 0.0

    def current_estimated_vram_mb(self) -> int:
        from core.pro_models import pro_model_manager

        total = 0
        for name in self._instances:
            total += int(MODEL_SPECS[name].get("estimated_vram_mb", 0))
        return total + pro_model_manager.current_estimated_vram_mb()

    def _evict_non_resident_if_needed(self, incoming_vram_mb: int) -> None:
        """Keep active memory/VRAM strictly below GPU VRAM or CPU RAM budget."""
        budget = (
            self.device_info.vram_limit_mb
            if self.device_info.device == "cuda"
            else self.device_info.cpu_ram_limit_mb
        )
        if self.current_estimated_vram_mb() + incoming_vram_mb <= budget:
            return
        candidates = [
            (self._last_used.get(n, 0.0), n)
            for n in list(self._instances.keys())
            if not self.is_resident(n)
        ]
        candidates.sort()
        for _, victim in candidates:
            self.unload_model(victim)
            if self.current_estimated_vram_mb() + incoming_vram_mb <= budget:
                break

    def unload_idle_heavy_models(self) -> List[str]:
        """Evict non-resident heavy models idle longer than CEIVI_HEAVY_IDLE_SEC (0 disables idle eviction)."""
        if self._idle_unload_sec <= 0:
            return []
        now = time.time()
        evicted: List[str] = []
        for name in list(self._instances.keys()):
            if self.is_resident(name):
                continue
            if now - self._last_used.get(name, 0.0) > self._idle_unload_sec:
                if self.unload_model(name, non_blocking=True):
                    evicted.append(name)
        return evicted

    def maybe_release_heavy(self, name: str) -> None:
        """Release heavy non-resident model after inference when configured to do so."""
        if name not in MODEL_SPECS or self.is_resident(name):
            return
        keep_heavy = self.resident_all_enabled() or ceivi_env_str(
            "KEEP_HEAVY_LOADED", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        if keep_heavy or not self.device_info.unload_heavy_after_use:
            return
        self.unload_model(name)

    def unload_model(self, name: str, *, non_blocking: bool = False) -> bool:
        lock = self._model_locks.get(name)
        if lock is None:
            return False
        acquired = lock.acquire(blocking=not non_blocking)
        if not acquired:
            return False
        try:
            inst = self._instances.pop(name, None)
            self._providers_used.pop(name, None)
            if inst is not None:
                try:
                    if hasattr(inst, "close"):
                        inst.close()
                except Exception:
                    pass
                del inst
                gc.collect()
                logger.info("Unloaded model %s to free memory/VRAM (RSS=%.1f MB)", name, self.current_rss_mb())
                return True
            return False
        finally:
            lock.release()

    def _warmup_onnx_session(self, name: str, sess: Any) -> None:
        """Run a single lightweight dummy forward pass to prime cuDNN/ORT kernels at startup."""
        try:
            import numpy as np

            dtype_map = {
                "tensor(float)": np.float32,
                "tensor(float16)": np.float16,
                "tensor(uint8)": np.uint8,
                "tensor(int64)": np.int64,
                "tensor(int32)": np.int32,
            }
            feeds: Dict[str, Any] = {}
            for inp in sess.get_inputs():
                dt = dtype_map.get(getattr(inp, "type", ""), np.float32)
                shape = []
                for idx, dim in enumerate(inp.shape):
                    if isinstance(dim, int) and dim > 0:
                        shape.append(dim)
                    elif idx == 0:
                        shape.append(1)
                    else:
                        shape.append(512 if name == "modnet_portrait_matting" else 256)
                arr = np.zeros(tuple(shape), dtype=dt)
                if dt == np.uint8 and "mask" in inp.name.lower():
                    arr.fill(255)
                feeds[inp.name] = arr
            with self.lock_for(name):
                sess.run(None, feeds)
            logger.info("Warmed up ONNX session %s (%s)", name, self._providers_used.get(name, "unknown"))
        except Exception as exc:
            logger.debug("ONNX dummy warmup skipped for %s: %s", name, exc)

    def warmup_resident_models(self) -> None:
        """Preload resident models & run tiny JIT/cuDNN warmup so first user call has 0 cold-start."""
        active_required = set(required_model_names_for_device(self.device_info))
        warm_names: List[str] = []
        for name in MODEL_SPECS:
            if not self.is_resident(name) or name not in active_required:
                continue
            if self.get_model(name) is not None:
                warm_names.append(name)

        # Warm MediaPipe Face Landmarker once at startup
        try:
            import mediapipe as mp
            import numpy as np

            if "mediapipe_face_landmarker" in self._instances:
                dummy = np.full((128, 128, 3), 128, dtype=np.uint8)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
                with self.lock_for("mediapipe_face_landmarker"):
                    self._instances["mediapipe_face_landmarker"].detect(mp_img)
        except Exception as exc:
            logger.debug("MediaPipe warmup inference skipped: %s", exc)

        # Warm ONNX CUDA sessions once at startup
        if self.device_info.device == "cuda":
            for name in warm_names:
                if MODEL_SPECS[name]["engine"] == "onnxruntime" and name in self._instances:
                    self._warmup_onnx_session(name, self._instances[name])

        # Warm the 3 required self-trained Pro-Max models
        from core.pro_models import pro_model_manager

        pro_model_manager.warmup_active_models()

    def get_model(self, name: str) -> Optional[Any]:
        """Return loaded model instance or None if unavailable."""
        if name in self._instances:
            self._last_used[name] = time.time()
            return self._instances[name]

        spec = MODEL_SPECS.get(name)
        if spec is None:
            return None

        with self._global_lock:
            if name in self._instances:
                self._last_used[name] = time.time()
                return self._instances[name]

            path = self.ensure_weight(name, allow_download=spec.get("auto_download", False))
            if path is None:
                return None

            incoming_mb = int(spec.get("estimated_vram_mb", 0))
            self._evict_non_resident_if_needed(incoming_mb)

            try:
                instance, provider = self._load_instance(name, path)
                self._instances[name] = instance
                self._providers_used[name] = provider
                self._last_used[name] = time.time()
                self._load_errors.pop(name, None)
                logger.info(
                    "Loaded model %s (%s) via %s (RSS=%.1f MB)",
                    name,
                    path.name,
                    provider,
                    self.current_rss_mb(),
                )
                return instance
            except Exception as exc:
                self._load_errors[name] = str(exc)
                logger.warning("Failed to load model %s: %s", name, exc)
                return None

    def require_model(self, name: str) -> Any:
        """Strictly return loaded model instance or raise StrictModelUnavailableError (no fallback)."""
        inst = self.get_model(name)
        if inst is not None:
            return inst
        wpath = self.weight_path(name) if name in MODEL_SPECS else None
        err = self._load_errors.get(name)
        if not err:
            if wpath is not None and not wpath.exists():
                err = f"weight file missing at {wpath}"
            else:
                err = "model unavailable or failed integrity verification"
        raise StrictModelUnavailableError(name, err)

    def _load_instance(self, name: str, path: Path):
        spec = MODEL_SPECS[name]
        engine = spec["engine"]

        if engine == "mediapipe":
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_opts = mp_python.BaseOptions(model_asset_path=str(path))
            if name == "mediapipe_face_landmarker":
                opts = vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                    num_faces=8,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                )
                return vision.FaceLandmarker.create_from_options(opts), "MediaPipe-XNNPACK-CPU"

        if engine == "onnxruntime":
            import onnxruntime as ort

            cpu_threads = ceivi_env_int("ORT_THREADS", min(4, os.cpu_count() or 2))
            is_cuda = self.device_info.device == "cuda"
            sess_opts = create_ort_session_options(
                intra_threads=max(1, cpu_threads),
                inter_threads=1,
                is_cuda=is_cuda,
            )
            providers = get_ort_providers_and_options(
                self.device_info,
                model_vram_limit_mb=int(spec.get("estimated_vram_mb", 1024)) + 512,
                fixed_shape=bool(spec.get("fixed_shape", True)),
            )
            sess = ort.InferenceSession(str(path), sess_options=sess_opts, providers=providers)
            active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
            if is_cuda and active != "CUDAExecutionProvider":
                raise RuntimeError(
                    f"Strict CUDA mode: model '{name}' initialized with {active} instead of CUDAExecutionProvider."
                )
            return sess, active

        raise ValueError(f"Unsupported model engine: {engine}")

    def lock_for(self, name: str) -> threading.Lock:
        return self._model_locks[name]

    def loaded_model_names(self) -> List[str]:
        return sorted(self._instances.keys())

    def open_source_models_report(self) -> List[Dict[str, Any]]:
        report = []
        for name, spec in MODEL_SPECS.items():
            wpath = self.weight_path(name)
            exists = wpath.exists() and wpath.stat().st_size > 10_000
            report.append(
                {
                    "name": name,
                    "license": spec["license"],
                    "engine": spec["engine"],
                    "resident": self.is_resident(name),
                    "loaded": name in self._instances,
                    "weightPresent": exists,
                    "weightFile": wpath.name,
                    "weightSizeMb": round(wpath.stat().st_size / (1024 * 1024), 2) if exists else 0.0,
                    "provider": self._providers_used.get(name, "unloaded"),
                    "estimatedVramMb": spec["estimated_vram_mb"],
                    "description": spec["description"],
                }
            )
        return report

    def shutdown(self) -> None:
        """Explicitly close MediaPipe & ONNX sessions to avoid shutdown warnings."""
        for name in list(self._instances.keys()):
            self.unload_model(name)
        from core.pro_models import pro_model_manager

        pro_model_manager.shutdown()


model_manager = ModelManager()
