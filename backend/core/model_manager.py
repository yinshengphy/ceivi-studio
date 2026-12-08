"""VRAM-safe open-source ModelManager for MediaPipe Tasks + ONNX Runtime models.

Design principles (RTX 2060 6GB VRAM & 2-core 7.8GB RAM CPU VM):
- Resident lightweight models (< 1.5GB total VRAM / < 600MB RAM):
  * MediaPipe FaceLandmarker (478 landmarks, multi-face)
  * MediaPipe PoseLandmarker Lite (33 skeleton points)
  * MediaPipe SelfieMulticlassSegmenter (6 classes)
  * MODNet Portrait Matting ONNX (25MB, CUDA/CPU hair alpha matting)
- On-demand heavy models (e.g. LaMa ONNX ~1.85GB VRAM):
  * Loaded only when needed & weight file present (or PIXCAKE_ENABLE_LAMA=1)
  * Automatically evicted when total active VRAM exceeds PIXCAKE_VRAM_LIMIT_MB
    or after idle timeout so 6GB RTX 2060 never hits CUDA OOM.
- Every model fails over gracefully to pure OpenCV/SciPy CV algorithms if weights
  cannot be downloaded or loaded.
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
from typing import Any, Dict, List, Optional

from app.config import BACKEND_DIR, MODEL_SPECS, WEIGHTS_DIR
from core.device import (
    DEVICE_INFO,
    DeviceInfo,
    create_ort_session_options,
    get_ort_providers_and_options,
)

logger = logging.getLogger("pixcake.models")
WEIGHTS_MANIFEST_PATH = BACKEND_DIR / "weights_manifest.json"


class StrictModelUnavailableError(RuntimeError):
    """Raised when a required hardware-best model cannot be verified, loaded, or executed.

    Under v2.9.0 strict no-fallback mode, callers MUST NOT silently degrade to weaker models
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
        self._idle_unload_sec = float(os.environ.get("PIXCAKE_HEAVY_IDLE_SEC", "120"))

    def verify_sha256_enabled(self) -> bool:
        return os.environ.get("PIXCAKE_VERIFY_WEIGHT_SHA256", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def expected_sha256(self, name: str) -> Optional[str]:
        entry = self._manifest.get(name)
        if entry and entry.get("sha256"):
            return str(entry["sha256"]).strip().lower()
        return None

    def verify_weight_integrity(self, name: str, path: Path) -> bool:
        """Verify file SHA-256 against pinned weights_manifest.json (fail-closed if mismatched or unpinned)."""
        if not self.verify_sha256_enabled():
            return True
        expected = self.expected_sha256(name)
        if not expected:
            msg = f"Weight {name} missing from pinned weights_manifest.json (fail-closed)"
            self._load_errors[name] = msg
            logger.error(msg)
            return False
        if not path.exists():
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
        spec = MODEL_SPECS[name]
        return WEIGHTS_DIR / spec["filename"]

    def ensure_weight(self, name: str, allow_download: bool = True) -> Optional[Path]:
        """Ensure weight file exists locally and matches pinned SHA-256; download if permitted."""
        spec = MODEL_SPECS[name]
        path = self.weight_path(name)
        if path.exists() and path.stat().st_size > 10_000:
            if self.verify_weight_integrity(name, path):
                return path
            logger.error("Refusing to use corrupted/unverified weight %s", path)
            return None
        if not allow_download or not spec.get("auto_download", False):
            return None

        tmp_path = path.with_suffix(path.suffix + ".part")
        url = spec["url"]
        logger.info("Downloading open-source weight %s from %s ...", name, url)
        try:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "PixCakeWebStudio/2.8.0"})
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

    def is_resident(self, name: str) -> bool:
        spec = MODEL_SPECS[name]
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
        total = 0
        for name in self._instances:
            total += int(MODEL_SPECS[name].get("estimated_vram_mb", 0))
        return total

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
        """Evict non-resident heavy models idle longer than PIXCAKE_HEAVY_IDLE_SEC (non-blocking)."""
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
        """Release heavy non-resident model right after inference when running on CPU-first pods."""
        if not self.device_info.unload_heavy_after_use:
            return
        if name not in MODEL_SPECS or self.is_resident(name):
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

    def warmup_resident_models(self) -> None:
        """Preload resident lightweight models & run tiny JIT warmup so first user call is fast."""
        for name in MODEL_SPECS:
            if self.is_resident(name):
                self.get_model(name)

        # Tiny 128x128 dummy pass warms XNNPACK/TFLite kernels once at startup
        try:
            import mediapipe as mp
            import numpy as np

            dummy = np.full((128, 128, 3), 128, dtype=np.uint8)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
            if "mediapipe_face_landmarker" in self._instances:
                with self.lock_for("mediapipe_face_landmarker"):
                    self._instances["mediapipe_face_landmarker"].detect(mp_img)
            if "mediapipe_pose_landmarker" in self._instances:
                with self.lock_for("mediapipe_pose_landmarker"):
                    self._instances["mediapipe_pose_landmarker"].detect(mp_img)
            if "mediapipe_selfie_multiclass" in self._instances:
                with self.lock_for("mediapipe_selfie_multiclass"):
                    self._instances["mediapipe_selfie_multiclass"].segment(mp_img)
        except Exception as exc:
            logger.debug("Warmup inference skipped: %s", exc)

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
                logger.info("Loaded model %s via %s (RSS=%.1f MB)", name, provider, self.current_rss_mb())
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

            if name == "mediapipe_pose_landmarker":
                opts = vision.PoseLandmarkerOptions(
                    base_options=base_opts,
                    num_poses=2,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                )
                return vision.PoseLandmarker.create_from_options(opts), "MediaPipe-XNNPACK-CPU"

            if name == "mediapipe_selfie_multiclass":
                opts = vision.ImageSegmenterOptions(
                    base_options=base_opts,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                return vision.ImageSegmenter.create_from_options(opts), "MediaPipe-XNNPACK-CPU"

        if engine == "onnxruntime":
            import onnxruntime as ort

            cpu_threads = int(os.environ.get("PIXCAKE_ORT_THREADS", str(min(4, os.cpu_count() or 2))))
            is_cuda = self.device_info.device == "cuda"
            sess_opts = create_ort_session_options(
                intra_threads=max(1, cpu_threads),
                inter_threads=1,
                is_cuda=is_cuda,
            )
            providers = get_ort_providers_and_options(
                self.device_info,
                model_vram_limit_mb=int(spec.get("estimated_vram_mb", 1024)) + 512,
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


model_manager = ModelManager()
