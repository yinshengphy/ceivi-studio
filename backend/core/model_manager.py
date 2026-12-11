"""VRAM-safe strict-mode ModelManager for Ceivi Studio (曦微影像).

Design principles (CUDA GPUs & CPU VMs):
- Strictly loads and executes the hardware-best open-source models selected by `core.device`.
- Automatically evicts heavy on-demand models when total active VRAM exceeds `CEIVI_VRAM_LIMIT_MB`
  or after `CEIVI_HEAVY_IDLE_SEC` so 6GB GPUs never hit CUDA OOM.
- Zero silent fallback: missing, corrupt, or unloadable models raise `StrictModelUnavailableError`
  (mapped to HTTP 503 `model_unavailable`).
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
    cuda_free_memory_mib,
    get_ort_providers_and_options,
    required_model_names_for_device,
    retouchformer_cuda_limit_mib,
)
from core.env import ceivi_env_float, ceivi_env_int, ceivi_env_str

logger = logging.getLogger("ceivi.models")
WEIGHTS_MANIFEST_PATH = BACKEND_DIR / "weights_manifest.json"


class StrictModelUnavailableError(RuntimeError):
    """Raised when a required hardware-best model cannot be verified, loaded, or executed.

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
        self._rewarm_lock = threading.Lock()
        self._rewarm_active = False

    def verify_sha256_enabled(self) -> bool:
        return ceivi_env_str("VERIFY_WEIGHT_SHA256", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def reload_manifest(self) -> None:
        """Re-read weights_manifest.json (e.g. after the RetouchFormer export tool re-pinned it)."""
        self._manifest = _load_weights_manifest()
        self._verified_sha256.clear()

    def prefer_fp16_on_cuda(self) -> bool:
        return ceivi_env_str("PREFER_FP16", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def fp16_filename_for(self, name: str) -> Optional[str]:
        spec = MODEL_SPECS.get(name)
        if not spec:
            return None
        cuda_name = spec.get("filename_cuda")
        if cuda_name:
            return str(cuda_name)
        if spec.get("engine") == "onnxruntime" and spec.get("fp16_safe", False):
            p = Path(spec["filename"])
            return f"{p.stem}_fp16{p.suffix}"
        return None

    def expected_sha256(self, name: str, path: Optional[Path] = None) -> Optional[str]:
        entry = self._manifest.get(name)
        if not entry:
            return None
        # Multi-precision models (e.g. RetouchFormer or FP16-converted CUDA models) pin each file under `variants`.
        variants = entry.get("variants")
        fname = Path(path).name.removesuffix(".part") if path is not None else None
        if fname is not None and isinstance(variants, dict):
            for variant in variants.values():
                if isinstance(variant, dict) and variant.get("filename") == fname and variant.get("sha256"):
                    return str(variant["sha256"]).strip().lower()
        # Never mistake an FP16 sibling filename for the primary FP32 entry hash.
        fp16_name = self.fp16_filename_for(name)
        if fname is not None and fp16_name and fname == fp16_name and fname != entry.get("filename"):
            return None
        if entry.get("sha256"):
            if fname is not None and entry.get("filename") and isinstance(variants, dict):
                if fname != entry.get("filename"):
                    return None
            return str(entry["sha256"]).strip().lower()
        return None

    def _is_unpinned_cuda_fp16_sibling(self, name: str, path: Path) -> bool:
        spec = MODEL_SPECS.get(name)
        if not spec or spec.get("optional", False) or not spec.get("fp16_safe", False):
            return False
        fp16_name = self.fp16_filename_for(name)
        if not fp16_name or Path(path).name != fp16_name or fp16_name == spec["filename"]:
            return False
        primary_path = Path(path).parent / spec["filename"]
        return primary_path.exists() and primary_path.stat().st_size > 10_000

    def verify_weight_integrity(self, name: str, path: Path) -> bool:
        """Verify file SHA-256 against pinned weights_manifest.json (fail-closed if mismatched or unpinned).

        For safe CUDA models converted offline with `backend/tools/convert_fp16.py`, if `<stem>_fp16.onnx`
        is pinned under `variants.fp16` in `weights_manifest.json`, its SHA-256 is verified strictly; if
        unpinned, it is accepted only when accompanied by a SHA-256-verified FP32 base weight in the same dir.
        """
        if not self.verify_sha256_enabled():
            return True
        if not path.exists():
            return False
        expected = self.expected_sha256(name, path)
        if not expected:
            if self._is_unpinned_cuda_fp16_sibling(name, path):
                primary_path = Path(path).parent / MODEL_SPECS[name]["filename"]
                if self.verify_weight_integrity(name, primary_path):
                    logger.warning(
                        "Using unpinned CUDA FP16 weight %s alongside verified %s; pin its SHA-256 via "
                        "`backend/tools/convert_fp16.py --update-manifest`.",
                        path.name,
                        primary_path.name,
                    )
                    return True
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

    def weight_candidates(self, name: str) -> List[Path]:
        """Ordered candidate weight files for a model (CUDA FP16 variants first-preferred when present)."""
        spec = MODEL_SPECS[name]
        primary = spec["filename"]
        cuda_name = self.fp16_filename_for(name)
        if not cuda_name or cuda_name == primary:
            return [WEIGHTS_DIR / primary]
        env_key = spec.get("precision_env")
        if env_key:
            precision = ceivi_env_str(env_key, "auto").strip().lower()
            if precision == "fp32":
                order = [primary]
            elif precision == "fp16":
                order = [cuda_name]
            elif self.device_info.device == "cuda" and self.prefer_fp16_on_cuda():
                order = [cuda_name, primary]
            else:
                order = [primary]
        elif self.device_info.device == "cuda" and self.prefer_fp16_on_cuda():
            order = [cuda_name, primary]
        else:
            order = [primary]
        return [WEIGHTS_DIR / f for f in order]

    def weight_path(self, name: str) -> Path:
        candidates = self.weight_candidates(name)
        for cand in candidates:
            if cand.exists() and cand.stat().st_size > 10_000:
                return cand
        return candidates[0]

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

        # Upstream URLs always correspond to the primary filename (never derived `_fp16.onnx`).
        download_path = WEIGHTS_DIR / spec["filename"]
        tmp_path = download_path.with_suffix(download_path.suffix + ".part")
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
            tmp_path.replace(download_path)
            logger.info(
                "Cached & SHA-256 verified weight %s (%0.1f MB)",
                name,
                download_path.stat().st_size / (1024 * 1024),
            )
            return download_path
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
        return ceivi_env_str("RESIDENT_ALL", "0").strip().lower() in ("1", "true", "yes", "on")

    def is_loaded(self, name: str) -> bool:
        return name in self._instances

    def is_resident(self, name: str) -> bool:
        spec = MODEL_SPECS[name]
        # Skip residency for legacy models superseded by active self-trained Pro models
        from core.pro_models import pro_model_manager

        if name in ("easyportrait_face_parsing", "mediapipe_selfie_multiclass") and pro_model_manager.is_active(
            "parsematte_pro"
        ):
            return False
        if name in (
            "birefnet_matting",
            "ben2_matting",
            "birefnet_lite_matting",
            "modnet_portrait_matting",
        ) and pro_model_manager.is_matting_active():
            return False
        if name in (
            "abpn_retouch_generator",
            "abpn_local_detection",
            "abpn_local_inpainting",
        ) and pro_model_manager.is_active("retouchnet_pro"):
            return False

        # On 6GB CUDA GPUs running Pro-Max (Parse-Pro-Max has no alpha head, so BiRefNet-Matting serves /api/matting),
        # keep heavy 1.65GB BiRefNet-Matting on-demand rather than resident at startup to preserve >3.3GB VRAM headroom.
        if (
            name == "birefnet_matting"
            and self.device_info.device == "cuda"
            and not self.resident_all_enabled()
            and self.device_info.vram_limit_mb < 6500
            and (
                pro_model_manager.is_active("parsematte_pro")
                or pro_model_manager.is_active("retouchnet_pro")
            )
        ):
            return False

        # Never treat an inactive matting engine as resident (e.g. skip BiRefNet when MODNet is selected).
        if name in ("birefnet_matting", "ben2_matting", "birefnet_lite_matting", "modnet_portrait_matting"):
            if name not in required_model_names_for_device(self.device_info):
                return False
        if self.device_info.device == "cuda" and self.resident_all_enabled():
            if name == "retouchformer":
                return True
            if name == "lama_inpaint":
                return self.device_info.vram_total_mb >= 9000 or self.device_info.vram_limit_mb >= 7000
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

    def _evict_cuda_models_locked(self, exclude: Sequence[str] = ()) -> List[str]:
        """Evict loaded CUDA sessions (including CUDA residents) while keeping CPU models loaded."""
        from core.pro_models import pro_model_manager

        excluded = set(exclude)
        evicted: List[str] = []
        for name in list(self._instances.keys()):
            if name in excluded:
                continue
            if self._providers_used.get(name) == "CUDAExecutionProvider":
                if self.unload_model(name):
                    evicted.append(name)
        for pro_key in pro_model_manager.unload_cuda_models(exclude=exclude):
            evicted.append(f"pro:{pro_key}")
        return evicted

    def unload_cuda_models(self, exclude: Sequence[str] = ()) -> List[str]:
        """Release loaded CUDA sessions before running an exclusive high-VRAM model."""
        if self.device_info.device != "cuda":
            return []
        with self._global_lock:
            return self._evict_cuda_models_locked(exclude=exclude)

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
        """Release heavy non-resident model after inference only when memory headroom requires it.

        When ``CEIVI_RESIDENT_ALL=1`` or ``CEIVI_KEEP_HEAVY_LOADED=1``, heavy models stay warm in VRAM.
        On CUDA in default mode, specs with ``release_after_use`` (e.g. RetouchFormer) also stay warm
        if ``cuda_free_memory_mib()`` still reports >= 1000 MiB headroom after inference, releasing only
        when VRAM headroom is tight.
        """
        if name not in MODEL_SPECS or self.is_resident(name):
            return
        keep_heavy = self.resident_all_enabled() or ceivi_env_str(
            "KEEP_HEAVY_LOADED", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        if keep_heavy:
            return
        spec = MODEL_SPECS[name]
        if self.device_info.device == "cuda" and spec.get("release_after_use", False):
            free_mib = cuda_free_memory_mib()
            if free_mib is not None and free_mib >= 1000:
                return
            self.unload_model(name)
            return
        if not self.device_info.unload_heavy_after_use and not spec.get("release_after_use", False):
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
        """Preload active resident models & run tiny JIT/cuDNN warmup so first user call has 0 cold-start."""
        active_required = set(required_model_names_for_device(self.device_info))
        warm_names: List[str] = []
        for name in MODEL_SPECS:
            if not self.is_resident(name):
                continue
            if name in active_required or (
                name == "retouchformer" and self.optional_model_status("retouchformer")["available"]
            ):
                if self.get_model(name) is not None:
                    warm_names.append(name)

        # Tiny 128x128 dummy pass warms XNNPACK/TFLite kernels once at startup
        try:
            import mediapipe as mp
            import numpy as np

            dummy = np.full((128, 128, 3), 128, dtype=np.uint8)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
            if "mediapipe_face_landmarker" in self._instances:
                with self.lock_for("mediapipe_face_landmarker"):
                    self._instances["mediapipe_face_landmarker"].detect(mp_img)
            if "mediapipe_selfie_multiclass" in self._instances:
                with self.lock_for("mediapipe_selfie_multiclass"):
                    self._instances["mediapipe_selfie_multiclass"].segment(mp_img)
        except Exception as exc:
            logger.debug("MediaPipe warmup inference skipped: %s", exc)

        # Warm ONNX CUDA sessions once at startup so cuDNN algorithm search happens before user traffic
        if self.device_info.device == "cuda":
            for name in warm_names:
                if MODEL_SPECS[name]["engine"] == "onnxruntime" and name in self._instances:
                    self._warmup_onnx_session(name, self._instances[name])

        # Warm optional self-trained Pro models when verified weights are present
        from core.pro_models import pro_model_manager

        pro_model_manager.warmup_active_models()

    def schedule_rewarm_residents(self, names: Sequence[str]) -> bool:
        """Asynchronously re-load evicted resident CUDA models so subsequent calls stay 0-latency."""
        has_pro = any(n.startswith("pro:") for n in names)
        targets = [n for n in names if n in MODEL_SPECS and self.is_resident(n) and not self.is_loaded(n)]
        if (not targets and not has_pro) or self.device_info.device != "cuda":
            return False
        with self._rewarm_lock:
            if self._rewarm_active:
                return False
            self._rewarm_active = True

        def _worker() -> None:
            try:
                for name in targets:
                    # Stop re-warming if an exclusive heavy model was loaded again concurrently
                    if self.is_loaded("retouchformer") and not self.resident_all_enabled():
                        break
                    if not self.is_loaded(name):
                        sess = self.get_model(name)
                        if sess is not None and MODEL_SPECS[name]["engine"] == "onnxruntime":
                            self._warmup_onnx_session(name, sess)
                if has_pro and not (self.is_loaded("retouchformer") and not self.resident_all_enabled()):
                    from core.pro_models import pro_model_manager

                    pro_model_manager.warmup_active_models()
            except Exception as exc:
                logger.debug("Background resident re-warm skipped: %s", exc)
            finally:
                with self._rewarm_lock:
                    self._rewarm_active = False

        t = threading.Thread(target=_worker, name="ceivi-rewarm-residents", daemon=True)
        t.start()
        return True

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
            if self.device_info.device == "cuda" and spec.get("exclusive_cuda", False):
                free_mib = cuda_free_memory_mib()
                if free_mib is None or free_mib < incoming_mb:
                    self._evict_cuda_models_locked(exclude=(name,))
            else:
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

            if name == "mediapipe_selfie_multiclass":
                opts = vision.ImageSegmenterOptions(
                    base_options=base_opts,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                return vision.ImageSegmenter.create_from_options(opts), "MediaPipe-XNNPACK-CPU"

        if engine == "onnxruntime":
            import onnxruntime as ort

            cpu_threads = ceivi_env_int("ORT_THREADS", min(4, os.cpu_count() or 2))
            is_cuda = self.device_info.device == "cuda"
            is_retouchformer_cuda = is_cuda and name == "retouchformer"
            # RetouchFormer is released right after use and has large chunked VRT attention tensors.
            # Disabling static mem_reuse/mem_pattern lets BFCArena immediately recycle freed attention
            # buffers (~2.5 GiB peak instead of >4.5 GiB on RTX 2060 6GB).
            sess_opts = create_ort_session_options(
                intra_threads=max(1, cpu_threads),
                inter_threads=1,
                is_cuda=is_cuda,
                enable_mem_pattern=False if is_retouchformer_cuda else None,
                enable_mem_reuse=False if is_retouchformer_cuda else None,
            )
            arena_limit_mb = (
                retouchformer_cuda_limit_mib(self.device_info)
                if is_retouchformer_cuda
                else None
            )
            providers = get_ort_providers_and_options(
                self.device_info,
                model_vram_limit_mb=int(spec.get("estimated_vram_mb", 1024)) + 512,
                fixed_shape=bool(spec.get("fixed_shape", True)),
                arena_limit_mb=arena_limit_mb,
                cudnn_conv_use_max_workspace=False if is_retouchformer_cuda else None,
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
                    "optional": bool(spec.get("optional", False)),
                    "description": spec["description"],
                }
            )
        return report

    def optional_model_status(self, name: str) -> Dict[str, Any]:
        """Cheap availability status for an OPTIONAL model (never hashes or loads on the health path).

        `available` means: weight file present, pinned in weights_manifest.json, and no recorded
        integrity/load failure. Integrity is still fully verified (SHA-256) on first real load.
        """
        spec = MODEL_SPECS.get(name)
        if spec is None:
            return {"available": False, "weightPresent": False, "reason": "unknown_model"}
        wpath = self.weight_path(name)
        present = wpath.exists() and wpath.stat().st_size > 10_000
        pinned = self.expected_sha256(name, wpath) is not None
        err = self._load_errors.get(name)
        reason: Optional[str] = None
        if not present:
            reason = f"weight file missing at {wpath} (run download_weights.py --with-{name})"
        elif not pinned and self.verify_sha256_enabled():
            reason = f"{wpath.name} is not pinned in weights_manifest.json"
        elif err:
            reason = err
        return {
            "available": bool(present and (pinned or not self.verify_sha256_enabled()) and not err),
            "weightPresent": bool(present),
            "weightFile": wpath.name,
            "loaded": name in self._instances,
            "provider": self._providers_used.get(name, "unloaded"),
            "estimatedVramMb": int(spec.get("estimated_vram_mb", 0)),
            "reason": reason,
        }

    def shutdown(self) -> None:
        """Explicitly close MediaPipe & ONNX sessions to avoid shutdown warnings."""
        for name in list(self._instances.keys()):
            self.unload_model(name)
        from core.pro_models import pro_model_manager

        pro_model_manager.shutdown()


model_manager = ModelManager()
