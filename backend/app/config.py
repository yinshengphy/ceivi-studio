"""Backend configuration for Ceivi Studio / 曦微影像 (v3.0.0 Strict Zero-Fallback Engine)."""

from __future__ import annotations

from pathlib import Path

from core.env import ceivi_env_int, ceivi_env_str

# Project directories
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
WEIGHTS_DIR = Path(ceivi_env_str("WEIGHTS_DIR", str(BACKEND_DIR / "weights")))
CACHE_DIR = Path(ceivi_env_str("CACHE_DIR", str(BACKEND_DIR / "cache")))
DATA_DIR = Path(ceivi_env_str("DATA_DIR", str(BACKEND_DIR / "data")))
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
DEMO_DIR = PROJECT_ROOT / "frontend" / "public" / "demo"

# Ensure directories exist
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

# Per-account persistent file storage quota (default 2 GiB, configurable via CEIVI_DEFAULT_USER_QUOTA_MB)
DEFAULT_USER_QUOTA_BYTES = ceivi_env_int("DEFAULT_USER_QUOTA_MB", 2048) * 1024 * 1024
TASK_PROXY_MAX_EDGE = ceivi_env_int("TASK_PROXY_MAX_EDGE", 2048)
TASK_THUMB_MAX_EDGE = ceivi_env_int("TASK_THUMB_MAX_EDGE", 480)

# Runtime limits & tuning
MAX_ANALYSIS_LONG_EDGE = ceivi_env_int("MAX_ANALYSIS_DIM", 1024)
MAX_MASK_LONG_EDGE = ceivi_env_int("MAX_MASK_DIM", 1024)
MEMORY_CACHE_MAX_ITEMS = ceivi_env_int("MEM_CACHE_ITEMS", 64)
DISK_CACHE_MAX_DIRS = ceivi_env_int("DISK_CACHE_DIRS", 128)

# CORS allowlist (CEIVI_CORS_ORIGINS, comma separated). Same-origin requests (SPA served by this backend)
# never need CORS. Defaults cover the Capacitor Android/iOS WebView origins and local dev servers on any
# port. `*` restores the legacy allow-all behaviour (without credentials).
DEFAULT_CORS_ORIGINS = (
    "capacitor://localhost",
    "ionic://localhost",
    "http://localhost",
    "https://localhost",
    "http://127.0.0.1",
    "https://127.0.0.1",
)
_cors_env = ceivi_env_str("CORS_ORIGINS", "").strip()
if _cors_env:
    CORS_ALLOW_ORIGINS = [o.strip().rstrip("/") for o in _cors_env.split(",") if o.strip()]
else:
    CORS_ALLOW_ORIGINS = list(DEFAULT_CORS_ORIGINS)
# Local dev servers on any port (Vite :5173, Capacitor live-reload, ...). Disable with CEIVI_CORS_LOCAL_PORTS=0.
CORS_ALLOW_ORIGIN_REGEX = (
    r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
    if ceivi_env_str("CORS_LOCAL_PORTS", "1").strip().lower() not in ("0", "false", "no", "off")
    and "*" not in CORS_ALLOW_ORIGINS
    else None
)

# 4 Required Single-Responsibility Open-Source Models (MIT / Apache-2.0, zero fallback models).
# Core color grading, portrait parsing, and commercial skin retouching run strictly on the 3 self-trained
# Pro-Max FP16 ONNX models registered in `backend/core/pro_models.py`.
MODEL_SPECS = {
    "mediapipe_face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": True,
        "estimated_vram_mb": 180,
        "auto_download": True,
        "description": "MediaPipe Face Landmarker (478 3D face landmarks + iris + multi-face detection)",
    },
    "modnet_portrait_matting": {
        "filename": "modnet_portrait.onnx",
        "url": "https://huggingface.co/onnx-community/modnet-webnn/resolve/main/onnx/model.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": True,
        "resident_on_cuda": True,
        "fixed_shape": False,  # dynamic aspect-matched 512px dimensions
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "MODNet Portrait Matting (25MB CUDA/CPU portrait alpha matting paired with Parse-Pro-Max ear guard)",
    },
    "migan_inpaint": {
        "filename": "migan_pipeline_v2.onnx",
        "url": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": False,  # dynamic crop size per brush ROI
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "Picsart MI-GAN Pipeline v2 (ICCV 2023, MIT) Local Object/Blemish Neural Inpainting (span <= 420px)",
    },
    "lama_inpaint": {
        "filename": "lama_fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "fixed_shape": True,
        "estimated_vram_mb": 1850,
        "auto_download": True,
        "description": "LaMa Large Mask Fourier Inpainting ONNX (wide-area eraser span > 420px, FP32 for FFT stability)",
    },
}
