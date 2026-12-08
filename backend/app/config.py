"""Backend configuration for Ceivi Studio / 曦微影像 (v3.0.0 Strict Hardware-Best Engine)."""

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

# Automatic CUDA FP16 preference (`CEIVI_PREFER_FP16=1` by default): when running on CUDA and a
# pre-converted `<stem>_fp16.onnx` exists alongside a safe FP32 model (see `backend/tools/convert_fp16.py`),
# load the FP16 variant automatically. LaMa stays FP32 because of FFT ops.
PREFER_FP16_ON_CUDA = ceivi_env_str("PREFER_FP16", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

# 100% Open-Source Commercial-Safe Model Registry (MIT / Apache-2.0, zero paid APIs)
# Designed for Linux CUDA GPUs (e.g. RTX 2060 6GB+) and CPU hosts in strict zero-fallback hardware-best mode.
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
    "mediapipe_selfie_multiclass": {
        "filename": "selfie_multiclass_256x256.tflite",
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": True,
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "MediaPipe Selfie Multiclass Segmenter (full-body hair/body-skin/clothes segmentation)",
    },
    "ben2_matting": {
        "filename": "ben2_base.onnx",
        "url": "https://huggingface.co/PramaLLC/BEN2/resolve/main/BEN2_Base.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": False,
        "fixed_shape": True,
        "fp16_safe": False,  # upstream BEN2_Base.onnx is already FP16
        "estimated_vram_mb": 720,
        "auto_download": ceivi_env_str("MATTING_ENGINE", "").strip().lower() == "ben2",
        "description": "BEN2 Base 1024px FP16 (2025, MIT) Confidence-Guided Refiner Matting (low-VRAM CUDA primary)",
    },
    "birefnet_matting": {
        "filename": "birefnet_matting.onnx",
        "url": "https://huggingface.co/emrikol/birefnet-matting-onnx/resolve/main/birefnet-matting.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": True,
        "fp16_safe": True,  # offline FP16 conversion supported via backend/tools/convert_fp16.py
        "estimated_vram_mb": 1650,
        "auto_download": (
            ceivi_env_str("MATTING_ENGINE", "auto").strip().lower() in ("birefnet_matting", "birefnet")
            or ceivi_env_str("DEVICE", "auto").strip().lower() == "cuda"
        ),
        "description": "BiRefNet-Matting Swin-L 1024px (2025, MIT) Ultra Hair-Strand Alpha Matting (strict CUDA primary)",
    },
    "birefnet_lite_matting": {
        "filename": "birefnet_lite.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": False,
        "fixed_shape": True,
        "fp16_safe": False,
        "estimated_vram_mb": 650,
        "auto_download": True,
        "description": "BiRefNet-Lite 1024px (2024, MIT) Dichotomous Portrait Matting (high-RAM CPU primary)",
    },
    "easyportrait_face_parsing": {
        "filename": "easyportrait_fpn_r50_512.onnx",
        "url": "https://huggingface.co/sadzip/EasyPortrait-ONNX/resolve/main/fpn_resnet50_fp_512.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": True,
        "fp16_safe": True,  # offline FP16 conversion supported via backend/tools/convert_fp16.py
        "estimated_vram_mb": 380,
        "auto_download": True,
        "description": "EasyPortrait FPN-ResNet50 512px (WACV 2024, Apache-2.0) 8-Class Pixel-Exact Face Parsing (strict primary)",
    },
    "migan_inpaint": {
        "filename": "migan_pipeline_v2.onnx",
        "url": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": False,  # dynamic crop size per brush ROI
        "fp16_safe": False,
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "Picsart MI-GAN Pipeline v2 (ICCV 2023, MIT) Local Object/Blemish Neural Inpainting (strict local primary)",
    },
    "abpn_retouch_generator": {
        "filename": "retouch_generator.onnx",
        "url": "https://modelscope.cn/models/damo/cv_unet_skin_retouching_torch/resolve/master/pytorch_model.pt",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": True,
        "fixed_shape": True,
        "fp16_safe": True,  # offline FP16 conversion supported via backend/tools/convert_fp16.py
        "estimated_vram_mb": 350,
        "auto_download": False,
        "description": "Alibaba DAMO ABPN (CVPR 2022) Neural Neutral-Gray Skin Retouching Generator (ONNX)",
    },
    "abpn_local_detection": {
        "filename": "local_detection.onnx",
        "url": "https://modelscope.cn/models/damo/cv_unet_skin_retouching_torch/resolve/master/joint_20210926.pth",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": True,
        "fp16_safe": False,
        "estimated_vram_mb": 320,
        "auto_download": False,
        "description": "Alibaba DAMO ABPN Local Acne/Freckle/Blemish Segmentation Detector (ONNX)",
    },
    "abpn_local_inpainting": {
        "filename": "local_inpainting.onnx",
        "url": "https://modelscope.cn/models/damo/cv_unet_skin_retouching_torch/resolve/master/joint_20210926.pth",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "fixed_shape": True,
        "fp16_safe": False,
        "estimated_vram_mb": 580,
        "auto_download": False,
        "description": "Alibaba DAMO ABPN Surgical Local Blemish Neural Inpainter (ONNX)",
    },
    "lama_inpaint": {
        "filename": "lama_fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "fixed_shape": True,
        "fp16_safe": False,  # explicitly kept FP32: Fast Fourier Convolution (FFT) ops degrade in FP16
        "estimated_vram_mb": 1850,
        "auto_download": ceivi_env_str("ENABLE_LAMA", "1") == "1",
        "description": "LaMa Large Mask Fourier Inpainting ONNX (large-area eraser, kept FP32 for FFT stability, auto-evicted on 6GB VRAM)",
    },
    "modnet_portrait_matting": {
        "filename": "modnet_portrait.onnx",
        "url": "https://huggingface.co/onnx-community/modnet-webnn/resolve/main/onnx/model.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": True,
        "resident_on_cuda": True,
        "fixed_shape": False,  # dynamic aspect-matched 512px dimensions
        "fp16_safe": False,
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "MODNet Portrait Matting (lightweight 220MB CUDA/CPU portrait alpha matting)",
    },
    # OPTIONAL model (never in required_model_names_for_device): absent weight => feature reported
    # unavailable in /api/health (`features.deepRetouch=false`) without degrading strict mode.
    "retouchformer": {
        "filename": "retouchformer_fp32.onnx",
        "filename_cuda": "retouchformer_fp16.onnx",
        "precision_env": "RETOUCHFORMER_PRECISION",  # CEIVI_RETOUCHFORMER_PRECISION=auto|fp16|fp32
        "url": None,  # exported offline: backend/tools/retouchformer/export_onnx.py
        "export_tool": "backend/tools/retouchformer/export_onnx.py",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": False,
        "release_after_use": True,
        "exclusive_cuda": True,
        "fixed_shape": True,
        "fp16_safe": True,
        "optional": True,
        "estimated_vram_mb": 2600,
        "auto_download": False,
        "description": "RetouchFormer (AAAI 2024, weights MIT) optional 512px FFHQ-aligned deep blemish retouching "
        "(offline-exported ONNX; FP16 on CUDA / FP32 on CPU; mask-guided low-frequency fusion)",
    },
}
