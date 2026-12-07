"""Backend configuration for PixCake Web Studio (V2 Neural Open-Source Engine)."""

from __future__ import annotations

import os
from pathlib import Path

# Project directories
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
WEIGHTS_DIR = Path(os.environ.get("PIXCAKE_WEIGHTS_DIR", BACKEND_DIR / "weights"))
CACHE_DIR = Path(os.environ.get("PIXCAKE_CACHE_DIR", BACKEND_DIR / "cache"))
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
DEMO_DIR = PROJECT_ROOT / "frontend" / "public" / "demo"

# Ensure directories exist
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Runtime limits & tuning
MAX_ANALYSIS_LONG_EDGE = int(os.environ.get("PIXCAKE_MAX_ANALYSIS_DIM", "1024"))
MAX_MASK_LONG_EDGE = int(os.environ.get("PIXCAKE_MAX_MASK_DIM", "1024"))
MAX_RAW_PROXY_LONG_EDGE = int(os.environ.get("PIXCAKE_MAX_RAW_DIM", "2048"))
MEMORY_CACHE_MAX_ITEMS = int(os.environ.get("PIXCAKE_MEM_CACHE_ITEMS", "64"))
DISK_CACHE_MAX_DIRS = int(os.environ.get("PIXCAKE_DISK_CACHE_DIRS", "128"))

# 100% Open-Source Commercial-Safe Model Registry (MIT / Apache-2.0, zero paid APIs)
# Designed for Linux RTX 2060 (6GB VRAM safe budget <= 4500MB) with transparent CPU fallback.
MODEL_SPECS = {
    "mediapipe_face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": True,
        "estimated_vram_mb": 180,
        "auto_download": True,
        "description": "MediaPipe Face Landmarker (478 3D face landmarks + multi-face detection)",
    },
    "mediapipe_pose_landmarker": {
        "filename": "pose_landmarker_lite.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": True,
        "estimated_vram_mb": 160,
        "auto_download": True,
        "description": "MediaPipe Pose Landmarker Lite (33 body skeleton landmarks)",
    },
    "mediapipe_selfie_multiclass": {
        "filename": "selfie_multiclass_256x256.tflite",
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": True,
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "MediaPipe Selfie Multiclass Segmenter (background/hair/body-skin/face-skin/clothes/other)",
    },
    "birefnet_lite_matting": {
        "filename": "birefnet_lite.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "estimated_vram_mb": 650,
        "auto_download": True,
        "description": "BiRefNet-Lite 1024px SOTA Dichotomous Portrait Matting (auto-primary on CUDA GPU, optional on CPU)",
    },
    "abpn_retouch_generator": {
        "filename": "retouch_generator.onnx",
        "url": "https://modelscope.cn/models/damo/cv_unet_skin_retouching_torch/resolve/master/pytorch_model.pt",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": True,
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
        "estimated_vram_mb": 1850,
        "auto_download": os.environ.get("PIXCAKE_ENABLE_LAMA", "1") == "1",
        "description": "LaMa Large Mask Fourier Inpainting ONNX (clean background plate & AI eraser, auto-evicted on CPU/6GB VRAM)",
    },
    "modnet_portrait_matting": {
        "filename": "modnet_portrait.onnx",
        "url": "https://huggingface.co/onnx-community/modnet-webnn/resolve/main/onnx/model.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": True,
        "resident_on_cuda": False,
        "estimated_vram_mb": 220,
        "auto_download": True,
        "description": "MODNet Lightweight Portrait Matting (CPU-first primary with MediaPipe ear-guard fusion; fallback on CUDA)",
    },
}
