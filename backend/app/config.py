"""Backend configuration for PixCake Web Studio (v2.8.0 Next-Gen Open-Source Engine)."""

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
    "mediapipe_pose_landmarker": {
        "filename": "pose_landmarker_lite.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "license": "Apache-2.0",
        "engine": "mediapipe",
        "resident": False,
        "estimated_vram_mb": 160,
        "auto_download": False,
        "description": "Legacy MediaPipe Pose Landmarker Lite (unused under v2.9.0 strict RTMW-x policy)",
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
        "estimated_vram_mb": 720,
        "auto_download": os.environ.get("PIXCAKE_MATTING_ENGINE", "").strip().lower() == "ben2",
        "description": "BEN2 Base 1024px FP16 (2025, MIT) Confidence-Guided Refiner Matting (low-VRAM CUDA primary)",
    },
    "birefnet_matting": {
        "filename": "birefnet_matting.onnx",
        "url": "https://huggingface.co/emrikol/birefnet-matting-onnx/resolve/main/birefnet-matting.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
        "estimated_vram_mb": 1650,
        "auto_download": (
            os.environ.get("PIXCAKE_MATTING_ENGINE", "auto").strip().lower() in ("birefnet_matting", "birefnet")
            or os.environ.get("PIXCAKE_DEVICE", "auto").strip().lower() == "cuda"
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
        "estimated_vram_mb": 380,
        "auto_download": True,
        "description": "EasyPortrait FPN-ResNet50 512px (WACV 2024, Apache-2.0) 8-Class Pixel-Exact Face Parsing (strict primary)",
    },
    "yolox_person_det": {
        "filename": "yolox_m_humanart.onnx",
        "url": "https://huggingface.co/SceneWorks/dwpose-onnx/resolve/main/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": False,
        "estimated_vram_mb": 320,
        "auto_download": True,
        "description": "OpenMMLab YOLOX-m HumanArt (Apache-2.0) Multi-Person Detector for RTMW-x Whole-Body Pose (strict primary)",
    },
    "rtmw_wholebody_pose": {
        "filename": "rtmw_x_wholebody_384x288.onnx",
        "url": "https://huggingface.co/SceneWorks/dwpose-onnx/resolve/main/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx",
        "license": "Apache-2.0",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": False,
        "estimated_vram_mb": 520,
        "auto_download": True,
        "description": "OpenMMLab RTMW-x Cocktail14 384x288 (2024, Apache-2.0) Multi-Person 133-Keypoint Whole-Body Pose (strict primary)",
    },
    "migan_inpaint": {
        "filename": "migan_pipeline_v2.onnx",
        "url": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        "license": "MIT",
        "engine": "onnxruntime",
        "resident": False,
        "resident_on_cuda": True,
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
        "description": "LaMa Large Mask Fourier Inpainting ONNX (clean background plate & large-area eraser, auto-evicted on 6GB VRAM)",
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
        "description": "MODNet Portrait Matting (selected strictly on constrained <4GB RAM CPU)",
    },
}
