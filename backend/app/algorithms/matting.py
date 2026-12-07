"""SOTA Hair-Strand Portrait Alpha Matting + Foreground Color Decontamination.

Primary engine: BiRefNet-Lite 1024px ONNX (MIT license) — studio-grade ear, shoulder,
and fine hair-strand contour accuracy on both RTX 2060 CUDA and CPU.
Lightweight fallback: MODNet ONNX (Apache-2.0) -> MediaPipe SelfieMulticlass.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from app.image_utils import fast_guided_filter, feather_mask
from core.device import DEVICE_INFO
from core.model_manager import model_manager

logger = logging.getLogger("pixcake.matting")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def run_birefnet_alpha(rgb: np.ndarray, input_size: int = 1024) -> Optional[np.ndarray]:
    """Run BiRefNet-Lite ONNX (MIT) -> razor-sharp float32 [0, 1] portrait alpha matte."""
    sess = model_manager.get_model("birefnet_lite_matting")
    if sess is None:
        return None

    h, w = rgb.shape[:2]
    inp = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inp = (inp - _IMAGENET_MEAN) / _IMAGENET_STD
    inp = np.transpose(inp, (2, 0, 1))[None, :, :, :].astype(np.float32)

    try:
        input_name = sess.get_inputs()[0].name
        with model_manager.lock_for("birefnet_lite_matting"):
            out = sess.run(None, {input_name: inp})[0]
        logits = np.squeeze(out).astype(np.float32)
        if logits.min() < -0.05 or logits.max() > 1.05:
            alpha = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        else:
            alpha = np.clip(logits, 0.0, 1.0)
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)
    except Exception as exc:
        logger.warning("BiRefNet-Lite ONNX inference failed (%s); falling back to MODNet.", exc)
        return None
    finally:
        model_manager.maybe_release_heavy("birefnet_lite_matting")


def run_modnet_alpha(rgb: np.ndarray, ref_size: int = 512) -> Optional[np.ndarray]:
    """Fast photographic portrait matting via MODNet ONNX -> float32 [0, 1] alpha (H, W)."""
    sess = model_manager.get_model("modnet_portrait_matting")
    if sess is None:
        return None

    h, w = rgb.shape[:2]
    if max(h, w) >= ref_size:
        if w >= h:
            rw = ref_size
            rh = max(32, int(round(h * (ref_size / w) / 32.0)) * 32)
        else:
            rh = ref_size
            rw = max(32, int(round(w * (ref_size / h) / 32.0)) * 32)
    else:
        rw = max(32, int(round(w / 32.0)) * 32)
        rh = max(32, int(round(h / 32.0)) * 32)

    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    inp = (resized / 127.5) - 1.0
    inp = np.transpose(inp, (2, 0, 1))[None, :, :, :].astype(np.float32)

    try:
        input_name = sess.get_inputs()[0].name
        with model_manager.lock_for("modnet_portrait_matting"):
            out = sess.run(None, {input_name: inp})[0]
        matte = np.squeeze(out).astype(np.float32)
        if matte.shape[:2] != (h, w):
            matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(matte, 0.0, 1.0)
    except Exception as exc:
        logger.warning("MODNet ONNX inference failed: %s", exc)
        return None


def _fuse_modnet_with_ear_guard(
    rgb: np.ndarray,
    mod_alpha: np.ndarray,
    seg: Optional[dict] = None,
) -> np.ndarray:
    """Protect solid ears, face cheeks, neck, white collars, and blazer shoulders using MediaPipe
    skin/clothes interior masks while keeping MODNet's crisp continuous hair-strand alpha.
    """
    h, w = rgb.shape[:2]
    if seg is None:
        from app.algorithms.portrait import segment_selfie_multiclass

        seg = segment_selfie_multiclass(rgb)

    face_skin = seg.get("faceSkin", np.zeros((h, w), dtype=np.float32))
    body_skin = seg.get("bodySkin", np.zeros((h, w), dtype=np.float32))
    clothes = seg.get("clothes", np.zeros((h, w), dtype=np.float32))
    solid_body = np.clip(face_skin + body_skin + clothes, 0.0, 1.0)
    if solid_body.shape[:2] != (h, w):
        solid_body = cv2.resize(solid_body, (w, h), interpolation=cv2.INTER_LINEAR)

    # Confident interior core rescues ears & bright shirt collars that MODNet can clip on light backdrops
    solid_core = np.clip((solid_body - 0.35) / 0.40, 0.0, 1.0).astype(np.float32)
    solid_core = cv2.GaussianBlur(solid_core, (5, 5), 0)
    fused = np.maximum(mod_alpha, solid_core * 0.96)

    guide = rgb.astype(np.float32) / 255.0
    r_guide = max(4, int(round(min(h, w) * 0.008)))
    alpha_ref = fast_guided_filter(guide, fused, radius=r_guide, eps=3.0e-4, subsample=1)
    fringe = np.clip(4.0 * fused * (1.0 - fused), 0.0, 1.0)
    return np.clip(fused * (1.0 - 0.45 * fringe) + alpha_ref * (0.45 * fringe), 0.0, 1.0).astype(np.float32)


def run_best_portrait_alpha(
    rgb: np.ndarray,
    seg: Optional[dict] = None,
) -> Tuple[Optional[np.ndarray], str]:
    """Return best portrait alpha matte honoring CPU-first vs CUDA matting engine policy."""
    if DEVICE_INFO.matting_engine == "birefnet":
        bi = run_birefnet_alpha(rgb, input_size=1024)
        if bi is not None:
            return bi, "birefnet_lite"

    mod = run_modnet_alpha(rgb, ref_size=512)
    if mod is not None:
        return _fuse_modnet_with_ear_guard(rgb, mod, seg=seg), "modnet_earguard"

    # Fallback to BiRefNet if MODNet weight is unavailable
    bi = run_birefnet_alpha(rgb, input_size=1024)
    if bi is not None:
        return bi, "birefnet_lite"

    return None, "none"


def compute_portrait_matting(
    rgb: np.ndarray,
    seg_person_mask: Optional[np.ndarray] = None,
    seg: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SOTA hair-strand alpha matte (uint8) and decontaminated RGB foreground.

    Returns:
        (alpha_u8 (H, W), decontaminated_fg_rgb_u8 (H, W, 3))
    """
    h, w = rgb.shape[:2]
    guide = rgb.astype(np.float32) / 255.0

    alpha_net, source = run_best_portrait_alpha(rgb, seg=seg)

    if source == "birefnet_lite" and alpha_net is not None:
        # BiRefNet-Lite 1024px already produces razor-sharp ears, shoulders, and hair contours.
        r_guide = max(3, int(round(min(h, w) * 0.006)))
        alpha_guided = fast_guided_filter(guide, alpha_net, radius=r_guide, eps=2.5e-4, subsample=1)
        fringe = np.clip(4.0 * alpha_net * (1.0 - alpha_net), 0.0, 1.0)
        alpha = np.clip(alpha_net * (1.0 - 0.35 * fringe) + alpha_guided * (0.35 * fringe), 0.0, 1.0)
    elif alpha_net is not None:
        # Already ear-guarded & fringe-snapped via _fuse_modnet_with_ear_guard
        alpha = alpha_net
    elif seg_person_mask is not None:
        alpha = seg_person_mask.astype(np.float32)
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        from app.algorithms.portrait import segment_selfie_multiclass

        alpha = segment_selfie_multiclass(rgb)["person"]

    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    decontam_rgb = _decontaminate_foreground(guide, alpha)

    alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    decontam_u8 = np.clip(np.round(decontam_rgb * 255.0), 0, 255).astype(np.uint8)
    return alpha_u8, decontam_u8


def _decontaminate_foreground(img_f: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Eliminate background color spill on semi-transparent hair strands & contour fringes."""
    h, w, _ = img_f.shape
    a3 = alpha[:, :, None]

    fg_w = np.clip((alpha - 0.65) / 0.35, 0.0, 1.0).astype(np.float32)
    bg_w = np.clip((0.25 - alpha) / 0.25, 0.0, 1.0).astype(np.float32)

    k = max(13, int(round(min(h, w) * 0.028)) | 1)
    fg_num = cv2.GaussianBlur(img_f * fg_w[:, :, None], (k, k), 0)
    fg_den = cv2.GaussianBlur(fg_w, (k, k), 0)[:, :, None] + 1e-5
    F_est = np.clip(fg_num / fg_den, 0.0, 1.0)

    bg_num = cv2.GaussianBlur(img_f * bg_w[:, :, None], (k, k), 0)
    bg_den = cv2.GaussianBlur(bg_w, (k, k), 0)[:, :, None] + 1e-5
    B_est = np.clip(bg_num / bg_den, 0.0, 1.0)

    F_unmix = np.clip((img_f - (1.0 - a3) * B_est) / np.maximum(a3, 0.22), 0.0, 1.0)
    F_clean = np.clip(F_est * (1.0 - a3 * 0.55) + F_unmix * (a3 * 0.55), 0.0, 1.0)

    edge_blend = np.clip((0.94 - alpha) / 0.85, 0.0, 1.0) * np.clip(alpha / 0.06, 0.0, 1.0)
    outer_blend = np.clip((0.10 - alpha) / 0.10, 0.0, 1.0)
    decontam = img_f * (1.0 - edge_blend[:, :, None]) + F_clean * edge_blend[:, :, None]
    decontam = decontam * (1.0 - outer_blend[:, :, None]) + F_est * outer_blend[:, :, None]
    return np.clip(decontam, 0.0, 1.0)
