"""PASS 0: Automatic AI Resolution & Sharpness Enhancement (Real-ESRGAN-2x + GPEN-BFR-512).

Designed specifically for low-resolution, compressed, or soft/slightly out-of-focus portraits
on a 6 GB GPU (RTX 2060, 4500 MB VRAM budget):
  1. Fast Auto-Quality Gate (`assess_image_clarity`, ~15 ms CPU):
     - Automatically triggers on low-res (<1600px long edge or <1.8 MP) or soft/small-face
       photos (<2200px with low sharpness or <180px face).
     - 100% bypasses clean high-resolution camera photos (e.g. 20MP Canon) with zero GPU work.
  2. Whole-Image 2x Super-Resolution (`Real-ESRGAN-x2plus FP16`, 256px tiled w/ 16px pad):
     - Cleans JPEG artifacts and crisply upscales clothing, hair, text, and scenery without
       gritty noise or hallucination.
  3. High-Fidelity Face Restoration (`GPEN-BFR-512 FP16`, 80% default blend):
     - Uses YuNet 5-point landmarks -> exact FFHQ 512px similarity alignment -> GPEN-BFR-512.
     - Inverse-warps cleanly with Parse-Pro-Max head/hair/glasses mask gating (when active)
       so background textures behind the head remain 100% untouched and eyeglass rims stay crisp.
  4. Zero Idle VRAM (`release_after_use`):
     - Both ONNX sessions load on-demand and unload immediately after inference when
       `CEIVI_UNLOAD_HEAVY_AFTER_USE=1` (default in `Dockerfile.cuda`), keeping idle VRAM at 0 MB.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.env import ceivi_env_str
from core.model_manager import StrictModelUnavailableError
from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.clarity_enhance")

# Exact FFHQ 5-point template at 512x512 (viewer-left eye first), matching retouchformer_skin.py
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

DEFAULT_FACE_BLEND = 0.80
DEFAULT_TILE_SIZE = 256
DEFAULT_TILE_PAD = 16
MAX_SR_INPUT_LONG_EDGE = 2048  # Caps 2x output at <= 4096px for RTX 2060 & mobile WebGL safety
AUTO_LOW_RES_LONG_EDGE = 1600
AUTO_LOW_RES_MP = 1.80
AUTO_SOFT_LONG_EDGE = 2200
AUTO_SOFT_LAPLACIAN = 95.0
AUTO_SMALL_FACE_PX = 180.0
MAX_FACES_TO_RESTORE = 6


@dataclass
class DetectedFace5Pt:
    bbox: np.ndarray  # [x, y, w, h]
    kps5: np.ndarray  # [5, 2] viewer-left eye, viewer-right eye, nose, left mouth, right mouth
    score: float


@dataclass
class ClarityAssessment:
    width: int
    height: int
    long_edge: int
    megapixels: float
    sharpness_score: float
    face_count: int
    min_face_px: float
    needs_enhance: bool
    reason: str
    faces: List[DetectedFace5Pt]


def compute_normalized_sharpness(rgb_u8: np.ndarray, norm_long_edge: int = 1024) -> float:
    """Resolution-invariant Laplacian variance measured on a <=1024px view."""
    h, w = rgb_u8.shape[:2]
    long_edge = max(h, w)
    if long_edge > norm_long_edge:
        scale = norm_long_edge / float(long_edge)
        small = cv2.resize(
            rgb_u8,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = rgb_u8
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_faces_yunet(rgb_u8: np.ndarray, score_threshold: float = 0.55) -> List[DetectedFace5Pt]:
    """Fast CPU 5-point face detection via OpenCV FaceDetectorYN (228 KB YuNet ONNX, 0 MB VRAM)."""
    yunet_path = pro_model_manager.resolve_weight_path("clarity_yunet")
    if yunet_path is None or not pro_model_manager.verify_weight("clarity_yunet", yunet_path):
        return []

    h, w = rgb_u8.shape[:2]
    # Run YuNet at <= 1280px long edge for speed (~8 ms), then rescale coordinates back
    max_det = 1280
    scale = 1.0
    if max(h, w) > max_det:
        scale = max_det / float(max(h, w))
        dw = max(32, int(round(w * scale)))
        dh = max(32, int(round(h * scale)))
        det_bgr = cv2.cvtColor(cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    else:
        dw, dh = w, h
        det_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

    try:
        detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (dw, dh),
            score_threshold=float(score_threshold),
            nms_threshold=0.3,
            top_k=20,
        )
        _, raw_faces = detector.detect(det_bgr)
    except Exception as exc:
        logger.warning("YuNet face detection failed: %s", exc)
        return []

    if raw_faces is None or len(raw_faces) == 0:
        return []

    inv_scale = 1.0 / scale
    results: List[DetectedFace5Pt] = []
    for row in raw_faces:
        bbox = (row[:4].astype(np.float32)) * inv_scale
        if min(float(bbox[2]), float(bbox[3])) < 24.0:
            continue
        kps5 = (row[4:14].reshape(5, 2).astype(np.float32)) * inv_scale
        # Canonicalize viewer-left vs viewer-right eyes and mouth corners
        if kps5[0, 0] > kps5[1, 0]:
            kps5[[0, 1]] = kps5[[1, 0]]
        if kps5[3, 0] > kps5[4, 0]:
            kps5[[3, 4]] = kps5[[4, 3]]
        results.append(DetectedFace5Pt(bbox=bbox, kps5=kps5, score=float(row[14])))

    # Prioritize largest confident faces
    results.sort(key=lambda f: float(f.bbox[2] * f.bbox[3]) * f.score, reverse=True)
    return results[:MAX_FACES_TO_RESTORE]


def assess_image_clarity(rgb_u8: np.ndarray) -> ClarityAssessment:
    """Evaluate resolution, sharpness, and face sizes to decide whether PASS 0 should trigger."""
    h, w = rgb_u8.shape[:2]
    long_edge = max(h, w)
    mp = (float(w) * float(h)) / 1_000_000.0
    sharpness = compute_normalized_sharpness(rgb_u8)
    faces = detect_faces_yunet(rgb_u8)
    min_face = min((min(float(f.bbox[2]), float(f.bbox[3])) for f in faces), default=0.0)

    if long_edge < AUTO_LOW_RES_LONG_EDGE or mp < AUTO_LOW_RES_MP:
        needs, reason = True, "low_resolution"
    elif long_edge < AUTO_SOFT_LONG_EDGE and (
        sharpness < AUTO_SOFT_LAPLACIAN or (len(faces) > 0 and min_face < AUTO_SMALL_FACE_PX)
    ):
        needs, reason = True, "soft_or_small_face"
    else:
        needs, reason = False, "already_high_res"

    return ClarityAssessment(
        width=w,
        height=h,
        long_edge=long_edge,
        megapixels=mp,
        sharpness_score=sharpness,
        face_count=len(faces),
        min_face_px=min_face,
        needs_enhance=needs,
        reason=reason,
        faces=faces,
    )


def _run_realesrgan_x2_tiled(
    sess: Any,
    rgb_u8: np.ndarray,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_pad: int = DEFAULT_TILE_PAD,
) -> np.ndarray:
    """Run Real-ESRGAN-x2plus ONNX in memory-safe tiles (peak < 1.2 GB VRAM on RTX 2060)."""
    scale = 2
    h, w = rgb_u8.shape[:2]
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    in_name = sess.get_inputs()[0].name

    tiles_x = int(np.ceil(w / tile_size))
    tiles_y = int(np.ceil(h / tile_size))
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            ofs_x = tx * tile_size
            ofs_y = ty * tile_size
            in_x0 = max(ofs_x - tile_pad, 0)
            in_x1 = min(ofs_x + tile_size + tile_pad, w)
            in_y0 = max(ofs_y - tile_pad, 0)
            in_y1 = min(ofs_y + tile_size + tile_pad, h)

            tile_u8 = rgb_u8[in_y0:in_y1, in_x0:in_x1]
            th, tw = tile_u8.shape[:2]
            # Real-ESRGAN-x2plus begins with PixelUnshuffle(2), which strictly requires even H & W.
            pad_b = th % 2
            pad_r = tw % 2
            if pad_b or pad_r:
                tile_u8 = cv2.copyMakeBorder(
                    tile_u8, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REPLICATE
                )

            tile = tile_u8.astype(np.float32) / 255.0
            inp = np.ascontiguousarray(tile.transpose(2, 0, 1)[None, ...], dtype=np.float32)
            pred = sess.run(None, {in_name: inp})[0][0]
            pred = np.clip(pred.transpose(1, 2, 0), 0.0, 1.0)
            if pad_b or pad_r:
                pred = pred[: th * scale, : tw * scale, :]

            vx0 = (ofs_x - in_x0) * scale
            vy0 = (ofs_y - in_y0) * scale
            vx1 = (min(ofs_x + tile_size, w) - in_x0) * scale
            vy1 = (min(ofs_y + tile_size, h) - in_y0) * scale

            ox0 = ofs_x * scale
            oy0 = ofs_y * scale
            ox1 = min(ofs_x + tile_size, w) * scale
            oy1 = min(ofs_y + tile_size, h) * scale

            out[oy0:oy1, ox0:ox1] = pred[vy0:vy1, vx0:vx1]

    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def _run_gpen_512(sess: Any, face_rgb_512: np.ndarray) -> np.ndarray:
    """Run GPEN-BFR-512 FP16 ONNX on an aligned 512x512 RGB face crop."""
    x = (face_rgb_512.astype(np.float32) / 255.0 - 0.5) / 0.5
    inp = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: inp})[0][0]
    out = (np.clip(out.transpose(1, 2, 0), -1.0, 1.0) + 1.0) * 0.5
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


_SOFT_FACE_MASK_512: Optional[np.ndarray] = None


def _get_soft_face_mask_512() -> np.ndarray:
    global _SOFT_FACE_MASK_512
    if _SOFT_FACE_MASK_512 is None:
        mask = np.zeros((512, 512), dtype=np.float32)
        m = 42
        mask[m : 512 - m, m : 512 - m] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=24, sigmaY=24)
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        ell = (((xx - 256.0) / 205.0) ** 2 + ((yy - 252.0) / 225.0) ** 2) <= 1.0
        ell_f = cv2.GaussianBlur(ell.astype(np.float32), (0, 0), sigmaX=20, sigmaY=20)
        _SOFT_FACE_MASK_512 = np.clip(mask * ell_f, 0.0, 1.0).astype(np.float32)
    return _SOFT_FACE_MASK_512


def _extract_head_and_glasses_masks(rgb_u8: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Optional Parse-Pro-Max head + glasses frame gating so background behind head is never altered."""
    if not pro_model_manager.is_active("parsematte_pro"):
        return None, None
    try:
        sess = pro_model_manager.get_session("parsematte_pro")
        if sess is None:
            return None, None
        h, w = rgb_u8.shape[:2]
        inp_512 = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = ((inp_512 - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)
        in_name = sess.get_inputs()[0].name
        with pro_model_manager.lock_for("parsematte_pro"):
            outs = sess.run(None, {in_name: x})
        parsing_raw = outs[0][0]
        glasses_raw = outs[1][0] if len(outs) > 1 else None

        if parsing_raw.min() < -0.05 or parsing_raw.max() > 1.05:
            p = parsing_raw - parsing_raw.max(axis=0, keepdims=True)
            probs = np.exp(p) / np.exp(p).sum(axis=0, keepdims=True)
        else:
            probs = np.clip(parsing_raw, 0.0, 1.0)

        head_small = np.clip(
            probs[1] + probs[4] + probs[6] + probs[7] + probs[8] + probs[9],
            0.0,
            1.0,
        )
        m_frame_full: Optional[np.ndarray] = None
        if glasses_raw is not None:
            if glasses_raw.min() < -0.05 or glasses_raw.max() > 1.05:
                g = 1.0 / (1.0 + np.exp(-np.clip(glasses_raw, -20.0, 20.0)))
            else:
                g = np.clip(glasses_raw, 0.0, 1.0)
            p_union = (
                np.clip(1.0 - (1.0 - g[0]) * (1.0 - g[1]), 0.0, 1.0)
                if g.ndim == 3 and g.shape[0] >= 2
                else np.clip(g[0] if g.ndim == 3 else g, 0.0, 1.0)
            )
            head_small = np.clip(head_small + p_union, 0.0, 1.0)
            if float(p_union.max()) >= 0.05:
                from app.algorithms.parsematte_pro import estimate_glasses_frame_lens_np

                ph, pw = p_union.shape[:2]
                rgb_s = cv2.resize(rgb_u8, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                m_frame_s, _ = estimate_glasses_frame_lens_np(rgb_s, p_union, probs[1])
                m_frame_full = cv2.resize(m_frame_s, (w, h), interpolation=cv2.INTER_LINEAR)

        head_full = cv2.resize(head_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        head_full = cv2.dilate(head_full, np.ones((11, 11), np.uint8))
        head_full = cv2.GaussianBlur(head_full, (0, 0), sigmaX=6.0)
        return np.clip(head_full, 0.0, 1.0), m_frame_full
    except Exception as exc:
        logger.debug("Optional Parse-Pro-Max head gating skipped during clarity enhance: %s", exc)
        return None, None


def _paste_face_back(
    base_rgb: np.ndarray,
    restored_face_512: np.ndarray,
    M: np.ndarray,
    blend_alpha: float = DEFAULT_FACE_BLEND,
    head_mask: Optional[np.ndarray] = None,
    glasses_frame_mask: Optional[np.ndarray] = None,
    glasses_keep_ratio: float = 0.25,
) -> np.ndarray:
    """Inverse-warp 512x512 GPEN face onto base image with feathered oval + optional head/glasses gating."""
    h, w = base_rgb.shape[:2]
    M_inv = cv2.invertAffineTransform(M)
    warped_face = cv2.warpAffine(
        restored_face_512,
        M_inv,
        (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warped_mask = cv2.warpAffine(
        _get_soft_face_mask_512(),
        M_inv,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    if head_mask is not None:
        warped_mask = warped_mask * head_mask

    alpha = np.clip(warped_mask * float(blend_alpha), 0.0, 1.0)
    if glasses_frame_mask is not None and glasses_keep_ratio > 0.0:
        gf = cv2.GaussianBlur(glasses_frame_mask.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = alpha * (1.0 - np.clip(gf, 0.0, 1.0) * float(glasses_keep_ratio))

    a3 = alpha[:, :, None]
    blended = base_rgb.astype(np.float32) * (1.0 - a3) + warped_face.astype(np.float32) * a3
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def run_clarity_enhance(
    rgb_u8: np.ndarray,
    mode: str = "auto",
    face_blend: float = DEFAULT_FACE_BLEND,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run PASS 0 AI Resolution & Sharpness Enhancement (Real-ESRGAN-2x + GPEN-BFR-512).

    Args:
        rgb_u8: Input RGB uint8 image.
        mode: "auto" (triggers only on low-res/soft photos) or "force" (always enhances).
        face_blend: GPEN-512 face blend ratio in [0.0, 1.0] (default 0.80).

    Returns:
        (output_rgb_u8, metadata_dict)
    """
    t0 = time.perf_counter()
    mode_norm = (mode or "auto").strip().lower()
    if mode_norm not in ("auto", "force"):
        mode_norm = "auto"
    blend = float(np.clip(face_blend, 0.0, 1.0))

    assessment = assess_image_clarity(rgb_u8)
    base_meta: Dict[str, Any] = {
        "applied": False,
        "reason": assessment.reason,
        "engine": "none",
        "scale": 1,
        "inputWidth": assessment.width,
        "inputHeight": assessment.height,
        "outputWidth": assessment.width,
        "outputHeight": assessment.height,
        "facesDetected": assessment.face_count,
        "facesRestored": 0,
        "sharpnessBefore": round(assessment.sharpness_score, 1),
        "sharpnessAfter": round(assessment.sharpness_score, 1),
        "faceBlend": round(blend, 2),
    }

    if mode_norm == "auto" and not assessment.needs_enhance:
        base_meta["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return rgb_u8, base_meta

    sr_active = pro_model_manager.is_active("clarity_sr_pro")
    face_active = pro_model_manager.is_active("clarity_face_pro")
    if not sr_active and not face_active:
        raise StrictModelUnavailableError(
            "clarity_enhance",
            "PASS 0 clarity enhancement weights (real_esrgan_x2.fp16.onnx / gpen_bfr_512.fp16.onnx) are not active.",
        )

    # Keep PASS 0 clarity resident when CEIVI_KEEP_CLARITY_LOADED=1 or CEIVI_RESIDENT_ALL=1 on CUDA;
    # otherwise release immediately after use so idle VRAM stays 0 MB on constrained hosts.
    keep_clarity_raw = ceivi_env_str("KEEP_CLARITY_LOADED", "").strip().lower()
    if keep_clarity_raw in ("1", "true", "yes", "on"):
        unload_after = False
    elif keep_clarity_raw in ("0", "false", "no", "off"):
        unload_after = True
    else:
        resident_raw = ceivi_env_str("RESIDENT_ALL", "0").strip().lower()
        keep_resident_cuda = (
            pro_model_manager.device_info.device == "cuda"
            and resident_raw in ("1", "true", "yes", "on")
        )
        unload_after = not keep_resident_cuda
    do_sr_2x = sr_active and assessment.long_edge <= MAX_SR_INPUT_LONG_EDGE
    engines_used: List[str] = []
    scale_used = 1
    out_rgb = rgb_u8

    # 1. Whole-image 2x Super-Resolution (Real-ESRGAN-x2plus FP16)
    if do_sr_2x:
        try:
            sess_sr = pro_model_manager.get_session("clarity_sr_pro")
            if sess_sr is not None:
                with pro_model_manager.lock_for("clarity_sr_pro"):
                    out_rgb = _run_realesrgan_x2_tiled(sess_sr, rgb_u8)
                scale_used = 2
                engines_used.append("realesrgan_x2")
        finally:
            if unload_after:
                pro_model_manager.unload_session("clarity_sr_pro")

    # 2. High-Fidelity Face Restoration (GPEN-BFR-512 FP16 at 80% blend)
    faces_restored = 0
    if face_active and blend > 0.01 and len(assessment.faces) > 0:
        # Clean bicubic reference at target resolution gives GPEN authentic blur cues
        if scale_used == 2:
            bicubic_ref = cv2.resize(
                rgb_u8,
                (out_rgb.shape[1], out_rgb.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            bicubic_ref = rgb_u8

        head_mask, glasses_frame = _extract_head_and_glasses_masks(out_rgb)
        try:
            sess_gpen = pro_model_manager.get_session("clarity_face_pro")
            if sess_gpen is not None:
                for face in assessment.faces:
                    kps_scaled = face.kps5 * float(scale_used)
                    M, _ = cv2.estimateAffinePartial2D(kps_scaled, FFHQ_TEMPLATE_512, method=cv2.LMEDS)
                    if M is None:
                        continue
                    face_crop_512 = cv2.warpAffine(
                        bicubic_ref,
                        M,
                        (512, 512),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    with pro_model_manager.lock_for("clarity_face_pro"):
                        restored_512 = _run_gpen_512(sess_gpen, face_crop_512)
                    out_rgb = _paste_face_back(
                        out_rgb,
                        restored_512,
                        M,
                        blend_alpha=blend,
                        head_mask=head_mask,
                        glasses_frame_mask=glasses_frame,
                        glasses_keep_ratio=0.25,
                    )
                    faces_restored += 1
                if faces_restored > 0:
                    engines_used.append("gpen_bfr_512")
        finally:
            if unload_after:
                pro_model_manager.unload_session("clarity_face_pro")

    if not engines_used:
        base_meta["reason"] = "no_applicable_pass"
        base_meta["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return rgb_u8, base_meta

    out_h, out_w = out_rgb.shape[:2]
    # Apples-to-apples sharpness comparison at matched output resolution
    ref_for_sharp = (
        cv2.resize(rgb_u8, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        if scale_used == 2
        else rgb_u8
    )
    sharp_before_matched = compute_normalized_sharpness(ref_for_sharp, norm_long_edge=max(out_w, out_h))
    sharp_after = compute_normalized_sharpness(out_rgb, norm_long_edge=max(out_w, out_h))
    meta = {
        **base_meta,
        "applied": True,
        "reason": "manual_force" if mode_norm == "force" else assessment.reason,
        "engine": "+".join(engines_used),
        "scale": scale_used,
        "outputWidth": out_w,
        "outputHeight": out_h,
        "facesRestored": faces_restored,
        "sharpnessBefore": round(sharp_before_matched, 1),
        "sharpnessAfter": round(sharp_after, 1),
        "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    logger.info(
        "PASS 0 clarity enhance applied (%s): %dx%d -> %dx%d | faces=%d | sharp %.1f -> %.1f | %.0f ms",
        meta["engine"],
        assessment.width,
        assessment.height,
        out_w,
        out_h,
        faces_restored,
        assessment.sharpness_score,
        sharp_after,
        meta["timingMs"],
    )
    return out_rgb, meta
