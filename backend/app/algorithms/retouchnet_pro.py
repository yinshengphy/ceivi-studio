"""Ceivi-RetouchNet-Commercial (768px 2-Output Clean/Delta FP16 ONNX) Inference.

Single unified commercial retouching model producing all decoupled Ceivi Studio L2 WebGL2 textures:
  1. `neutralGrayDelta` — 128-aligned Pegtop Soft-Light dodge & burn map (100% pore retention)
  2. `blemishDelta`     — localized discrete blemish/freckle/redness removal
  3. `wrinkleDelta`     — anatomical undereye/nasolabial/forehead neural lift + neck smoothing
  4. `imperfectionMask` — soft discrete imperfection localization map

All legacy 4-head (512px / 768px v1) and DAMO ABPN fallback paths have been permanently removed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.image_utils import feather_mask
from core.model_manager import StrictModelUnavailableError
from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.retouchnet_pro")

INPUT_SIZE = 768


@dataclass
class RetouchNetProResult:
    neutral_gray_u8: np.ndarray  # (H, W, 3) uint8, 128 = exact Pegtop identity
    blemish_rgb_u8: np.ndarray  # (H, W, 3) uint8, full-strength discrete blemish removal
    wrinkle_rgb_u8: np.ndarray  # (H, W, 3) uint8, full-strength wrinkle & dark-circle removal
    imperfection_mask: np.ndarray  # (H, W) float32 [0, 1]
    faces_processed: int


def encode_neutral_gray_u8(gray: np.ndarray) -> np.ndarray:
    """Encode float [0, 1] neutral gray to uint8 with exact 0.5 -> 128 piecewise alignment."""
    g = np.clip(gray.astype(np.float32), 0.0, 1.0)
    below = g * 256.0
    above = 128.0 + (g - 0.5) * 254.0
    u8 = np.where(g <= 0.5, below, above)
    return np.clip(np.round(u8), 0, 255).astype(np.uint8)


def _compute_body_neutral_gray(luma: np.ndarray, skin_valid: np.ndarray) -> np.ndarray:
    """Compute gentle, halo-free mid-frequency neutral-gray dodge & burn for exposed body skin.

    Uses mask-normalized Gaussian convolution strictly inside valid skin pixels so adjacent dark
    hair or bright clothing never bleed across limb boundaries, targets mid-frequency skin blotches
    without flattening natural 3D cylindrical arm shading, soft-saturates large luminance transitions
    via tanh, gates highlights/shadows, and bounds output to [0.42, 0.58] (~107..148 in u8).
    """
    h, w = luma.shape[:2]
    min_dim = float(min(h, w))
    sigma_fine = max(1.4, min_dim * 0.0022)
    sigma_coarse = max(5.5, min_dim * 0.0095)

    luma_f = np.asarray(luma, dtype=np.float32)
    mask_w = np.clip(np.asarray(skin_valid, dtype=np.float32), 0.0, 1.0)

    w_fine = cv2.GaussianBlur(mask_w, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine)
    l_fine = cv2.GaussianBlur(
        luma_f * mask_w, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine
    ) / np.maximum(w_fine, 1e-4)

    w_coarse = cv2.GaussianBlur(mask_w, (0, 0), sigmaX=sigma_coarse, sigmaY=sigma_coarse)
    l_coarse = cv2.GaussianBlur(
        luma_f * mask_w, (0, 0), sigmaX=sigma_coarse, sigmaY=sigma_coarse
    ) / np.maximum(w_coarse, 1e-4)

    interior_conf = np.clip((w_coarse - 0.35) / 0.55, 0.0, 1.0)
    raw_blotch = (l_fine - l_coarse) * interior_conf
    blotch = 0.032 * np.tanh(raw_blotch / 0.032)

    hi_safe = np.clip((0.86 - luma_f) / 0.24, 0.0, 1.0)
    lo_safe = np.clip((luma_f - 0.12) / 0.18, 0.0, 1.0)
    tone_gate = hi_safe * lo_safe

    luma_c = np.clip(luma_f, 0.05, 0.95)
    body_slope = np.maximum(0.30, 2.0 * luma_c * (1.0 - luma_c))
    return np.clip(0.5 + (-0.32 * blotch * tone_gate) / body_slope, 0.42, 0.58).astype(np.float32)


def _gen_diffuse_mask(size: int = INPUT_SIZE, border_ratio: float = 0.08) -> np.ndarray:
    b = max(4, int(round(size * border_ratio)))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, b, dtype=np.float32))
    mask = np.ones((size, size), dtype=np.float32)
    mask[:b, :] *= ramp[:, None]
    mask[-b:, :] *= ramp[::-1, None]
    mask[:, :b] *= ramp[None, :]
    mask[:, -b:] *= ramp[None, ::-1]
    return mask


_DIFFUSE_CACHE: Dict[int, np.ndarray] = {INPUT_SIZE: _gen_diffuse_mask(INPUT_SIZE, 0.08)}


def _get_diffuse_mask(size: int) -> np.ndarray:
    mask = _DIFFUSE_CACHE.get(size)
    if mask is None:
        mask = _gen_diffuse_mask(size, 0.08)
        _DIFFUSE_CACHE[size] = mask
    return mask


def _session_input_size(sess: Any) -> int:
    try:
        shape = sess.get_inputs()[0].shape
        if len(shape) >= 4 and isinstance(shape[-1], int) and shape[-1] >= 128:
            return int(shape[-1])
    except Exception:
        pass
    return INPUT_SIZE


def _compute_square_face_box(
    bbox: List[float], w: int, h: int, expand_ratio: float = 1.55
) -> Optional[Tuple[int, int, int, int]]:
    """Square expanded face ROI (1.55x around face center)."""
    bx, by, bw, bh = bbox
    fw = max(1.0, bw * w)
    fh = max(1.0, bh * h)
    cx = (bx + bw * 0.5) * w
    cy = (by + bh * 0.48) * h
    side = int(round(max(fw, fh) * expand_ratio))
    side = min(side, h, w)
    if side < 32:
        return None
    x1 = int(np.clip(round(cx - side * 0.5), 0, max(0, w - side)))
    y1 = int(np.clip(round(cy - side * 0.5), 0, max(0, h - side)))
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    if (x2 - x1) < 32 or (y2 - y1) < 32:
        return None
    return y1, y2, x1, x2


def _build_protect_and_edit_masks(
    masks: Dict[str, np.ndarray],
    h: int,
    w: int,
    glasses_frame: Optional[np.ndarray] = None,
    glasses_lens: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strict protection mask and editable skin mask (0% on eyes/brows/lips/teeth/hair/frame)."""
    zeros = np.zeros((h, w), dtype=np.float32)
    protect = np.clip(
        masks.get("eyes", zeros) * 1.35
        + masks.get("eyebrows", zeros) * 1.15
        + masks.get("lips", zeros) * 1.25
        + masks.get("teeth", zeros) * 1.40
        + masks.get("hair", zeros) * 0.90
        + (glasses_frame * 1.35 if glasses_frame is not None else 0.0),
        0.0,
        1.0,
    ).astype(np.float32)

    face_skin = masks.get("faceSkin", zeros).astype(np.float32)
    body_skin = masks.get("bodySkin", zeros).astype(np.float32)
    skin_base = np.maximum(face_skin, body_skin * 0.85)
    if glasses_lens is not None:
        skin_base = skin_base * np.clip(1.0 - 0.5 * glasses_lens.astype(np.float32), 0.0, 1.0)
    skin_gate = feather_mask(np.clip(skin_base * 1.10, 0.0, 1.0), 3)
    edit_gate = np.clip(skin_gate * (1.0 - protect), 0.0, 1.0).astype(np.float32)
    return protect, skin_gate, edit_gate


def run_retouchnet_pro(
    rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
    *,
    glasses_frame: Optional[np.ndarray] = None,
    glasses_lens: Optional[np.ndarray] = None,
    source_rgb: Optional[np.ndarray] = None,
    session: Optional[Any] = None,
) -> RetouchNetProResult:
    """Strictly run RetouchNet-Commercial 768px 2-output ONNX (zero fallback)."""
    from app.algorithms.deltas import generate_wrinkle_delta

    h, w = rgb.shape[:2]
    if not faces:
        return RetouchNetProResult(
            neutral_gray_u8=np.full((h, w, 3), 128, dtype=np.uint8),
            blemish_rgb_u8=rgb.copy(),
            wrinkle_rgb_u8=generate_wrinkle_delta(rgb, masks, faces),
            imperfection_mask=np.zeros((h, w), dtype=np.float32),
            faces_processed=0,
        )

    sess = session if session is not None else pro_model_manager.require_session("retouchnet_pro")
    input_name = sess.get_inputs()[0].name
    in_size = _session_input_size(sess)
    diffuse_mask = _get_diffuse_mask(in_size)

    use_hi_src = (
        source_rgb is not None
        and source_rgb.ndim == 3
        and source_rgb.shape[2] == 3
        and (source_rgb.shape[0] > h or source_rgb.shape[1] > w)
    )
    src_h, src_w = source_rgb.shape[:2] if use_hi_src else (h, w)

    _, _, edit_gate_full = _build_protect_and_edit_masks(
        masks, h, w, glasses_frame=glasses_frame, glasses_lens=glasses_lens
    )

    delta_acc = np.zeros((h, w, 3), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    faces_processed = 0

    for face in faces:
        box = _compute_square_face_box(face["bbox"], w, h, expand_ratio=1.55)
        if box is None:
            continue
        top, bottom, left, right = box
        roi_h, roi_w = bottom - top, right - left

        if use_hi_src and source_rgb is not None:
            s_top = int(np.clip(round(top * src_h / h), 0, src_h - 1))
            s_bot = int(np.clip(round(bottom * src_h / h), s_top + 1, src_h))
            s_left = int(np.clip(round(left * src_w / w), 0, src_w - 1))
            s_right = int(np.clip(round(right * src_w / w), s_left + 1, src_w))
            roi_src = source_rgb[s_top:s_bot, s_left:s_right]
        else:
            roi_src = rgb[top:bottom, left:right]

        crop_interp = cv2.INTER_AREA if min(roi_src.shape[:2]) >= in_size else cv2.INTER_CUBIC
        crop_in = cv2.resize(roi_src, (in_size, in_size), interpolation=crop_interp)
        edit_interp = cv2.INTER_AREA if min(roi_h, roi_w) >= in_size else cv2.INTER_LINEAR
        edit_in = cv2.resize(
            edit_gate_full[top:bottom, left:right],
            (in_size, in_size),
            interpolation=edit_interp,
        )
        edit_in = np.clip(edit_in, 0.0, 1.0).astype(np.float32)

        x_rgb = np.transpose(crop_in.astype(np.float32) / 255.0, (2, 0, 1))
        face_rgbm = np.concatenate([x_rgb, edit_in[None, :, :]], axis=0)[None, :, :, :].astype(np.float32)

        try:
            with pro_model_manager.lock_for("retouchnet_pro"):
                outs = sess.run(None, {input_name: face_rgbm})
        except Exception as exc:
            raise StrictModelUnavailableError("retouchnet_pro", f"ONNX inference failed: {exc}") from exc

        if len(outs) != 2:
            raise StrictModelUnavailableError(
                "retouchnet_pro", f"Expected 2 commercial outputs (clean_rgb, delta_rgb), got {len(outs)}"
            )

        stitch_interp = cv2.INTER_AREA if max(roi_w, roi_h) < in_size else cv2.INTER_LINEAR
        w_roi = cv2.resize(diffuse_mask, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        delta_out = np.clip(
            np.transpose(np.asarray(outs[1][0], dtype=np.float32), (1, 2, 0)),
            -0.45,
            0.45,
        )
        delta_roi = cv2.resize(delta_out, (roi_w, roi_h), interpolation=stitch_interp)
        delta_acc[top:bottom, left:right] += delta_roi * w_roi[:, :, None]
        weight_acc[top:bottom, left:right] += w_roi
        faces_processed += 1

    if faces_processed == 0:
        return RetouchNetProResult(
            neutral_gray_u8=np.full((h, w, 3), 128, dtype=np.uint8),
            blemish_rgb_u8=rgb.copy(),
            wrinkle_rgb_u8=generate_wrinkle_delta(rgb, masks, faces),
            imperfection_mask=np.zeros((h, w), dtype=np.float32),
            faces_processed=0,
        )

    denom = np.maximum(weight_acc, 1.0)
    rgb_f = rgb.astype(np.float32) / 255.0
    zeros = np.zeros((h, w), dtype=np.float32)
    wrinkle_zone = np.clip(
        np.maximum.reduce(
            [
                masks.get("undereye", zeros),
                masks.get("nasolabial", zeros),
                masks.get("forehead", zeros),
            ]
        ),
        0.0,
        1.0,
    )
    body_skin = masks.get("bodySkin", zeros)
    outside_face_roi = np.clip(1.0 - np.minimum(weight_acc, 1.0), 0.0, 1.0)
    body_zone = np.clip(body_skin * outside_face_roi, 0.0, 1.0)
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    # Strictly gate stitched BeautyGRPO-distilled commercial delta by edit_gate_full
    delta_full = (delta_acc / denom[:, :, None]) * edit_gate_full[:, :, None]

    # Orthogonal frequency + spatial decomposition so neutralGray + blemish + wrinkle
    # sum cleanly without double-applying when all sliders are active
    sigma_lf = max(12.0, min(h, w) * 0.025)
    delta_lf = cv2.GaussianBlur(delta_full, (0, 0), sigmaX=sigma_lf, sigmaY=sigma_lf)
    luma_lf = (
        0.299 * delta_lf[:, :, 0]
        + 0.587 * delta_lf[:, :, 1]
        + 0.114 * delta_lf[:, :, 2]
    )
    luma_lf_ng = luma_lf * (1.0 - 0.50 * wrinkle_zone)
    luma_c = np.clip(luma, 0.05, 0.95)
    slope = np.maximum(0.16, 2.0 * luma_c * (1.0 - luma_c))
    mg_1ch = np.clip(0.5 + luma_lf_ng / slope, 0.18, 0.82)

    if float(body_zone.max()) > 0.15:
        skin_valid = np.clip(
            np.maximum(body_skin, masks.get("faceSkin", zeros)), 0.0, 1.0
        )
        g_body = _compute_body_neutral_gray(luma, skin_valid)
        mg_1ch = mg_1ch * (1.0 - body_zone) + g_body * body_zone

    mg_gated = 0.5 + (mg_1ch - 0.5) * edit_gate_full
    ng_u8_1ch = encode_neutral_gray_u8(mg_gated)
    neutral_gray_u8 = np.repeat(ng_u8_1ch[:, :, None], 3, axis=2)

    # Residual outside neutralGray luminance dodge & burn
    delta_hf = delta_full - luma_lf_ng[:, :, None]
    imp_full = np.clip((np.max(np.abs(delta_hf), axis=2) - 0.015) / 0.06, 0.0, 1.0).astype(np.float32)
    blem_zone_w = 1.0 - 0.55 * wrinkle_zone * (1.0 - imp_full)
    blemish_f = np.clip(rgb_f + delta_hf * blem_zone_w[:, :, None], 0.0, 1.0)
    blemish_rgb_u8 = np.clip(np.round(blemish_f * 255.0), 0, 255).astype(np.uint8)

    # Wrinkle delta: commercial neural clean delta inside face wrinkle zones + anatomical neck lift outside ROI
    base_wrinkle_f = generate_wrinkle_delta(rgb, masks, faces).astype(np.float32) / 255.0
    if glasses_frame is not None and float(glasses_frame.max()) > 0.02:
        gf3 = np.clip(glasses_frame[:, :, None], 0.0, 1.0)
        base_wrinkle_f = base_wrinkle_f * (1.0 - gf3) + rgb_f * gf3

    face_cov = np.clip(np.minimum(weight_acc, 1.0), 0.0, 1.0)
    neck_w = np.clip(masks.get("neck", zeros) * (1.0 - face_cov * 0.5) * edit_gate_full, 0.0, 1.0)
    wrinkle_f = np.clip(
        rgb_f
        + delta_full * wrinkle_zone[:, :, None]
        + (base_wrinkle_f - rgb_f) * neck_w[:, :, None],
        0.0,
        1.0,
    )
    wrinkle_rgb_u8 = np.clip(np.round(wrinkle_f * 255.0), 0, 255).astype(np.uint8)

    return RetouchNetProResult(
        neutral_gray_u8=neutral_gray_u8,
        blemish_rgb_u8=blemish_rgb_u8,
        wrinkle_rgb_u8=wrinkle_rgb_u8,
        imperfection_mask=imp_full,
        faces_processed=faces_processed,
    )
