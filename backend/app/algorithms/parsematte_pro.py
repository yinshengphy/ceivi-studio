"""Ceivi-ParseMatte-Pro (Stage 3 v2, ConvNeXt-Tiny 512px FP16 ONNX) Inference & Post-Processing.

Single unified model producing:
  - 11 mutually exclusive semantic classes (`bg`, `faceSkin`, `bodySkin`, `neck`, `hair`,
    `clothes`, `eyes`, `eyebrows`, `lips`, `teeth`, `other`)
  - 2-channel glasses overlap head (`frame`, `lens`) refined via `estimate_glasses_frame_lens`
    so eyeglass frames receive 0% smoothing and transparent lenses receive 50% smoothing
  - Continuous hair-strand alpha matte (`P3M-500-NP SAD = 1.6205`) with 7px interior opacity fill

All math mirrors `training/models/parsematte_losses.py` & `train_stage3.py` 1:1 in pure NumPy/OpenCV.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.image_utils import fast_guided_filter, feather_mask
from core.model_manager import StrictModelUnavailableError
from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.parsematte_pro")

CLASS_NAMES = (
    "bg",
    "faceSkin",
    "bodySkin",
    "neck",
    "hair",
    "clothes",
    "eyes",
    "eyebrows",
    "lips",
    "teeth",
    "other",
)

_SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32) / 4.0
_SOBEL_Y = _SOBEL_X.T.copy()


def estimate_glasses_frame_lens_np(
    rgb_01: np.ndarray,
    glasses_prob: np.ndarray,
    face_skin: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split glasses union mask into opaque rim/frame (0% smooth) and transparent lens (50% smooth).

    Exact NumPy/OpenCV equivalent of `parsematte_losses.py:estimate_glasses_frame_lens`.
    """
    g = np.clip(glasses_prob.astype(np.float32), 0.0, 1.0)
    if float(g.max()) < 0.02:
        zeros = np.zeros_like(g, dtype=np.float32)
        return zeros, zeros

    h, w = g.shape[:2]
    rgb_s = (
        cv2.resize(rgb_01.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if rgb_01.shape[:2] != (h, w)
        else rgb_01.astype(np.float32)
    )
    lum = 0.2126 * rgb_s[:, :, 0] + 0.7152 * rgb_s[:, :, 1] + 0.0722 * rgb_s[:, :, 2]
    gx = cv2.filter2D(lum, cv2.CV_32F, _SOBEL_X, borderType=cv2.BORDER_CONSTANT)
    gy = cv2.filter2D(lum, cv2.CV_32F, _SOBEL_Y, borderType=cv2.BORDER_CONSTANT)
    edge = np.sqrt(gx * gx + gy * gy + 1e-8)

    rim_raw = (edge > 0.12).astype(np.float32) * g
    if face_skin is not None:
        fs = (
            cv2.resize(face_skin.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if face_skin.shape[:2] != (h, w)
            else face_skin.astype(np.float32)
        )
        w_skin = np.maximum(fs * (1.0 - g), 0.0)
        denom = max(float(w_skin.sum()), 1e-3)
        skin_mean = (rgb_s * w_skin[:, :, None]).sum(axis=(0, 1)) / denom
        color_dev = np.abs(rgb_s - skin_mean[None, None, :]).mean(axis=2)
        rim_raw = np.maximum(rim_raw, (color_dev > 0.22).astype(np.float32) * g)

    m_frame = (
        np.clip(
            cv2.dilate(rim_raw, np.ones((5, 5), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0.0),
            0.0,
            1.0,
        )
        * g
    )
    m_lens = np.clip(g * (1.0 - m_frame), 0.0, 1.0)
    return m_frame.astype(np.float32), m_lens.astype(np.float32)


def postprocess_alpha_and_glasses_np(
    rgb_01: np.ndarray,
    probs_512: np.ndarray,
    glasses_512: np.ndarray,
    alpha_512: np.ndarray,
    erode_px: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply Stage 3 v2 interior opacity fill and glasses frame/lens decoupling at 512px.

    Returns:
        (alpha_safe, m_frame, m_lens, effective_face_skin) all float32 [0, 1] of shape (512, 512).
    """
    fg_prob = np.clip(1.0 - probs_512[0], 0.0, 1.0).astype(np.float32)
    k = 2 * int(erode_px) + 1
    interior_fg = cv2.erode(
        fg_prob,
        np.ones((k, k), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=1.0,
    )
    interior_solid = np.clip((interior_fg - 0.5) * 2.0, 0.0, 1.0)
    alpha_safe = np.maximum(np.clip(alpha_512.astype(np.float32), 0.0, 1.0), interior_solid)

    if glasses_512.shape[0] >= 2:
        p_union = np.clip(1.0 - (1.0 - glasses_512[0]) * (1.0 - glasses_512[1]), 0.0, 1.0)
    else:
        p_union = np.clip(glasses_512[0], 0.0, 1.0)

    face_skin = np.clip(probs_512[1], 0.0, 1.0).astype(np.float32)
    m_frame, m_lens = estimate_glasses_frame_lens_np(rgb_01, p_union, face_skin)
    skin_w = np.clip(face_skin * (1.0 - m_frame) * (1.0 - 0.5 * m_lens), 0.0, 1.0).astype(np.float32)
    return alpha_safe.astype(np.float32), m_frame, m_lens, skin_w


def postprocess_parse_promax_np(
    rgb_01: np.ndarray,
    probs_512: np.ndarray,
    glasses_512: np.ndarray,
    erode_px: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Postprocess Phase P2 Parse-Pro-Max (2 outputs: 11-class parsing + native 2ch [frame, lens]).

    Matches `training/models/parse_promax.py:compute_native_skin_weight` 1:1 and snaps foreground
    person contour edges with a lightweight guided filter for clean dual-LUT FG/BG blending.
    """
    fg_prob = np.clip(1.0 - probs_512[0], 0.0, 1.0).astype(np.float32)
    k = 2 * int(erode_px) + 1
    interior_fg = cv2.erode(
        fg_prob,
        np.ones((k, k), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=1.0,
    )
    interior_solid = np.clip((interior_fg - 0.5) * 2.0, 0.0, 1.0)
    person_base = np.maximum(fg_prob, interior_solid)
    person_guided = fast_guided_filter(rgb_01, person_base, radius=4, eps=5e-4, subsample=1)
    fringe = np.clip(4.0 * person_base * (1.0 - person_base), 0.0, 1.0)
    person_safe = np.clip(
        person_base * (1.0 - 0.35 * fringe) + person_guided * (0.35 * fringe),
        0.0,
        1.0,
    ).astype(np.float32)

    m_frame = np.clip(glasses_512[0], 0.0, 1.0).astype(np.float32)
    if glasses_512.shape[0] >= 2:
        m_lens = np.clip(glasses_512[1] * (1.0 - m_frame), 0.0, 1.0).astype(np.float32)
    else:
        m_lens = np.zeros_like(m_frame, dtype=np.float32)

    face_skin = np.clip(probs_512[1], 0.0, 1.0).astype(np.float32)
    skin_w = np.clip(face_skin * (1.0 - m_frame) * (1.0 - 0.5 * m_lens), 0.0, 1.0).astype(np.float32)
    return person_safe, m_frame, m_lens, skin_w


def _resize_map(m: np.ndarray, w: int, h: int) -> np.ndarray:
    if m.shape[:2] == (h, w):
        return np.clip(m, 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(
        np.float32
    )


def _run_parsematte_crop(sess: Any, crop_rgb: np.ndarray, size: int = 512) -> Dict[str, np.ndarray]:
    """Run one 512x512 forward pass of Parse-Pro-Max (2 outputs) or ParseMatte-Pro (3 outputs)."""
    ch, cw = crop_rgb.shape[:2]
    rgb_512 = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_AREA)
    rgb_01 = rgb_512.astype(np.float32) / 255.0
    inp = np.transpose(rgb_01, (2, 0, 1))[None, :, :, :].astype(np.float32)

    input_name = sess.get_inputs()[0].name
    with pro_model_manager.lock_for("parsematte_pro"):
        outs = sess.run(None, {input_name: inp})

    if len(outs) < 2:
        raise StrictModelUnavailableError("parsematte_pro", f"Expected 2 or 3 outputs, got {len(outs)}")

    parsing_raw = np.asarray(outs[0][0], dtype=np.float32)  # (11, 256, 256)
    glasses_raw = np.asarray(outs[1][0], dtype=np.float32)  # (2, 256, 256)

    probs_512 = np.stack(
        [cv2.resize(parsing_raw[c], (size, size), interpolation=cv2.INTER_LINEAR) for c in range(parsing_raw.shape[0])],
        axis=0,
    )
    glasses_512 = np.stack(
        [cv2.resize(glasses_raw[c], (size, size), interpolation=cv2.INTER_LINEAR) for c in range(glasses_raw.shape[0])],
        axis=0,
    )

    if len(outs) >= 3:
        alpha_raw = np.asarray(outs[2][0, 0], dtype=np.float32)  # (512, 512)
        alpha_512 = (
            cv2.resize(alpha_raw, (size, size), interpolation=cv2.INTER_LINEAR)
            if alpha_raw.shape[:2] != (size, size)
            else alpha_raw
        )
        alpha_safe, m_frame, m_lens, skin_w = postprocess_alpha_and_glasses_np(
            rgb_01, probs_512, glasses_512, alpha_512, erode_px=7
        )
    else:
        # Phase P2 Parse-Pro-Max: native 2-channel [frame, lens] glasses, no alpha branch
        alpha_safe, m_frame, m_lens, skin_w = postprocess_parse_promax_np(
            rgb_01, probs_512, glasses_512, erode_px=7
        )

    out: Dict[str, np.ndarray] = {
        "bg": _resize_map(probs_512[0], cw, ch),
        "faceSkinRaw": _resize_map(probs_512[1], cw, ch),
        "faceSkin": _resize_map(skin_w, cw, ch),
        "bodySkin": _resize_map(probs_512[2], cw, ch),
        "neck": _resize_map(probs_512[3], cw, ch),
        "hair": _resize_map(probs_512[4], cw, ch),
        "clothes": _resize_map(probs_512[5], cw, ch),
        "eyes": _resize_map(probs_512[6], cw, ch),
        "eyebrows": _resize_map(probs_512[7], cw, ch),
        "lips": _resize_map(probs_512[8], cw, ch),
        "teeth": _resize_map(probs_512[9], cw, ch),
        "other": _resize_map(probs_512[10], cw, ch),
        "glassesFrame": _resize_map(m_frame, cw, ch),
        "glassesLens": _resize_map(m_lens, cw, ch),
        "alpha": _resize_map(alpha_safe, cw, ch),
        "person": _resize_map(alpha_safe, cw, ch),
    }
    return out


def _make_roi_feather_weight(h: int, w: int, margin_ratio: float = 0.08) -> np.ndarray:
    my = max(2, int(round(h * margin_ratio)))
    mx = max(2, int(round(w * margin_ratio)))
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if my * 2 < h:
        ramp_y = np.linspace(0.0, 1.0, my, dtype=np.float32)
        wy[:my] = ramp_y
        wy[-my:] = ramp_y[::-1]
    if mx * 2 < w:
        ramp_x = np.linspace(0.0, 1.0, mx, dtype=np.float32)
        wx[:mx] = ramp_x
        wx[-mx:] = ramp_x[::-1]
    return wy[:, None] * wx[None, :]


def run_parsematte_full(rgb: np.ndarray, session: Optional[Any] = None) -> Dict[str, np.ndarray]:
    """Run full-frame Stage 3 v2 ParseMatte-Pro (parsing + glasses + hair alpha)."""
    sess = session if session is not None else pro_model_manager.require_session("parsematte_pro")
    try:
        return _run_parsematte_crop(sess, rgb, size=512)
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("parsematte_pro", f"ONNX inference failed: {exc}") from exc


def refine_parsematte_small_faces(
    rgb: np.ndarray,
    full_out: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
    *,
    small_face_thresh: float = 0.35,
    max_faces: int = 6,
    session: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """Refine small-face facial features & glasses via 2.15x ROI re-query (Handoff v2.2 §5.2)."""
    if not faces:
        return full_out

    small_faces = [f for f in faces[:max_faces] if float(f["bbox"][3]) < small_face_thresh]
    if not small_faces:
        return full_out

    sess = session if session is not None else pro_model_manager.require_session("parsematte_pro")
    h, w = rgb.shape[:2]
    refined = {k: v.copy() for k, v in full_out.items()}
    face_keys = ("faceSkin", "faceSkinRaw", "eyes", "eyebrows", "lips", "teeth", "other", "glassesFrame", "glassesLens")

    for face in small_faces:
        bx, by, bw, bh = face["bbox"]
        cx = (bx + bw * 0.5) * w
        cy = (by + bh * 0.48) * h
        side = max(bw * w, bh * h) * 2.15
        half = max(64.0, side * 0.5)

        x1 = max(0, int(round(cx - half)))
        y1 = max(0, int(round(cy - half * 1.05)))
        x2 = min(w, int(round(cx + half)))
        y2 = min(h, int(round(cy + half * 1.15)))
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            continue

        roi_out = _run_parsematte_crop(sess, rgb[y1:y2, x1:x2], size=512)
        rh, rw = y2 - y1, x2 - x1
        weight = _make_roi_feather_weight(rh, rw, margin_ratio=0.08)
        if x1 == 0:
            weight[:, : max(2, int(round(rw * 0.08)))] = 1.0
        if x2 == w:
            weight[:, -max(2, int(round(rw * 0.08))) :] = 1.0
        if y1 == 0:
            weight[: max(2, int(round(rh * 0.08))), :] = 1.0
        if y2 == h:
            weight[-max(2, int(round(rh * 0.08))) :, :] = 1.0

        for k in face_keys:
            refined[k][y1:y2, x1:x2] = np.clip(
                refined[k][y1:y2, x1:x2] * (1.0 - weight) + roi_out[k] * weight,
                0.0,
                1.0,
            )

    return refined


def build_face_box_gate(faces: List[Dict[str, Any]], w: int, h: int, expand: float = 1.45) -> np.ndarray:
    """Soft union of expanded detected face boxes to block mid-shot light-clothing leakage into faceSkin."""
    gate = np.zeros((h, w), dtype=np.float32)
    for face in faces:
        bx, by, bw, bh = face["bbox"]
        cx = (bx + bw * 0.5) * w
        cy = (by + bh * 0.48) * h
        rx = max(16.0, bw * w * 0.5 * expand)
        ry = max(16.0, bh * h * 0.5 * expand)
        x1 = max(0, int(round(cx - rx)))
        y1 = max(0, int(round(cy - ry)))
        x2 = min(w, int(round(cx + rx)))
        y2 = min(h, int(round(cy + ry)))
        if x2 > x1 and y2 > y1:
            gate[y1:y2, x1:x2] = 1.0
    if float(gate.max()) <= 0.0:
        return np.ones((h, w), dtype=np.float32)
    return feather_mask(gate, max(6, int(round(min(h, w) * 0.015))))


def run_parsematte_alpha(rgb: np.ndarray, session: Optional[Any] = None) -> np.ndarray:
    """Run Stage 3 v2 ParseMatte-Pro for /api/matting -> float32 [0, 1] hair-strand alpha matte."""
    out = run_parsematte_full(rgb, session=session)
    return np.clip(out["alpha"], 0.0, 1.0).astype(np.float32)


def run_parsematte_zones(rgb: np.ndarray, session: Optional[Any] = None) -> np.ndarray:
    """Run Parse-Pro-Max and pack a normalized 3-zone mask `(3, H, W)` `[skin, cloth, bg]` for ColorNet v5/v4.

    Unified with ColorNet v5 training (`zones_unified.py`) and frontend PASS4 shader (`shaders.ts`):
    eyes/eyebrows/lips/teeth stay inside the skin zone so facial features never bleed into cloth LUT.
    """
    out = run_parsematte_full(rgb, session=session)
    person = np.clip(out.get("person", out.get("alpha", 1.0 - out["bg"])), 0.0, 1.0).astype(np.float32)
    skin = np.clip(
        out.get("faceSkinRaw", out["faceSkin"])
        + out["bodySkin"]
        + out["neck"]
        + out.get("eyes", 0.0)
        + out.get("eyebrows", 0.0)
        + out.get("lips", 0.0)
        + out.get("teeth", 0.0),
        0.0,
        1.0,
    ).astype(np.float32)
    cloth = np.clip(person - skin, 0.0, 1.0).astype(np.float32)
    bg = np.clip(1.0 - np.maximum(person, skin), 0.0, 1.0).astype(np.float32)
    total = np.maximum(skin + cloth + bg, 1e-6)
    return np.stack([skin / total, cloth / total, bg / total], axis=0).astype(np.float32)

