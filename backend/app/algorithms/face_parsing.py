"""EasyPortrait FPN-ResNet50 512x512 Neural Face Parsing (WACV 2024, Apache-2.0).

Upgrades coarse 256x256 MediaPipe face-skin segmentation with pixel-exact 512x512
soft-probability masks across 8 portrait retouching classes:
  0: background
  1: skin
  2: left brow
  3: right brow
  4: left eye
  5: right eye
  6: lips
  7: teeth

For multi-person and full-body photos, runs on generously padded square ROIs around
each detected face (capped at 6 faces) so even distant faces receive full 512x512
parsing resolution with smooth feathered stitching.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from core.device import DEVICE_INFO
from core.model_manager import model_manager

logger = logging.getLogger("pixcake.face_parsing")

# Official EasyPortrait BGR normalization constants from sadzip/EasyPortrait-ONNX manifest.json
_EP_MEAN_BGR = np.array([143.55267075, 132.96705975, 126.94924335], dtype=np.float32)
_EP_STD_BGR = np.array([60.2625333, 60.32740275, 59.30988645], dtype=np.float32)


def _softmax_probs(logits: np.ndarray) -> np.ndarray:
    """Numerically stable channel-wise softmax over logits of shape (C, H, W)."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / (np.sum(exps, axis=0, keepdims=True) + 1e-8)


def _run_easyportrait_crop(sess: Any, crop_rgb: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    """Run EasyPortrait 512x512 on an RGB crop -> dict of float32 [0,1] probability maps at crop size."""
    ch, cw = crop_rgb.shape[:2]
    if ch < 16 or cw < 16:
        return None

    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    bgr_512 = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    inp = np.transpose((bgr_512 - _EP_MEAN_BGR) / _EP_STD_BGR, (2, 0, 1))[None, :, :, :].astype(
        np.float32
    )

    input_name = sess.get_inputs()[0].name
    with model_manager.lock_for("easyportrait_face_parsing"):
        logits = sess.run(None, {input_name: inp})[0][0]  # (8, 512, 512)

    if logits.ndim != 3 or logits.shape[0] < 8:
        return None

    probs = _softmax_probs(logits.astype(np.float32))  # (8, 512, 512)
    skin_512 = probs[1]
    brows_512 = np.clip(probs[2] + probs[3], 0.0, 1.0)
    eyes_512 = np.clip(probs[4] + probs[5], 0.0, 1.0)
    lips_512 = probs[6]
    teeth_512 = probs[7]

    def _resize(m: np.ndarray) -> np.ndarray:
        if m.shape[:2] == (ch, cw):
            return m.astype(np.float32)
        return np.clip(cv2.resize(m, (cw, ch), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(
            np.float32
        )

    return {
        "skin": _resize(skin_512),
        "eyebrows": _resize(brows_512),
        "eyes": _resize(eyes_512),
        "lips": _resize(lips_512),
        "teeth": _resize(teeth_512),
    }


def _make_roi_feather_weight(h: int, w: int, margin_ratio: float = 0.08) -> np.ndarray:
    """Smooth 1.0 interior weight tapering cleanly to 0.0 at ROI borders."""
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


def run_easyportrait_face_parsing(
    rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    max_faces: int = 6,
) -> Optional[Dict[str, np.ndarray]]:
    """Run EasyPortrait 512x512 face parsing across all detected faces (or full image if 0 faces).

    Returns float32 [0, 1] masks at (H, W): skin, eyebrows, eyes, lips, teeth; or None if unavailable.
    """
    if DEVICE_INFO.face_parsing_engine != "easyportrait":
        return None

    sess = model_manager.get_model("easyportrait_face_parsing")
    if sess is None:
        return None

    h, w = rgb.shape[:2]
    out_skin = np.zeros((h, w), dtype=np.float32)
    out_brows = np.zeros((h, w), dtype=np.float32)
    out_eyes = np.zeros((h, w), dtype=np.float32)
    out_lips = np.zeros((h, w), dtype=np.float32)
    out_teeth = np.zeros((h, w), dtype=np.float32)

    try:
        if not faces:
            parsed = _run_easyportrait_crop(sess, rgb)
            return parsed

        # If there is a single large close-up face (>42% of frame height), run full-frame directly
        # so neck/shoulders/forehead never get clipped by a tight crop.
        if len(faces) == 1 and faces[0]["bbox"][3] >= 0.42:
            parsed = _run_easyportrait_crop(sess, rgb)
            if parsed is not None:
                return parsed

        any_ok = False
        for face in faces[:max_faces]:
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

            crop = rgb[y1:y2, x1:x2]
            parsed = _run_easyportrait_crop(sess, crop)
            if parsed is None:
                continue

            any_ok = True
            rh, rw = y2 - y1, x2 - x1
            # Keep full weight on edges that touch the image border
            weight = _make_roi_feather_weight(rh, rw, margin_ratio=0.07)
            if x1 == 0:
                weight[:, : max(2, int(round(rw * 0.07)))] = 1.0
            if x2 == w:
                weight[:, -max(2, int(round(rw * 0.07))) :] = 1.0
            if y1 == 0:
                weight[: max(2, int(round(rh * 0.07))), :] = 1.0
            if y2 == h:
                weight[-max(2, int(round(rh * 0.07))) :, :] = 1.0

            out_skin[y1:y2, x1:x2] = np.maximum(out_skin[y1:y2, x1:x2], parsed["skin"] * weight)
            out_brows[y1:y2, x1:x2] = np.maximum(out_brows[y1:y2, x1:x2], parsed["eyebrows"] * weight)
            out_eyes[y1:y2, x1:x2] = np.maximum(out_eyes[y1:y2, x1:x2], parsed["eyes"] * weight)
            out_lips[y1:y2, x1:x2] = np.maximum(out_lips[y1:y2, x1:x2], parsed["lips"] * weight)
            out_teeth[y1:y2, x1:x2] = np.maximum(out_teeth[y1:y2, x1:x2], parsed["teeth"] * weight)

        if not any_ok:
            return None

        return {
            "skin": np.clip(out_skin, 0.0, 1.0),
            "eyebrows": np.clip(out_brows, 0.0, 1.0),
            "eyes": np.clip(out_eyes, 0.0, 1.0),
            "lips": np.clip(out_lips, 0.0, 1.0),
            "teeth": np.clip(out_teeth, 0.0, 1.0),
        }
    except Exception as exc:
        logger.warning("EasyPortrait 512px face parsing failed (%s); falling back to MediaPipe.", exc)
        return None
    finally:
        model_manager.maybe_release_heavy("easyportrait_face_parsing")
