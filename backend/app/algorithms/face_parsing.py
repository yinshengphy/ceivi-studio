"""Strict EasyPortrait FPN-ResNet50 512x512 Neural Face Parsing (WACV 2024, Apache-2.0).

Zero-fallback policy:
  - Always runs EasyPortrait 512x512 (8 portrait classes: background, skin, left brow,
    right brow, left eye, right eye, lips, teeth) via require_model().
  - Raises StrictModelUnavailableError if weights are absent or inference fails.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import cv2
import numpy as np

from core.model_manager import StrictModelUnavailableError, model_manager

logger = logging.getLogger("pixcake.face_parsing")

# Official EasyPortrait BGR normalization constants from sadzip/EasyPortrait-ONNX manifest.json
_EP_MEAN_BGR = np.array([143.55267075, 132.96705975, 126.94924335], dtype=np.float32)
_EP_STD_BGR = np.array([60.2625333, 60.32740275, 59.30988645], dtype=np.float32)


def _softmax_probs(logits: np.ndarray) -> np.ndarray:
    """Numerically stable channel-wise softmax over logits of shape (C, H, W)."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / (np.sum(exps, axis=0, keepdims=True) + 1e-8)


def _run_easyportrait_crop(sess: Any, crop_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Run EasyPortrait 512x512 on an RGB crop -> dict of float32 [0,1] probability maps at crop size."""
    ch, cw = crop_rgb.shape[:2]
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    bgr_512 = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    inp = np.transpose((bgr_512 - _EP_MEAN_BGR) / _EP_STD_BGR, (2, 0, 1))[None, :, :, :].astype(
        np.float32
    )

    input_name = sess.get_inputs()[0].name
    with model_manager.lock_for("easyportrait_face_parsing"):
        logits = sess.run(None, {input_name: inp})[0][0]  # (8, 512, 512)

    if logits.ndim != 3 or logits.shape[0] < 8:
        raise StrictModelUnavailableError(
            "easyportrait_face_parsing",
            f"Unexpected output logits shape {logits.shape}",
        )

    probs = _softmax_probs(logits.astype(np.float32))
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
) -> Dict[str, np.ndarray]:
    """Strictly run EasyPortrait 512x512 face parsing across all detected faces (zero fallback)."""
    sess = model_manager.require_model("easyportrait_face_parsing")

    h, w = rgb.shape[:2]
    out_skin = np.zeros((h, w), dtype=np.float32)
    out_brows = np.zeros((h, w), dtype=np.float32)
    out_eyes = np.zeros((h, w), dtype=np.float32)
    out_lips = np.zeros((h, w), dtype=np.float32)
    out_teeth = np.zeros((h, w), dtype=np.float32)

    try:
        if not faces or (len(faces) == 1 and faces[0]["bbox"][3] >= 0.42):
            return _run_easyportrait_crop(sess, rgb)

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

            parsed = _run_easyportrait_crop(sess, rgb[y1:y2, x1:x2])
            any_ok = True
            rh, rw = y2 - y1, x2 - x1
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
            return _run_easyportrait_crop(sess, rgb)

        return {
            "skin": np.clip(out_skin, 0.0, 1.0),
            "eyebrows": np.clip(out_brows, 0.0, 1.0),
            "eyes": np.clip(out_eyes, 0.0, 1.0),
            "lips": np.clip(out_lips, 0.0, 1.0),
            "teeth": np.clip(out_teeth, 0.0, 1.0),
        }
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("easyportrait_face_parsing", f"ONNX inference failed: {exc}") from exc
    finally:
        model_manager.maybe_release_heavy("easyportrait_face_parsing")
