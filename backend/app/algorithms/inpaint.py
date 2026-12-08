"""Strict Neural Seamless Object Removal / Inpainting (v2.9.0).

Zero-fallback policy:
  - Small/medium local brush strokes (`mask_span <= 420` or `PIXCAKE_INPAINT_ENGINE=migan`):
    Strictly runs Picsart MI-GAN Pipeline v2 (ICCV 2023, MIT, 27MB ONNX).
  - Wide structural holes (`mask_span > 420` or `PIXCAKE_INPAINT_ENGINE=lama` or cleanBgPlate):
    Strictly runs LaMa Fourier Convolution ONNX (WACV 2022, Apache-2.0).
  - Never falls back to OpenCV Telea / Navier-Stokes or cross-degrades on error.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from app.image_utils import feather_mask
from core.device import DEVICE_INFO
from core.model_manager import StrictModelUnavailableError, model_manager

logger = logging.getLogger("pixcake.inpaint")


def _try_migan_inpaint(rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Strictly run Picsart MI-GAN Pipeline v2 ONNX (ICCV 2023, MIT, 27MB).

    Mask convention: 255 = known pixels, 0 = hole to inpaint.
    """
    sess = model_manager.require_model("migan_inpaint")
    try:
        h, w = rgb.shape[:2]
        img_nchw = np.transpose(np.ascontiguousarray(rgb), (2, 0, 1))[None, :, :, :].astype(np.uint8)
        migan_mask = np.where(mask_bin > 127, 0, 255).astype(np.uint8)[None, None, :, :]

        with model_manager.lock_for("migan_inpaint"):
            out = sess.run(None, {"image": img_nchw, "mask": migan_mask})[0]
        pred = np.transpose(out[0], (1, 2, 0))
        if pred.shape[:2] != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(pred, 0, 255).astype(np.uint8)
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("migan_inpaint", f"ONNX inference failed: {exc}") from exc
    finally:
        model_manager.maybe_release_heavy("migan_inpaint")


def _try_lama_inpaint(rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Strictly run LaMa 512x512 Fourier Convolution ONNX (Apache-2.0)."""
    sess = model_manager.require_model("lama_inpaint")
    try:
        h, w = rgb.shape[:2]
        img_512 = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m_512 = cv2.resize(mask_bin, (512, 512), interpolation=cv2.INTER_NEAREST)
        m_512 = (m_512 > 127).astype(np.float32)

        img_nchw = np.transpose(img_512, (2, 0, 1))[None, :, :, :]
        mask_nchw = m_512[None, None, :, :]

        names = [i.name for i in sess.get_inputs()]
        feed = {names[0]: img_nchw, names[1]: mask_nchw}
        with model_manager.lock_for("lama_inpaint"):
            out = sess.run(None, feed)[0]
        pred = np.squeeze(out)
        if pred.ndim == 3 and pred.shape[0] == 3:
            pred = np.transpose(pred, (1, 2, 0))
        if pred.max() <= 1.5:
            pred = pred * 255.0
        pred = np.clip(pred, 0, 255).astype(np.uint8)
        if pred.shape[:2] != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
        return pred
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("lama_inpaint", f"ONNX inference failed: {exc}") from exc
    finally:
        model_manager.maybe_release_heavy("lama_inpaint")


def run_seamless_inpaint(rgb: np.ndarray, mask_f: np.ndarray) -> np.ndarray:
    """Strictly remove painted regions using MI-GAN v2 (local) or LaMa (wide) with zero CV fallback."""
    h, w = rgb.shape[:2]
    mask_bin = (mask_f > 0.12).astype(np.uint8) * 255
    if np.count_nonzero(mask_bin) == 0:
        return rgb.copy()

    exp_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hole_bin = cv2.dilate(mask_bin, exp_k)

    ys, xs = np.where(hole_bin > 0)
    mask_span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()), 48)
    pad = min(max(64, int(mask_span * 0.85)), max(h, w) // 2)
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    roi_rgb = rgb[y1:y2, x1:x2]
    roi_hole = hole_bin[y1:y2, x1:x2]

    engine = DEVICE_INFO.inpaint_engine
    if engine == "migan" or (engine == "auto" and mask_span <= 420):
        neural_out = _try_migan_inpaint(roi_rgb, roi_hole)
    elif engine == "lama" or engine == "auto":
        neural_out = _try_lama_inpaint(roi_rgb, roi_hole)
    else:
        raise StrictModelUnavailableError(engine, f"Unsupported inpaint engine policy: {engine}")

    filled_f = neural_out.astype(np.float32)
    feather_r = max(3, min(12, int(round(mask_span * 0.04))))
    alpha = feather_mask(roi_hole.astype(np.float32) / 255.0, feather_r)[:, :, None]
    roi_out = roi_rgb.astype(np.float32) * (1.0 - alpha) + filled_f * alpha

    out = rgb.copy()
    out[y1:y2, x1:x2] = np.clip(roi_out, 0, 255).astype(np.uint8)
    return out
