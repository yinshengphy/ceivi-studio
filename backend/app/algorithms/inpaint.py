"""Multi-scale Seamless Object Removal / Inpainting (v2.8.0).

Execution path (100% commercial-safe MIT / Apache-2.0):
1. Picsart MI-GAN Pipeline v2 (ICCV 2023, MIT, 27MB ONNX) — Ultra-fast, low-VRAM
   (~220MB) neural inpainting for sharp local brush strokes, blemishes, and clutter.
2. LaMa Fourier Convolution ONNX (WACV 2022, Apache-2.0, 198MB) — Structural large-mask
   inpainting for full-person background plates and wide architectural removals.
3. Fast high-quality OpenCV fallback (always available): Multi-scale pyramid Telea +
   Navier-Stokes dual inpainting + boundary ring high-frequency texture synthesis.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from app.image_utils import feather_mask
from core.device import DEVICE_INFO
from core.model_manager import model_manager

logger = logging.getLogger("pixcake.inpaint")


def _try_migan_inpaint(rgb: np.ndarray, mask_bin: np.ndarray) -> Optional[np.ndarray]:
    """Run Picsart MI-GAN Pipeline v2 ONNX (ICCV 2023, MIT, 27MB).

    Note on MI-GAN mask convention: 255 = known pixels, 0 = hole to inpaint.
    """
    sess = model_manager.get_model("migan_inpaint")
    if sess is None:
        return None
    try:
        h, w = rgb.shape[:2]
        # MI-GAN ONNX pipeline accepts arbitrary uint8 NCHW RGB & inverted mask (255=known, 0=hole)
        img_nchw = np.transpose(np.ascontiguousarray(rgb), (2, 0, 1))[None, :, :, :].astype(np.uint8)
        migan_mask = np.where(mask_bin > 127, 0, 255).astype(np.uint8)[None, None, :, :]

        with model_manager.lock_for("migan_inpaint"):
            out = sess.run(None, {"image": img_nchw, "mask": migan_mask})[0]
        pred = np.transpose(out[0], (1, 2, 0))
        if pred.shape[:2] != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(pred, 0, 255).astype(np.uint8)
    except Exception as exc:
        logger.warning("MI-GAN ONNX inpaint failed (%s); falling back.", exc)
        return None
    finally:
        model_manager.maybe_release_heavy("migan_inpaint")


def _try_lama_inpaint(rgb: np.ndarray, mask_bin: np.ndarray) -> Optional[np.ndarray]:
    """Run LaMa ONNX model on 512x512 ROI if weight is available."""
    sess = model_manager.get_model("lama_inpaint")
    if sess is None:
        return None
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
    except Exception as exc:
        logger.warning("LaMa ONNX inpaint failed (%s); falling back.", exc)
        return None
    finally:
        model_manager.maybe_release_heavy("lama_inpaint")


def _synthesize_boundary_texture(
    orig_f: np.ndarray,
    filled_f: np.ndarray,
    hole_bin: np.ndarray,
) -> np.ndarray:
    """Transfer zero-mean local high-frequency texture from boundary ring into filled interior."""
    h, w, _ = orig_f.shape
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    outer = cv2.dilate(hole_bin, ring_kernel)
    ring = (outer > 0) & (hole_bin == 0)
    if np.count_nonzero(ring) < 64:
        return filled_f

    orig_low = cv2.GaussianBlur(orig_f, (9, 9), 0)
    orig_hf = orig_f - orig_low

    ring_hf = orig_hf[ring]
    hf_std = np.std(ring_hf, axis=0)
    hf_std = np.clip(hf_std, 0.4, 9.0)

    rng = np.random.default_rng(seed=int(np.sum(hole_bin > 0)) % (2**31 - 1))
    white = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    corr_fine = cv2.GaussianBlur(white, (3, 3), 0.7)
    corr_mid = cv2.GaussianBlur(white, (7, 7), 1.6)
    synth_hf = 0.65 * corr_fine + 0.35 * corr_mid
    cur_std = np.maximum(np.std(synth_hf, axis=(0, 1)), 1e-4)
    synth_hf = synth_hf * (hf_std / cur_std) * 0.55

    dist = cv2.distanceTransform((hole_bin > 0).astype(np.uint8), cv2.DIST_L2, 5)
    interior_w = np.clip(dist / 10.0, 0.0, 1.0)[:, :, None]
    return np.clip(filled_f + synth_hf * interior_w, 0.0, 255.0)


def run_seamless_inpaint(rgb: np.ndarray, mask_f: np.ndarray) -> np.ndarray:
    """Remove painted regions smoothly using MI-GAN / LaMa ONNX with multi-scale CV fallback."""
    h, w = rgb.shape[:2]
    mask_bin = (mask_f > 0.12).astype(np.uint8) * 255
    if np.count_nonzero(mask_bin) == 0:
        return rgb.copy()

    # Slightly expand brush stroke by 3px to cover faint anti-aliased edge remnants
    exp_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hole_bin = cv2.dilate(mask_bin, exp_k)

    # Work on generous bounding ROI around the painted mask for maximum speed & accuracy
    ys, xs = np.where(hole_bin > 0)
    mask_span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()), 48)
    pad = min(max(64, int(mask_span * 0.85)), max(h, w) // 2)
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    roi_rgb = rgb[y1:y2, x1:x2]
    roi_hole = hole_bin[y1:y2, x1:x2]
    rh, rw = roi_rgb.shape[:2]

    # Select best neural inpainting order based on PIXCAKE_INPAINT_ENGINE & mask size
    engine = DEVICE_INFO.inpaint_engine
    neural_out: Optional[np.ndarray] = None
    if engine == "migan":
        neural_out = _try_migan_inpaint(roi_rgb, roi_hole)
        if neural_out is None:
            neural_out = _try_lama_inpaint(roi_rgb, roi_hole)
    elif engine == "lama":
        neural_out = _try_lama_inpaint(roi_rgb, roi_hole)
        if neural_out is None:
            neural_out = _try_migan_inpaint(roi_rgb, roi_hole)
    else:
        # auto: MI-GAN excels on sharp local/medium brush strokes (~27MB, 5-10x faster);
        # LaMa excels on wide architectural/full-body removals.
        if mask_span <= 420:
            neural_out = _try_migan_inpaint(roi_rgb, roi_hole)
            if neural_out is None:
                neural_out = _try_lama_inpaint(roi_rgb, roi_hole)
        else:
            neural_out = _try_lama_inpaint(roi_rgb, roi_hole)
            if neural_out is None:
                neural_out = _try_migan_inpaint(roi_rgb, roi_hole)

    if neural_out is not None:
        filled_f = neural_out.astype(np.float32)
    else:
        # 2-scale pyramid inpaint: coarse global structure + full-ROI Telea/NS blend
        roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
        long_roi = max(rh, rw)

        if long_roi > 320:
            scale = 320.0 / float(long_roi)
            cw = max(32, int(round(rw * scale)))
            ch = max(32, int(round(rh * scale)))
            small_bgr = cv2.resize(roi_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
            small_hole = (
                cv2.resize(roi_hole, (cw, ch), interpolation=cv2.INTER_NEAREST) > 64
            ).astype(np.uint8) * 255
            coarse_telea = cv2.inpaint(small_bgr, small_hole, 7, cv2.INPAINT_TELEA)
            coarse_ns = cv2.inpaint(small_bgr, small_hole, 7, cv2.INPAINT_NS)
            coarse_blend = 0.58 * coarse_telea.astype(np.float32) + 0.42 * coarse_ns.astype(np.float32)
            coarse_up = cv2.resize(coarse_blend, (rw, rh), interpolation=cv2.INTER_CUBIC)
        else:
            coarse_up = None

        rad = int(np.clip(mask_span * 0.06, 4, 14))
        fine_telea = cv2.inpaint(roi_bgr, roi_hole, rad, cv2.INPAINT_TELEA).astype(np.float32)
        fine_ns = cv2.inpaint(roi_bgr, roi_hole, rad, cv2.INPAINT_NS).astype(np.float32)
        fine_blend = 0.60 * fine_telea + 0.40 * fine_ns

        if coarse_up is not None:
            dist = cv2.distanceTransform((roi_hole > 0).astype(np.uint8), cv2.DIST_L2, 5)
            deep_w = np.clip((dist - 8.0) / 28.0, 0.0, 0.65)[:, :, None]
            merged_bgr = fine_blend * (1.0 - deep_w) + coarse_up * deep_w
        else:
            merged_bgr = fine_blend

        filled_f = cv2.cvtColor(np.clip(merged_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(
            np.float32
        )
        filled_f = _synthesize_boundary_texture(roi_rgb.astype(np.float32), filled_f, roi_hole)

    # Smooth feathered blending strictly inside expanded mask
    feather_r = max(3, min(12, int(round(mask_span * 0.04))))
    alpha = feather_mask(roi_hole.astype(np.float32) / 255.0, feather_r)[:, :, None]
    roi_out = roi_rgb.astype(np.float32) * (1.0 - alpha) + filled_f * alpha

    out = rgb.copy()
    out[y1:y2, x1:x2] = np.clip(roi_out, 0, 255).astype(np.uint8)
    return out
