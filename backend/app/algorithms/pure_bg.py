"""Studio Pure-Background Cleanup (footprints, dust, smudges, backdrop paper creases).

Extracts the smooth low-frequency illumination field strictly outside the person mask
using normalized convolution (so foreground colors never bleed into the backdrop),
removes localized dirt spots/creases, and preserves natural studio lighting falloff.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from app.algorithms.portrait import segment_selfie_multiclass
from app.image_utils import feather_mask


def run_pure_bg_clean(
    rgb: np.ndarray,
    person_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return full-strength pure-background cleaned RGB uint8 image."""
    h, w = rgb.shape[:2]
    if person_mask is None:
        seg = segment_selfie_multiclass(rgb)
        person_f = seg["person"]
    else:
        person_f = np.clip(person_mask.astype(np.float32), 0.0, 1.0)
        if person_f.shape[:2] != (h, w):
            person_f = cv2.resize(person_f, (w, h), interpolation=cv2.INTER_LINEAR)

    bg_raw = np.clip(1.0 - person_f, 0.0, 1.0)
    if bg_raw.max() < 0.05:
        return rgb.copy()

    # Keep a safety buffer away from person boundary when sampling clean backdrop light field
    long_edge = max(h, w)
    buf_px = max(5, int(round(long_edge * 0.01)))
    sure_bg = cv2.erode(
        (bg_raw > 0.75).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buf_px + 1, 2 * buf_px + 1)),
    ).astype(np.float32)

    if np.count_nonzero(sure_bg > 0.5) < 128:
        sure_bg = (bg_raw > 0.35).astype(np.float32)

    img_f = rgb.astype(np.float32)

    # Step 1: Detect localized dirt/dust/footprints inside background via median residual
    k_med = max(9, int(round(long_edge * 0.018)) | 1)
    k_med = min(k_med, 31)
    med_rgb = cv2.medianBlur(rgb, k_med).astype(np.float32)
    diff = np.linalg.norm(img_f - med_rgb, axis=2)

    bg_vals = diff[sure_bg > 0.5]
    dirt_thr = max(8.0, float(np.percentile(bg_vals, 85)) * 1.45) if bg_vals.size > 32 else 14.0
    dirt_mask = ((diff > dirt_thr) & (sure_bg > 0.5)).astype(np.uint8) * 255

    # Exclude dirt pixels from clean light-field estimation so dark footprints don't stain field
    clean_sample_w = sure_bg * (dirt_mask == 0).astype(np.float32)
    if np.sum(clean_sample_w) < 64:
        clean_sample_w = sure_bg

    # Step 2: Estimate smooth studio backdrop illumination field via normalized Gaussian convolution
    # Downscale for ultra-fast large-radius smooth field estimation (preserves vignette/halo!)
    s_w = max(48, w // 4)
    s_h = max(48, h // 4)
    img_small = cv2.resize(img_f, (s_w, s_h), interpolation=cv2.INTER_AREA)
    w_small = cv2.resize(clean_sample_w, (s_w, s_h), interpolation=cv2.INTER_AREA)

    sigma_field = max(7.0, max(s_w, s_h) * 0.085)
    num = cv2.GaussianBlur(img_small * w_small[:, :, None], (0, 0), sigma_field)
    den = cv2.GaussianBlur(w_small, (0, 0), sigma_field)[:, :, None]

    # Fallback global median color where weight density is tiny (e.g. behind person)
    bg_median_color = np.median(img_f[sure_bg > 0.5], axis=0) if np.count_nonzero(sure_bg > 0.5) > 16 else np.array([180.0, 180.0, 180.0])
    field_small = np.where(den > 1e-4, num / np.maximum(den, 1e-4), bg_median_color[None, None, :])
    field_full = cv2.resize(field_small, (w, h), interpolation=cv2.INTER_CUBIC)

    # Step 3: Blend gently with ultra-fine matte backdrop grain so it looks like real seamless paper
    rng = np.random.default_rng(seed=108)
    matte_grain = rng.normal(0.0, 0.9, size=(h, w, 1)).astype(np.float32)
    clean_bg = np.clip(field_full + matte_grain, 0.0, 255.0)

    # Also apply stronger smoothing directly on detected dirt/footprint spots, while preserving
    # subtle macro-gradient (88% clean field + 12% median-cleaned original) for natural studio feel
    dirt_soft = feather_mask(dirt_mask.astype(np.float32) / 255.0, 5)
    bg_cleaned = np.where(
        dirt_soft[:, :, None] > 0.05,
        clean_bg * (0.85 + 0.15 * dirt_soft[:, :, None]) + med_rgb * (0.15 * (1.0 - dirt_soft[:, :, None])),
        clean_bg * 0.88 + med_rgb * 0.12,
    )

    # Composite cleanly outside person using feathered background mask (keeps person 100% sharp)
    bg_blend = feather_mask(np.clip((bg_raw - 0.08) / 0.88, 0.0, 1.0), 2)[:, :, None]
    out = img_f * (1.0 - bg_blend) + bg_cleaned * bg_blend
    return np.clip(out, 0, 255).astype(np.uint8)
