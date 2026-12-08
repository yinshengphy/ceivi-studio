"""AI Auto Color Engine (Gray-World + White-Patch WB & perceptual CIE L*a*b* tonal balance)."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


def _rgb_to_lab_f32(rgb_01: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] array (..., 3) to perceptual CIE L*a*b*."""
    orig_shape = rgb_01.shape
    flat = rgb_01.reshape(-1, 1, 3).astype(np.float32)
    # OpenCV cvtColor on float32 RGB expects [0, 1] and outputs L in [0, 100], a,b in [-127, 127]
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
    return lab.reshape(orig_shape)


def compute_auto_color(rgb: np.ndarray) -> Dict[str, float]:
    """Analyze white balance bias (Gray-World + White-Patch) and luminance percentiles
    to recommend balanced commercial retouching sliders directly written to frontend controls.
    """
    h, w = rgb.shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    small = cv2.resize(
        rgb, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    rgb_f = small.astype(np.float32) / 255.0
    lab = _rgb_to_lab_f32(rgb_f)
    L = lab[:, :, 0]  # 0..100
    A = lab[:, :, 1]  # -127..127 (green..magenta)
    B = lab[:, :, 2]  # -127..127 (blue..yellow)

    # 1) White Balance via Gray-World + Neutral Midtone/Highlight White-Patch
    # Focus on low-chroma pixels (neutral grays/whites) to avoid skin biasing WB too cold
    chroma = np.hypot(A, B)
    neutral_mask = (L > 18.0) & (L < 93.0) & (chroma < np.percentile(chroma, 55))
    if np.count_nonzero(neutral_mask) > 64:
        neutral_a = float(np.median(A[neutral_mask]))
        neutral_b = float(np.median(B[neutral_mask]))
    else:
        neutral_a = float(np.mean(A))
        neutral_b = float(np.mean(B))

    # Also sample top bright highlights (white patch)
    hi_mask = L >= np.percentile(L, 92)
    hi_a = float(np.median(A[hi_mask])) if np.count_nonzero(hi_mask) > 16 else neutral_a
    hi_b = float(np.median(B[hi_mask])) if np.count_nonzero(hi_mask) > 16 else neutral_b

    # Weighted cast estimate (neutral midtones 65%, white patch 35%)
    cast_a = 0.65 * neutral_a + 0.35 * hi_a
    cast_b = 0.65 * neutral_b + 0.35 * hi_b

    # Counteract color cast conservatively (portrait-friendly warm bias target b* ~= +2.5)
    temp = float(np.clip(-(cast_b - 2.2) * 1.9, -45.0, 45.0))
    tint = float(np.clip(-(cast_a - 0.8) * 1.7, -35.0, 35.0))

    # 2) Dynamic range & exposure from luminance percentiles
    p2, p10, p25, p50, p75, p90, p98 = np.percentile(L, [2, 10, 25, 50, 75, 90, 98])

    # Target commercial portrait midtone L* ~= 56..60
    target_mid = 57.5
    exposure = float(np.clip((target_mid - p50) / 34.0, -1.2, 1.2))

    # Predict post-exposure dynamic range
    l_shift = exposure * 22.0
    p2_s = p2 + l_shift
    p25_s = p25 + l_shift
    p75_s = p75 + l_shift
    p98_s = p98 + l_shift

    # Contrast: target interquartile range ~36..44
    iqr = float(p75_s - p25_s)
    contrast = float(np.clip((39.0 - iqr) * 0.85, -28.0, 34.0))

    # Highlights recovery if brights approach clipping, or gentle lift if dull
    if p98_s > 92.0:
        highlights = float(np.clip(-(p98_s - 90.0) * 3.8, -55.0, 0.0))
    else:
        highlights = float(np.clip((88.0 - p98_s) * 0.9, -15.0, 25.0))

    # Shadows lift if darks are crushed
    if p10 + l_shift < 22.0:
        shadows = float(np.clip((24.0 - (p10 + l_shift)) * 2.2, 0.0, 52.0))
    else:
        shadows = float(np.clip((24.0 - (p10 + l_shift)) * 0.8, -20.0, 20.0))

    # Whites & Blacks endpoint stretching
    whites = float(np.clip((94.0 - p98_s) * 1.15, -35.0, 35.0))
    blacks = float(np.clip((8.0 - p2_s) * 1.35, -30.0, 30.0))

    # Ensure auto-color always makes a meaningful, tasteful adjustment (even on already-balanced photos)
    if (
        abs(temp) < 1.5
        and abs(exposure) < 0.05
        and abs(contrast) < 2.0
        and abs(shadows) < 2.0
    ):
        contrast = round(float(contrast + 8.0), 1)
        shadows = round(float(shadows + 10.0), 1)
        highlights = round(float(highlights - 8.0), 1)

    return {
        "temp": round(temp, 1),
        "tint": round(tint, 1),
        "exposure": round(exposure, 2),
        "contrast": round(contrast, 1),
        "highlights": round(highlights, 1),
        "shadows": round(shadows, 1),
        "whites": round(whites, 1),
        "blacks": round(blacks, 1),
    }
