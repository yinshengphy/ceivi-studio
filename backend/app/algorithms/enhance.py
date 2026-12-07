"""AI Edge-Preserving Denoise & Multi-Scale Local Clarity Enhancement."""

from __future__ import annotations

import cv2
import numpy as np

from app.image_utils import fast_guided_filter


def run_ai_enhance(rgb: np.ndarray) -> np.ndarray:
    """Edge-preserving chroma/luma denoise + anti-halo multi-scale detail clarity.

    Returns a full-strength enhanced RGB uint8 image for 0~100 WebGL blending.
    """
    h, w = rgb.shape[:2]

    # Step 1: Edge-preserving color + luma denoising in YCrCb space
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_ch = ycrcb[:, :, 1]
    cb_ch = ycrcb[:, :, 2]

    # Strong chroma denoise kills color speckles without softening luminance edges
    cr_clean = cv2.bilateralFilter(cr_ch, d=7, sigmaColor=24, sigmaSpace=14)
    cb_clean = cv2.bilateralFilter(cb_ch, d=7, sigmaColor=24, sigmaSpace=14)

    # Edge-preserving luma denoise via bilateral filter (fast & crisp on 2-core CPU)
    y_denoise = cv2.bilateralFilter(y_ch, d=5, sigmaColor=16, sigmaSpace=8).astype(np.float32) / 255.0

    # Step 2: Multi-scale local micro-contrast detail enhancement (edge-aware guided USM)
    r_detail = max(3, int(round(min(h, w) * 0.006)))
    r_clarity = max(14, int(round(min(h, w) * 0.025)))

    y_fine_base = fast_guided_filter(y_denoise, y_denoise, radius=r_detail, eps=0.0025, subsample=1)
    y_mid_base = fast_guided_filter(y_denoise, y_denoise, radius=r_clarity, eps=0.015, subsample=2)

    fine_detail = y_denoise - y_fine_base
    mid_clarity = y_fine_base - y_mid_base

    # Soft-clamp detail boosts to prevent halos around high-contrast edges
    fine_boost = np.tanh(fine_detail * 7.0) / 7.0 * 0.55
    mid_boost = np.tanh(mid_clarity * 4.5) / 4.5 * 0.28

    y_enhanced = np.clip(y_denoise + fine_boost + mid_boost, 0.0, 1.0)

    out_ycrcb = np.stack(
        [
            np.clip(np.round(y_enhanced * 255.0), 0, 255).astype(np.uint8),
            cr_clean,
            cb_clean,
        ],
        axis=2,
    )
    return cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB)
