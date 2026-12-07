"""AI Color Match 1.0 (33x33x33 3D LUT Bakery) & AI Auto Color Engine.

3D LUT Strip Format (strictly aligned with recipe.ts, webgl-engine, presets-parsers):
  - Cube size: 33 x 33 x 33 (rIdx, gIdx, bIdx in 0..32)
  - Strip PNG size: width = 1089 (33 * 33), height = 33
  - Top-left origin coordinate: x = bIdx * 33 + rIdx, y = gIdx (y=0 -> G=0)
  - Pixel stores output sRGB (R, G, B) uint8
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from app.image_utils import encode_png_data_url

LUT_SIZE = 33
LUT_WIDTH = LUT_SIZE * LUT_SIZE  # 1089
LUT_HEIGHT = LUT_SIZE            # 33


def _rgb_to_lab_f32(rgb_01: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] array (..., 3) to perceptual CIE L*a*b*."""
    orig_shape = rgb_01.shape
    flat = rgb_01.reshape(-1, 1, 3).astype(np.float32)
    # OpenCV cvtColor on float32 RGB expects [0, 1] and outputs L in [0, 100], a,b in [-127, 127]
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
    return lab.reshape(orig_shape)


def _lab_to_rgb_f32(lab: np.ndarray) -> np.ndarray:
    """Convert perceptual CIE L*a*b* (L in [0,100], a,b in [-127,127]) back to float32 sRGB [0, 1]."""
    orig_shape = lab.shape
    flat = lab.reshape(-1, 1, 3).astype(np.float32)
    flat[:, :, 0] = np.clip(flat[:, :, 0], 0.0, 100.0)
    flat[:, :, 1] = np.clip(flat[:, :, 1], -127.0, 127.0)
    flat[:, :, 2] = np.clip(flat[:, :, 2], -127.0, 127.0)
    rgb = cv2.cvtColor(flat, cv2.COLOR_LAB2RGB)
    return np.clip(rgb.reshape(orig_shape), 0.0, 1.0)


def _fast_skin_mask_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast smooth skin mask in YCrCb space for color-match skin protection."""
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    y = ycrcb[:, :, 0]
    w_cr = np.exp(-0.5 * ((cr - 148.0) / 17.0) ** 2)
    w_cb = np.exp(-0.5 * ((cb - 108.0) / 15.0) ** 2)
    w_y = np.clip((y - 35.0) / 40.0, 0.0, 1.0)
    return np.clip(w_cr * w_cb * w_y, 0.0, 1.0)


def _matrix_sqrt_spd(mat: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    """Symmetric positive-definite matrix square root via eigendecomposition."""
    m = 0.5 * (mat + mat.T) + reg * np.eye(mat.shape[0], dtype=np.float64)
    vals, vecs = np.linalg.eigh(m)
    vals = np.maximum(vals, reg)
    return (vecs * np.sqrt(vals)) @ vecs.T


def _matrix_inv_sqrt_spd(mat: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    m = 0.5 * (mat + mat.T) + reg * np.eye(mat.shape[0], dtype=np.float64)
    vals, vecs = np.linalg.eigh(m)
    vals = np.maximum(vals, reg)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def compute_color_match_lut(
    target_rgb: np.ndarray,
    reference_rgb: np.ndarray,
) -> Tuple[str, Dict[str, float]]:
    """Compute regularized CIELAB Monge-Kantorovich / Optimal Transport color transfer
    with skin-tone preservation and bake a 33x33x33 3D LUT (1089x33 PNG DataURL).

    Returns (lut_data_url, suggested_params).
    """
    # Downsample to 256px max side for fast, stable statistical estimation
    def _prep(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        scale = min(1.0, 256.0 / max(h, w))
        small = cv2.resize(
            img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA
        )
        lab = _rgb_to_lab_f32(small.astype(np.float32) / 255.0)
        skin = _fast_skin_mask_f32(small)
        return lab, skin

    t_lab, t_skin = _prep(target_rgb)
    r_lab, r_skin = _prep(reference_rgb)

    t_pts = t_lab.reshape(-1, 3).astype(np.float64)
    r_pts = r_lab.reshape(-1, 3).astype(np.float64)

    # Regularized mean & covariance in Lab space (optimal transport Gaussian map)
    mu_t = np.mean(t_pts, axis=0)
    mu_r = np.mean(r_pts, axis=0)
    cov_t = np.cov(t_pts, rowvar=False)
    cov_r = np.cov(r_pts, rowvar=False)

    # Monge-Kantorovich linear transport matrix A = cov_t^{-1/2} (cov_t^{1/2} cov_r cov_t^{1/2})^{1/2} cov_t^{-1/2}
    reg = 28.0  # Strong regularization prevents wild color explosion on narrow-gamut images
    sqrt_ct = _matrix_sqrt_spd(cov_t, reg=reg)
    inv_sqrt_ct = _matrix_inv_sqrt_spd(cov_t, reg=reg)
    mid = sqrt_ct @ (cov_r + reg * np.eye(3)) @ sqrt_ct
    A_ot = inv_sqrt_ct @ _matrix_sqrt_spd(mid, reg=1e-3) @ inv_sqrt_ct

    # Damp extreme scaling eigenvalues for commercial photography stability
    u, s, vt = np.linalg.svd(A_ot)
    s_clamped = np.clip(s, 0.55, 1.65)
    A_stable = u @ np.diag(s_clamped) @ vt
    # Blend 82% full OT + 18% identity so tonal continuity stays smooth
    A_env = 0.82 * A_stable + 0.18 * np.eye(3)

    # Quantile luminance curve matching (11 knots from p2 to p98)
    quantiles = np.linspace(2, 98, 11)
    t_q = np.percentile(t_pts[:, 0], quantiles)
    r_q = np.percentile(r_pts[:, 0], quantiles)
    # Ensure strictly increasing target knots
    for i in range(1, len(t_q)):
        if t_q[i] <= t_q[i - 1] + 0.5:
            t_q[i] = t_q[i - 1] + 0.5
    t_knots = np.concatenate([[0.0], t_q, [100.0]])
    r_knots = np.concatenate([[0.0], r_q, [100.0]])

    # Build 33x33x33 sRGB identity lattice
    # Grid indices: g in 0..32 (rows y), b in 0..32 (major blocks), r in 0..32 (minor cols)
    # So x = b * 33 + r, y = g
    lin = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float32)
    # Create (G, B, R, 3) grid -> reshaped to (33, 1089, 3) with x = b*33 + r, y = g!
    g_grid, b_grid, r_grid = np.meshgrid(lin, lin, lin, indexing="ij")
    lut_in_rgb = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(LUT_HEIGHT, LUT_WIDTH, 3)

    lut_lab = _rgb_to_lab_f32(lut_in_rgb).reshape(-1, 3).astype(np.float64)

    # Apply environment Optimal Transport + quantile luminance blend
    lab_env = (lut_lab - mu_t) @ A_env.T + mu_r
    l_q_mapped = np.interp(lut_lab[:, 0], t_knots, r_knots)
    lab_env[:, 0] = 0.55 * lab_env[:, 0] + 0.45 * l_q_mapped

    # Skin-tone protection inside the baked LUT itself!
    # Skin hues in CIE Lab sit roughly around a* in [4..28], b* in [6..32], L* in [30..88]
    # Prevent cold/cyan reference styles from pulling skin a* negative or dull gray.
    skin_a = np.exp(-0.5 * ((lut_lab[:, 1] - 14.0) / 10.5) ** 2)
    skin_b = np.exp(-0.5 * ((lut_lab[:, 2] - 18.0) / 12.5) ** 2)
    skin_l = np.clip((lut_lab[:, 0] - 22.0) / 25.0, 0.0, 1.0) * np.clip((94.0 - lut_lab[:, 0]) / 18.0, 0.0, 1.0)
    skin_prob = np.clip(skin_a * skin_b * skin_l, 0.0, 1.0)

    # For skin tones: keep 55% of original healthy chroma & allow full luminance/subtle ambient warmth
    lab_skin = lab_env.copy()
    lab_skin[:, 1] = lut_lab[:, 1] * 0.55 + np.maximum(lab_env[:, 1], 4.0) * 0.45
    lab_skin[:, 2] = lut_lab[:, 2] * 0.52 + np.maximum(lab_env[:, 2], 5.0) * 0.48
    lab_skin[:, 0] = lut_lab[:, 0] * 0.30 + lab_env[:, 0] * 0.70

    # Blend skin protection smoothly
    sw = (skin_prob * 0.75)[:, None]
    lab_final = lab_env * (1.0 - sw) + lab_skin * sw

    # Soft gamut rolloff to prevent harsh neon clipping
    chroma = np.sqrt(lab_final[:, 1] ** 2 + lab_final[:, 2] ** 2)
    max_chroma = 92.0
    scale_c = np.where(chroma > max_chroma, max_chroma / np.maximum(chroma, 1e-5), 1.0)
    lab_final[:, 1] *= scale_c
    lab_final[:, 2] *= scale_c

    lut_out_rgb = _lab_to_rgb_f32(lab_final.astype(np.float32)).reshape(LUT_HEIGHT, LUT_WIDTH, 3)
    lut_u8 = np.clip(np.round(lut_out_rgb * 255.0), 0, 255).astype(np.uint8)
    lut_data_url = encode_png_data_url(lut_u8)

    # Reverse-estimate suggested basic color slider params from Lab statistics
    dL = float(mu_r[0] - mu_t[0])
    dA = float(mu_r[1] - mu_t[1])
    dB = float(mu_r[2] - mu_t[2])
    std_L_ratio = float(np.std(r_pts[:, 0]) / max(np.std(t_pts[:, 0]), 4.0))
    t_chroma = float(np.mean(np.hypot(t_pts[:, 1], t_pts[:, 2])))
    r_chroma = float(np.mean(np.hypot(r_pts[:, 1], r_pts[:, 2])))
    chroma_ratio = r_chroma / max(t_chroma, 3.0)

    suggested = {
        "temp": round(float(np.clip(dB * 2.2, -65.0, 65.0)), 1),
        "tint": round(float(np.clip(dA * 2.0, -50.0, 50.0)), 1),
        "exposure": round(float(np.clip(dL / 28.0, -1.5, 1.5)), 2),
        "contrast": round(float(np.clip((std_L_ratio - 1.0) * 45.0, -45.0, 45.0)), 1),
        "saturation": round(float(np.clip((chroma_ratio - 1.0) * 42.0, -55.0, 55.0)), 1),
        "vibrance": round(float(np.clip((chroma_ratio - 1.0) * 28.0, -35.0, 45.0)), 1),
    }

    return lut_data_url, suggested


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
