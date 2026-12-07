"""AI Clothing De-Wrinkle via 3-Band Edge-Preserving Frequency Decomposition.

Separates garment pixels (inside the `clothes` semantic mask) into:
  - High frequency (fabric weave, pinstripes, lace, prints, buttons): PRESERVED
  - Mid frequency (wrinkles, fold shadows, creases): STRONGLY SMOOTHED in luminance
  - Low frequency (overall 3D body/garment shading): PRESERVED
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from app.algorithms.portrait import segment_selfie_multiclass
from app.image_utils import fast_guided_filter, feather_mask


def run_clothing_dewrinkle(
    rgb: np.ndarray,
    clothes_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return full-strength de-wrinkled RGB uint8 image for 0~100 WebGL mixing."""
    h, w = rgb.shape[:2]
    if clothes_mask is None:
        seg = segment_selfie_multiclass(rgb)
        clothes_f = seg["clothes"]
        # Protect skin/hair/face from bleeding
        guard = np.clip(seg["faceSkin"] + seg["hair"] + seg["bodySkin"] * 0.8, 0.0, 1.0)
        clothes_f = np.clip(clothes_f * (1.0 - guard), 0.0, 1.0)
    else:
        clothes_f = np.clip(clothes_mask.astype(np.float32), 0.0, 1.0)
        if clothes_f.shape[:2] != (h, w):
            clothes_f = cv2.resize(clothes_f, (w, h), interpolation=cv2.INTER_LINEAR)

    # Fallback if segmentation finds very little garment area (e.g. tight crop): apply lightly to lower body non-skin
    if clothes_f.max() < 0.08:
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        clothes_f = np.broadcast_to(np.clip((yy - 0.52) / 0.2, 0.0, 1.0), (h, w)).copy()

    # Slightly erode edges by 2px and feather so collar/lapel contours stay razor sharp
    eroded = cv2.erode(
        (clothes_f > 0.25).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ).astype(np.float32)
    mask_soft = feather_mask(np.minimum(clothes_f, eroded + clothes_f * 0.35), 4)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    A = lab[:, :, 1] / 255.0
    B = lab[:, :, 2] / 255.0

    # Use gradient magnitude to protect strong structural seams, buttons, lapels, prints
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    # Strong structural edges (> 0.16) are preserved; gentle wrinkle gradients are smoothed
    edge_protect = np.clip((grad - 0.12) / 0.18, 0.0, 1.0)
    edge_protect = feather_mask(edge_protect, 2)

    long_edge = max(h, w)
    # Fine radius captures fabric weave & prints; large radius captures broad 3D torso lighting
    r_fine = max(3, int(round(long_edge * 0.0045)))
    r_large = max(20, int(round(long_edge * 0.042)))

    # Edge-preserving 3-band decomposition on luminance
    L_fine = fast_guided_filter(L, L, radius=r_fine, eps=0.0012, subsample=1)
    L_base = fast_guided_filter(L, L, radius=r_large, eps=0.035, subsample=2)

    # Also compute a smooth Gaussian crease-free field for deep folds inside garment interior
    L_gauss = cv2.GaussianBlur(L, (0, 0), max(8.0, long_edge * 0.022))
    L_low = 0.62 * L_base + 0.38 * L_gauss

    high_freq = L - L_fine        # weave / lace / texture / buttons
    mid_freq = L_fine - L_low     # wrinkles / crease shadows

    # Suppress mid-frequency wrinkle shadows strongly while retaining high-freq texture
    L_ironed = L_low + 0.16 * mid_freq + 0.92 * high_freq

    # Gently smooth chromatic folds in A/B without washing out print colors
    A_smooth = fast_guided_filter(L, A, radius=max(8, r_large // 2), eps=0.012, subsample=2)
    B_smooth = fast_guided_filter(L, B, radius=max(8, r_large // 2), eps=0.012, subsample=2)
    A_ironed = A * 0.55 + A_smooth * 0.45
    B_ironed = B * 0.55 + B_smooth * 0.45

    # Respect structural lapel/button edges
    eff_w = np.clip(mask_soft * (1.0 - edge_protect * 0.65), 0.0, 1.0)

    lab_out = lab.copy()
    lab_out[:, :, 0] = np.clip((L * (1.0 - eff_w) + L_ironed * eff_w) * 255.0, 0, 255)
    lab_out[:, :, 1] = np.clip((A * (1.0 - eff_w) + A_ironed * eff_w) * 255.0, 0, 255)
    lab_out[:, :, 2] = np.clip((B * (1.0 - eff_w) + B_ironed * eff_w) * 255.0, 0, 255)

    out_rgb = cv2.cvtColor(lab_out.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_rgb
