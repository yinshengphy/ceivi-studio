"""L2 Portrait Retouching Delta Generators & Clean Background Plate.

Produces four core Ceivi Studio L2 textures:
1. neutralGrayDelta: 128-centered Soft-Light map that evens out mid-frequency
   skin shadow/highlight blotches while leaving fine pores 100% intact.
2. blemishDelta: Full-strength RGB image with automatic acne, erythema, freckle,
   and specular oil-shine removal inside skin regions.
3. wrinkleDelta: Full-strength RGB image with targeted reduction of dark circles
   (undereye), nasolabial folds, forehead lines, crow's feet, and neck creases.
4. cleanBgPlate: Person-free background plate via dilated person mask +
   strict LaMa neural inpainting (zero OpenCV fallback) so body liquify never warps walls.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.image_utils import fast_guided_filter, feather_mask


def _avg_face_size_px(faces: List[Dict[str, Any]], w: int, h: int) -> float:
    if not faces:
        return float(min(w, h) * 0.28)
    sizes = [max(f["bbox"][2] * w, f["bbox"][3] * h) for f in faces]
    return float(max(48.0, np.mean(sizes)))


def generate_neutral_gray_delta(
    rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
) -> np.ndarray:
    """Strictly run Alibaba DAMO ABPN (CVPR 2022) neural Pegtop Soft-Light Neutral-Gray map (zero fallback)."""
    from app.algorithms.abpn_skin import run_abpn_neutral_gray

    return run_abpn_neutral_gray(rgb, faces, masks)


def generate_blemish_delta(
    rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
    neutral_gray_u8: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Strictly run Alibaba DAMO ABPN neural local detection + inpainting ONNX (zero fallback)."""
    from app.algorithms.abpn_skin import run_abpn_local_blemish

    return run_abpn_local_blemish(rgb, faces, masks, neutral_gray_u8=neutral_gray_u8)


def generate_wrinkle_delta(
    rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
) -> np.ndarray:
    """Generate full-strength wrinkle & dark-circle reduction RGB image.

    Applies targeted luminance lifting + discoloration neutralization + crease smoothing
    on undereye, nasolabial, forehead, crow's feet, and neck zones.
    """
    h, w = rgb.shape[:2]
    face_px = _avg_face_size_px(faces, w, h)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0].copy(), lab[:, :, 1].copy(), lab[:, :, 2].copy()

    # Smooth reference skin surface (mid-scale guided filter)
    r_smooth = max(6, int(round(face_px * 0.055)))
    L_norm = L / 255.0
    L_smooth = fast_guided_filter(L_norm, L_norm, radius=r_smooth, eps=0.012, subsample=2) * 255.0
    A_smooth = cv2.GaussianBlur(A, (0, 0), max(3.0, face_px * 0.04))
    B_smooth = cv2.GaussianBlur(B, (0, 0), max(3.0, face_px * 0.04))

    # Fine pores to keep natural skin realism
    r_pore = max(2, int(round(face_px * 0.009)))
    L_fine = fast_guided_filter(L_norm, L_norm, radius=r_pore, eps=0.0015, subsample=1) * 255.0
    pores = (L - L_fine) * 0.55

    # Build crow's feet mask near outer eye corners
    crows_feet = np.zeros((h, w), dtype=np.float32)
    for face in faces:
        kps = face.get("keyPoints", {})
        bx, by, bw, bh = face["bbox"]
        fpx = max(32.0, max(bw * w, bh * h))
        rad = max(6, int(round(fpx * 0.085)))
        if "leftEyeOuter" in kps:
            lx = int(kps["leftEyeOuter"][0] * w - rad * 0.7)
            ly = int(kps["leftEyeOuter"][1] * h + rad * 0.1)
            cv2.circle(crows_feet, (np.clip(lx, 0, w - 1), np.clip(ly, 0, h - 1)), rad, 1.0, -1)
        if "rightEyeOuter" in kps:
            rx = int(kps["rightEyeOuter"][0] * w + rad * 0.7)
            ry = int(kps["rightEyeOuter"][1] * h + rad * 0.1)
            cv2.circle(crows_feet, (np.clip(rx, 0, w - 1), np.clip(ry, 0, h - 1)), rad, 1.0, -1)
    crows_feet = feather_mask(crows_feet, max(3, int(round(face_px * 0.03))))
    crows_feet *= masks.get("faceSkin", np.ones((h, w), dtype=np.float32)) * (1.0 - masks.get("eyes", 0.0))

    # 1) Undereye dark circles: lift dark crescent shadows & neutralize cool/purplish cast
    ue = masks.get("undereye", np.zeros((h, w), dtype=np.float32))
    if ue.max() > 0.05:
        # Compare undereye luminance to broader cheek neighborhood
        L_cheek = cv2.GaussianBlur(L, (0, 0), max(8.0, face_px * 0.11))
        A_cheek = cv2.GaussianBlur(A, (0, 0), max(8.0, face_px * 0.11))
        B_cheek = cv2.GaussianBlur(B, (0, 0), max(8.0, face_px * 0.11))
        dark_deficit = np.maximum(0.0, L_cheek - L)
        L = L + ue * (np.minimum(24.0, dark_deficit * 0.85) + np.maximum(0.0, L_smooth - L) * 0.45)
        # Harmonize color cast toward adjacent cheek skin
        A = A + ue * (A_cheek - A) * 0.55
        B = B + ue * (B_cheek - B) * 0.55

    # 2) Nasolabial folds: lift dark fold valley + smooth crease transition
    nl = masks.get("nasolabial", np.zeros((h, w), dtype=np.float32))
    if nl.max() > 0.05:
        valley = np.maximum(0.0, L_smooth - L)
        L = L + nl * (np.minimum(22.0, valley * 0.92) + (L_smooth + pores - L) * 0.55)
        A = A + nl * (A_smooth - A) * 0.40
        B = B + nl * (B_smooth - B) * 0.40

    # 3) Forehead lines & Crow's feet: suppress horizontal/radial wrinkle troughs while keeping pores
    fh = masks.get("forehead", np.zeros((h, w), dtype=np.float32))
    line_zone = np.clip(np.maximum(fh, crows_feet), 0.0, 1.0)
    if line_zone.max() > 0.05:
        L_target = L_smooth + pores
        valley = np.maximum(0.0, L_smooth - L)
        L = L + line_zone * ((L_target - L) * 0.72 + np.minimum(14.0, valley * 0.55))
        A = A + line_zone * (A_smooth - A) * 0.35
        B = B + line_zone * (B_smooth - B) * 0.35

    # 4) Neck creases: vertical smoothing specifically targets horizontal neck rings
    nk = masks.get("neck", np.zeros((h, w), dtype=np.float32))
    if nk.max() > 0.05:
        k_vert = max(7, int(round(face_px * 0.09)) | 1)
        L_vert = cv2.GaussianBlur(L, (3, k_vert), 0)
        valley = np.maximum(0.0, L_vert - L)
        L = L + nk * (np.minimum(20.0, valley * 0.85) + (L_vert + pores - L) * 0.55)
        A = A + nk * (A_smooth - A) * 0.45
        B = B + nk * (B_smooth - B) * 0.45

    lab[:, :, 0] = np.clip(L, 0, 255)
    lab[:, :, 1] = np.clip(A, 0, 255)
    lab[:, :, 2] = np.clip(B, 0, 255)
    out_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Strictly guard eyes, eyebrows, lips, teeth
    protect = np.clip(
        masks.get("eyes", 0.0) * 1.4
        + masks.get("eyebrows", 0.0) * 1.2
        + masks.get("lips", 0.0) * 1.3
        + masks.get("teeth", 0.0) * 1.4,
        0.0,
        1.0,
    )
    active = np.clip(np.maximum.reduce([ue, nl, fh, crows_feet, nk]) * (1.0 - protect), 0.0, 1.0)
    a3 = active[:, :, None]
    blended = rgb.astype(np.float32) * (1.0 - a3) + out_rgb.astype(np.float32) * a3
    return np.clip(blended, 0, 255).astype(np.uint8)


def generate_clean_bg_plate(
    rgb: np.ndarray,
    person_mask: np.ndarray,
) -> np.ndarray:
    """Strictly generate a person-free background plate via LaMa Fourier Convolution ONNX (zero fallback)."""
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    dilate_px = max(8, int(round(14 * (long_edge / 1024.0))))

    fg_bin = (person_mask > 0.14).astype(np.uint8) * 255
    if np.count_nonzero(fg_bin) == 0:
        return rgb.copy()

    fg_ratio = float(np.count_nonzero(fg_bin)) / float(h * w)
    if fg_ratio > 0.90:
        dilate_px = max(4, dilate_px // 3)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
    )
    hole_full = cv2.dilate(fg_bin, kernel)

    from app.algorithms.inpaint import _try_lama_inpaint

    neural_pred = _try_lama_inpaint(rgb, hole_full)
    alpha = feather_mask(hole_full.astype(np.float32) / 255.0, max(3, dilate_px // 3))
    alpha3 = alpha[:, :, None]
    plate = rgb.astype(np.float32) * (1.0 - alpha3) + neural_pred.astype(np.float32) * alpha3
    return np.clip(plate, 0, 255).astype(np.uint8)
