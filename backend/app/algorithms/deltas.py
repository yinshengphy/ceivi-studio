"""L2 Portrait Retouching Delta Generators & Clean Background Plate.

Produces four core PixCake L2 textures:
1. neutralGrayDelta: 128-centered Soft-Light map that evens out mid-frequency
   skin shadow/highlight blotches while leaving fine pores 100% intact.
2. blemishDelta: Full-strength RGB image with automatic acne, erythema, freckle,
   and specular oil-shine removal inside skin regions.
3. wrinkleDelta: Full-strength RGB image with targeted reduction of dark circles
   (undereye), nasolabial folds, forehead lines, crow's feet, and neck creases.
4. cleanBgPlate: Person-free background plate via dilated person mask +
   multi-scale directional & Telea inpainting so body liquify never warps walls.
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
    """Alibaba DAMO ABPN (CVPR 2022) neural Pegtop Soft-Light Neutral-Gray map,
    falling back to dual-scale guided filter when ONNX weights are absent.
    """
    from app.algorithms.abpn_skin import run_abpn_neutral_gray

    abpn_ng = run_abpn_neutral_gray(rgb, faces, masks)
    if abpn_ng is not None:
        return abpn_ng

    h, w = rgb.shape[:2]
    face_px = _avg_face_size_px(faces, w, h)

    rgb_f = rgb.astype(np.float32) / 255.0
    # Perceptual luminance
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    # Fine scale preserves individual skin pores (~0.8% of face size)
    r_fine = max(2, int(round(face_px * 0.012)))
    # Coarse scale captures smooth 3D cheek/nose light contour (~7% of face size)
    r_coarse = max(10, int(round(face_px * 0.075)))

    l_fine = fast_guided_filter(luma, luma, radius=r_fine, eps=0.0018, subsample=1)
    l_coarse = fast_guided_filter(luma, luma, radius=r_coarse, eps=0.018, subsample=2)

    # Mid-frequency blotches (negative = dark shadow patch, positive = uneven bright patch)
    blotch = l_fine - l_coarse

    # Desired luminance adjustment cancels blotch without touching pores (luma - l_fine)
    desired_delta_l = -0.82 * blotch

    # Invert W3C Soft-Light local gain around G = 0.5:
    # SoftLight(B, G) ~= B + (2G - 1) * S(B)
    # where S(B) = B*(1-B) for G < 0.5, and (sqrt(B) - B) for G >= 0.5
    b_safe = np.clip(luma, 0.04, 0.96)
    s_pos = np.maximum(0.10, np.sqrt(b_safe) - b_safe)
    s_neg = np.maximum(0.10, b_safe * (1.0 - b_safe))
    sens = np.where(desired_delta_l >= 0.0, s_pos, s_neg)

    # Soft-Light value in [0, 1] centered at 0.5
    g_val = 0.5 + 0.5 * (desired_delta_l / sens)
    g_val = np.clip(g_val, 0.14, 0.86)

    # Apply strictly within skin (stronger on faceSkin, slightly softer on bodySkin),
    # protecting eyes, eyebrows, lips, and teeth so sharpness never drops.
    protect = np.clip(
        masks.get("eyes", 0.0) * 1.2
        + masks.get("eyebrows", 0.0) * 1.1
        + masks.get("lips", 0.0) * 1.1
        + masks.get("teeth", 0.0) * 1.2,
        0.0,
        1.0,
    )
    skin_weight = np.maximum(
        masks.get("faceSkin", np.zeros((h, w), dtype=np.float32)),
        masks.get("bodySkin", np.zeros((h, w), dtype=np.float32)) * 0.82,
    )
    skin_weight = np.clip(skin_weight * (1.0 - protect), 0.0, 1.0)

    # Blend with exact 0.5 neutral gray outside skin
    neutral_map = 0.5 + (g_val - 0.5) * skin_weight
    neutral_u8 = np.clip(np.round(neutral_map * 255.0), 0, 255).astype(np.uint8)
    # Output 3-channel RGB (all channels equal neutral gray) for direct WebGL Soft-Light
    return np.stack([neutral_u8, neutral_u8, neutral_u8], axis=2)


def generate_blemish_delta(
    rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
    neutral_gray_u8: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect acne, erythema, freckles, and specular oil-shine inside skin and seamlessly repair.

    Uses Alibaba DAMO ABPN neural local detection + inpainting ONNX first, falling back to
    multi-scale Lab DoG + Telea if ONNX weights are absent.
    """
    from app.algorithms.abpn_skin import run_abpn_local_blemish

    abpn_blemish = run_abpn_local_blemish(rgb, faces, masks, neutral_gray_u8=neutral_gray_u8)
    if abpn_blemish is not None:
        return abpn_blemish

    h, w = rgb.shape[:2]
    face_px = _avg_face_size_px(faces, w, h)

    # Dilate facial feature exclusions (eyes, lashes, brows, lips, hair, nostrils) so
    # localized inpainting NEVER pulls dark eyelashes, nostrils, or hairline pixels onto skin.
    pad_eye = max(4, int(round(face_px * 0.025)))
    k_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_eye + 1, 2 * pad_eye + 1))
    k_hair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, pad_eye) + 1, 2 * max(3, pad_eye) + 1))

    eyes_excl = cv2.dilate((masks.get("eyes", np.zeros((h, w), np.float32)) > 0.12).astype(np.uint8), k_eye).astype(np.float32)
    brows_excl = cv2.dilate((masks.get("eyebrows", np.zeros((h, w), np.float32)) > 0.15).astype(np.uint8), k_hair).astype(np.float32)
    lips_excl = cv2.dilate((masks.get("lips", np.zeros((h, w), np.float32)) > 0.15).astype(np.uint8), k_hair).astype(np.float32)
    hair_excl = cv2.dilate((masks.get("hair", np.zeros((h, w), np.float32)) > 0.18).astype(np.uint8), k_hair).astype(np.float32)

    # Protect nostrils around left/right nose wings & nose base
    nostril_excl = np.zeros((h, w), dtype=np.float32)
    for face in faces:
        kps = face.get("keyPoints", {})
        bx, by, bw, bh = face["bbox"]
        fpx = max(32.0, max(bw * w, bh * h))
        nr = max(5, int(round(fpx * 0.048)))
        for kp_name in ("leftNoseWing", "rightNoseWing"):
            if kp_name in kps:
                nx = int(np.clip(kps[kp_name][0] * w, 0, w - 1))
                ny = int(np.clip(kps[kp_name][1] * h, 0, h - 1))
                cv2.circle(nostril_excl, (nx, ny), nr, 1.0, -1)

    protect = feather_mask(
        np.clip(eyes_excl + brows_excl + lips_excl + hair_excl + nostril_excl + masks.get("teeth", 0.0), 0.0, 1.0),
        max(2, pad_eye // 2),
    )

    skin_raw = masks.get("skin", np.zeros((h, w), dtype=np.float32))
    # Also slightly erode outer skin silhouette away from background/hair boundary
    skin_inner = cv2.erode((skin_raw > 0.25).astype(np.uint8), k_hair).astype(np.float32)
    skin_safe = np.clip(skin_raw * feather_mask(skin_inner, 3) * (1.0 - protect), 0.0, 1.0)
    if skin_safe.max() < 0.08:
        return rgb.copy()

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]  # 0..255
    A = lab[:, :, 1]  # 0..255 (higher = redder)
    B = lab[:, :, 2]

    # Local surround scales (~2.5% of face size)
    sigma_spot = max(2.5, face_px * 0.025)
    k_spot = max(5, int(round(sigma_spot * 4)) | 1)
    L_local = cv2.GaussianBlur(L, (k_spot, k_spot), sigma_spot)
    A_local = cv2.GaussianBlur(A, (k_spot, k_spot), sigma_spot)
    B_local = cv2.GaussianBlur(B, (k_spot, k_spot), sigma_spot)

    # 1) Dark spots / freckles / acne marks (local luminance dip)
    dark_dog = L_local - L
    # 2) Redness / active acne / papules (local a* spike)
    red_dog = A - A_local

    skin_bool = skin_safe > 0.45
    if np.count_nonzero(skin_bool) < 64:
        return rgb.copy()

    # Adaptive thresholds targeting localized blemishes/acne spots
    dark_std = float(np.std(dark_dog[skin_bool]))
    red_std = float(np.std(red_dog[skin_bool]))
    dark_thr = max(6.5, min(16.0, dark_std * 2.05))
    red_thr = max(3.2, min(9.5, red_std * 1.95))

    spot_mask = (
        ((dark_dog > dark_thr) | (red_dog > red_thr) | ((dark_dog > dark_thr * 0.72) & (red_dog > red_thr * 0.72)))
        & skin_bool
    ).astype(np.uint8)

    # Keep only compact localized spots (prevent touching large shadows)
    max_spot_area = max(30, int((face_px * 0.055) ** 2))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(spot_mask, connectivity=8)
    clean_spot_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if 2 <= area <= max_spot_area:
            clean_spot_mask[labels == lbl] = 255

    dil_r = max(2, min(4, int(round(face_px * 0.009))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    inpaint_mask = cv2.dilate(clean_spot_mask, kernel)
    inpaint_mask = (inpaint_mask & (skin_safe > 0.35).astype(np.uint8) * 255).astype(np.uint8)

    result = rgb.copy()
    if np.count_nonzero(inpaint_mask) > 0:
        ys, xs = np.where(inpaint_mask > 0)
        pad = 24
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
        roi_bgr = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
        roi_mask = inpaint_mask[y1:y2, x1:x2]
        inpaint_rad = max(3, min(5, int(round(face_px * 0.012))))
        repaired_bgr = cv2.inpaint(roi_bgr, roi_mask, inpaint_rad, cv2.INPAINT_TELEA)
        repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)

        alpha = feather_mask(roi_mask.astype(np.float32) / 255.0, max(2, dil_r))
        alpha3 = alpha[:, :, None]
        roi_orig = rgb[y1:y2, x1:x2].astype(np.float32)
        result[y1:y2, x1:x2] = np.clip(
            roi_orig * (1.0 - alpha3) + repaired_rgb.astype(np.float32) * alpha3, 0, 255
        ).astype(np.uint8)

    # 3) Frequency-clean freckle, redness & oil-shine attenuation preserving micro-pores
    res_lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_r, A_r, B_r = res_lab[:, :, 0], res_lab[:, :, 1], res_lab[:, :, 2]

    # Tame specular oil-shine hotspots (bright DoG + high L)
    skin_l_p90 = float(np.percentile(L_r[skin_bool], 90))
    bright_dog = np.maximum(0.0, L_r - L_local)
    shine_weight = (
        np.clip((L_r - max(185.0, skin_l_p90)) / 38.0, 0.0, 1.0)
        * np.clip((bright_dog - 4.0) / 18.0, 0.0, 1.0)
        * skin_safe
    )
    shine_weight = feather_mask(shine_weight, max(3, int(round(face_px * 0.02))))
    L_r = L_r - shine_weight * np.minimum(26.0, bright_dog * 0.72)
    A_r = A_r + shine_weight * (A_local - A_r) * 0.55
    B_r = B_r + shine_weight * (B_local - B_r) * 0.55

    # Clean diffuse freckles & subtle redness smoothly toward local surround without losing skin grain
    mild_red = np.clip((A_r - A_local - 0.8) / 5.0, 0.0, 1.0) * skin_safe
    A_r = A_r - mild_red * np.clip(A_r - A_local, 0.0, 9.0) * 0.78

    mild_warm_spot = np.clip((B_r - B_local - 1.0) / 6.0, 0.0, 1.0) * skin_safe
    B_r = B_r - mild_warm_spot * np.clip(B_r - B_local, 0.0, 9.0) * 0.65

    mild_dark = np.clip((L_local - L_r - 1.5) / 8.5, 0.0, 1.0) * skin_safe
    L_r = L_r + mild_dark * np.clip(L_local - L_r, 0.0, 16.0) * 0.68

    res_lab[:, :, 0] = np.clip(L_r, 0, 255)
    res_lab[:, :, 1] = np.clip(A_r, 0, 255)
    res_lab[:, :, 2] = np.clip(B_r, 0, 255)
    final_rgb = cv2.cvtColor(res_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Strictly preserve non-skin pixels
    s3 = skin_safe[:, :, None]
    out = rgb.astype(np.float32) * (1.0 - s3) + final_rgb.astype(np.float32) * s3
    return np.clip(out, 0, 255).astype(np.uint8)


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


def _directional_row_col_fill(img_f: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """Fast scanline horizontal + vertical linear interpolation across hole pixels.

    Preserves straight vertical architectural lines (doorframes, columns) and horizontal
    studio backdrops remarkably well when blended with Telea/NS inpainting.
    """
    h, w, c = img_f.shape
    hole = hole_mask > 0
    if not np.any(hole):
        return img_f.copy()

    # Horizontal interpolation along rows
    h_fill = img_f.copy()
    h_valid = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        row_hole = hole[y]
        if not np.any(row_hole):
            continue
        valid_x = np.flatnonzero(~row_hole)
        if valid_x.size == 0:
            continue
        hole_x = np.flatnonzero(row_hole)
        for ch in range(c):
            h_fill[y, hole_x, ch] = np.interp(hole_x, valid_x, img_f[y, valid_x, ch])
        h_valid[y, hole_x] = 1.0

    # Vertical interpolation along columns (critical for vertical doorframes!)
    v_fill = img_f.copy()
    v_valid = np.zeros((h, w), dtype=np.float32)
    for x in range(w):
        col_hole = hole[:, x]
        if not np.any(col_hole):
            continue
        valid_y = np.flatnonzero(~col_hole)
        if valid_y.size == 0:
            continue
        hole_y = np.flatnonzero(col_hole)
        for ch in range(c):
            v_fill[hole_y, x, ch] = np.interp(hole_y, valid_y, img_f[valid_y, x, ch])
        v_valid[hole_y, x] = 1.0

    # Combine horizontal and vertical fills smoothly
    denom = np.maximum(1e-5, h_valid + v_valid)
    combined = (h_fill * h_valid[:, :, None] + v_fill * v_valid[:, :, None]) / denom[:, :, None]
    out = np.where(hole[:, :, None], combined, img_f)
    return out


def generate_clean_bg_plate(
    rgb: np.ndarray,
    person_mask: np.ndarray,
) -> np.ndarray:
    """Generate a photorealistic person-free background plate for distortion-free body liquify.

    Primary path: Real LaMa ONNX (Apache-2.0, Fourier Convolution neural inpainting)
    reconstructing straight architectural doorframes, glass, and floor tiles cleanly.
    Uses tight person dilation (~14px at 1024px) so untouched background pixels remain
    100% razor-sharp original photography. Falls back to multi-scale Telea + directional fill.
    """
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

    # Primary neural path: LaMa ONNX (Fourier convolution reconstructs straight lines & tiles!),
    # falling back to MI-GAN ONNX if LaMa is absent.
    from app.algorithms.inpaint import _try_lama_inpaint, _try_migan_inpaint

    neural_pred = _try_lama_inpaint(rgb, hole_full)
    if neural_pred is None:
        neural_pred = _try_migan_inpaint(rgb, hole_full)
    if neural_pred is not None:
        alpha = feather_mask(hole_full.astype(np.float32) / 255.0, max(3, dilate_px // 3))
        alpha3 = alpha[:, :, None]
        plate = rgb.astype(np.float32) * (1.0 - alpha3) + neural_pred.astype(np.float32) * alpha3
        return np.clip(plate, 0, 255).astype(np.uint8)

    # Fast CPU fallback when LaMa ONNX is absent
    work_max = 320
    scale = min(1.0, work_max / float(long_edge))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    hole_s = cv2.resize(hole_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
    hole_s = (hole_s > 64).astype(np.uint8) * 255

    bgr_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
    telea_bgr = cv2.inpaint(bgr_s, hole_s, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    telea_rgb = cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    dir_rgb = _directional_row_col_fill(rgb_s.astype(np.float32), hole_s)
    dir_rgb = cv2.GaussianBlur(dir_rgb, (5, 5), 0)

    coarse_fill = 0.55 * telea_rgb + 0.45 * dir_rgb
    fill_up = cv2.resize(coarse_fill, (w, h), interpolation=cv2.INTER_CUBIC)

    bg_valid = hole_full == 0
    if np.count_nonzero(bg_valid) > 100:
        bg_blur = cv2.GaussianBlur(rgb.astype(np.float32), (5, 5), 0)
        bg_hf = rgb.astype(np.float32) - bg_blur
        noise_std = float(np.clip(np.std(bg_hf[bg_valid]), 0.5, 4.5))
        rng = np.random.default_rng(seed=42)
        grain = rng.normal(0.0, noise_std * 0.55, size=(h, w, 1)).astype(np.float32)
        fill_up = np.clip(fill_up + grain, 0.0, 255.0)

    alpha = feather_mask(hole_full.astype(np.float32) / 255.0, max(3, dilate_px // 3))
    alpha3 = alpha[:, :, None]
    plate = rgb.astype(np.float32) * (1.0 - alpha3) + fill_up * alpha3
    return np.clip(plate, 0, 255).astype(np.uint8)
