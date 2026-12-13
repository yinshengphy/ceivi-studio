"""Portrait-aware AI Auto Color Engine (skin-protected WB, backlit recovery & CIE L*a*b* tonal balance)."""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np

_COLORNET_SLIDER_NAMES = (
    "temp",
    "tint",
    "exposure",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "vibrance",
    "clarity",
)
# ColorNet-Pro-Max v4 & v5 (3-zone tri-LUT) ONNX models output [clarity, vibrance] at indices [8, 9]
# (matching training/eval SLIDER_NAMES), whereas legacy Stage 1b & v2 (1/2-zone) use [vibrance, clarity].
_COLORNET_TRI_ZONE_SLIDER_NAMES = (
    "temp",
    "tint",
    "exposure",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "clarity",
    "vibrance",
)
_COLORNET_CLARITY_INDEX = 9
_COLORNET_INPUT_SIZE = 256


def _rgb_to_lab_f32(rgb_01: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] array (..., 3) to perceptual CIE L*a*b*."""
    orig_shape = rgb_01.shape
    flat = rgb_01.reshape(-1, 1, 3).astype(np.float32)
    # OpenCV cvtColor on float32 RGB expects [0, 1] and outputs L in [0, 100], a,b in [-127, 127]
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
    return lab.reshape(orig_shape)


def _detect_skin_mask(rgb_u8: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Lightweight YCrCb + Lab skin mask (used to detect backlit portraits and protect skin tones)."""
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    return (
        (cr >= 133)
        & (cr <= 173)
        & (cb >= 77)
        & (cb <= 127)
        & (L > 18.0)
        & (L < 92.0)
        & (A > 2.0)
        & (A < 32.0)
        & (B > 2.0)
        & (B < 38.0)
    )


def compute_auto_color(rgb: np.ndarray) -> Dict[str, Union[float, str]]:
    """Analyze portrait lighting, skin exposure, white balance cast, and dynamic range
    to recommend balanced 10-slider retouching parameters + scene diagnosis label.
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
    chroma = np.hypot(A, B)

    skin_mask = _detect_skin_mask(small, lab)
    skin_ratio = float(np.mean(skin_mask))
    has_skin = skin_ratio >= 0.018

    # 1) White Balance via Gray-World + Neutral Midtone/Highlight White-Patch (excluding skin!)
    neutral_mask = (L > 18.0) & (L < 93.0) & (chroma < np.percentile(chroma, 55)) & (~skin_mask)
    if np.count_nonzero(neutral_mask) > 64:
        neutral_a = float(np.median(A[neutral_mask]))
        neutral_b = float(np.median(B[neutral_mask]))
    else:
        non_skin = ~skin_mask
        neutral_a = float(np.median(A[non_skin])) if np.count_nonzero(non_skin) > 32 else float(np.mean(A))
        neutral_b = float(np.median(B[non_skin])) if np.count_nonzero(non_skin) > 32 else float(np.mean(B))

    hi_mask = L >= np.percentile(L, 92)
    hi_a = float(np.median(A[hi_mask])) if np.count_nonzero(hi_mask) > 16 else neutral_a
    hi_b = float(np.median(B[hi_mask])) if np.count_nonzero(hi_mask) > 16 else neutral_b

    cast_a = 0.65 * neutral_a + 0.35 * hi_a
    cast_b = 0.65 * neutral_b + 0.35 * hi_b

    # Conservatively neutralize color cast while preserving warm commercial skin bias
    temp = float(np.clip(-(cast_b - 2.2) * 1.85, -40.0, 40.0))
    tint = float(np.clip(-(cast_a - 0.9) * 1.75, -30.0, 32.0))

    # 2) Dynamic range, portrait backlit detection & exposure
    p2, p10, p25, p50, p75, p90, p98 = np.percentile(L, [2, 10, 25, 50, 75, 90, 98])

    skin_l = float(np.median(L[skin_mask])) if has_skin else p50
    bg_l = float(np.median(L[~skin_mask])) if has_skin and np.count_nonzero(~skin_mask) > 64 else p50
    is_backlit = has_skin and (bg_l - skin_l > 11.0 or (p90 > 82.0 and skin_l < 58.0))

    # Target commercial portrait midtone L* ~= 57.5 (or nudge skin L* gently toward ~64 when backlit)
    if is_backlit:
        target_mid = 60.0
        exposure = float(np.clip((63.0 - skin_l) / 38.0, -0.4, 0.95))
    else:
        target_mid = 57.5
        exposure = float(np.clip((target_mid - p50) / 34.0, -1.1, 1.1))

    l_shift = exposure * 22.0
    p2_s = p2 + l_shift
    p10_s = p10 + l_shift
    p25_s = p25 + l_shift
    p75_s = p75 + l_shift
    p98_s = p98 + l_shift

    # Contrast: target interquartile range ~38..43
    iqr = float(p75_s - p25_s)
    contrast = float(np.clip((39.5 - iqr) * 0.8, -24.0, 30.0))
    if is_backlit:
        contrast = float(np.clip(contrast - 4.0, -24.0, 22.0))

    # Highlights recovery (stronger protection if white clothing / bright sky approaches clipping)
    if p98_s > 91.0:
        highlights = float(np.clip(-(p98_s - 89.0) * 3.8, -55.0, 0.0))
    else:
        highlights = float(np.clip((88.0 - p98_s) * 0.85, -15.0, 22.0))

    # Shadows lift (extra gentle lift for backlit faces without blowing dark noise)
    if is_backlit or p10_s < 23.0:
        base_lift = (25.0 - p10_s) * 2.0 + (12.0 if is_backlit else 0.0)
        shadows = float(np.clip(base_lift, 6.0 if is_backlit else 0.0, 46.0))
    else:
        shadows = float(np.clip((24.0 - p10_s) * 0.75, -18.0, 20.0))

    # Whites & Blacks endpoint tuning
    whites = float(np.clip((94.0 - p98_s) * 1.1, -30.0, 30.0))
    blacks = float(np.clip((8.0 - p2_s) * 1.25, -25.0, 25.0))

    # 3) Vibrance & Clarity (skin-safe: boost muted scenes without turning faces orange or harsh)
    med_chroma = float(np.median(chroma))
    if med_chroma < 16.0:
        vibrance = float(np.clip((20.0 - med_chroma) * 1.35, 6.0, 24.0))
    elif med_chroma > 32.0:
        vibrance = float(np.clip((30.0 - med_chroma) * 0.65, -12.0, 0.0))
    else:
        vibrance = float(np.clip((22.0 - med_chroma) * 0.6, -4.0, 12.0))

    # Subtle clarity pop for flat hazy images, keep negative/zero on close-up high-contrast portraits
    if iqr < 30.0:
        clarity = float(np.clip((32.0 - iqr) * 0.65, 4.0, 14.0))
    elif has_skin and skin_ratio > 0.16:
        clarity = -4.0
    else:
        clarity = 3.0

    # Ensure auto-color always makes a tasteful, visible commercial polish
    if (
        abs(temp) < 1.5
        and abs(exposure) < 0.05
        and abs(contrast) < 2.0
        and abs(shadows) < 2.0
    ):
        contrast = round(float(contrast + 8.0), 1)
        shadows = round(float(shadows + 10.0), 1)
        highlights = round(float(highlights - 8.0), 1)
        vibrance = round(float(max(vibrance, 8.0)), 1)

    # Human-readable Chinese scene diagnosis label for UI toast
    if is_backlit:
        scene_label = "逆光提亮 · 肤色校正"
    elif p98 > 93.0 and highlights <= -14.0:
        scene_label = "高光修复 · 质感增强"
    elif cast_a < -3.0 or abs(cast_b - 2.2) > 5.5:
        scene_label = "环境偏色中和 · 清透肤色"
    elif p50 < 44.0:
        scene_label = "暗光提亮 · 层次优化"
    else:
        scene_label = "通透影调 · 色彩增强"

    return {
        "temp": round(temp, 1),
        "tint": round(tint, 1),
        "exposure": round(exposure, 2),
        "contrast": round(contrast, 1),
        "highlights": round(highlights, 1),
        "shadows": round(shadows, 1),
        "whites": round(whites, 1),
        "blacks": round(blacks, 1),
        "vibrance": round(vibrance, 1),
        "clarity": round(clarity, 1),
        "sceneLabel": scene_label,
    }


def lut3d_to_strip_rgb(lut_3d: np.ndarray) -> np.ndarray:
    """Convert `(3, N, N, N)` [C, b, g, r] float32 LUT in [0, 1] to `(N, N*N, 3)` uint8 strip.

    Matches `frontend/src/engine/shaders.ts:sampleLut3D` (`x = b*33 + r, y = g`) bit-for-bit.
    """
    arr = np.clip(np.asarray(lut_3d, dtype=np.float32), 0.0, 1.0)
    if arr.ndim == 5:
        arr = arr[0]
    n = arr.shape[-1]
    hwc = np.transpose(arr, (2, 1, 3, 0)).reshape(n, n * n, 3)  # (g, b*n + r, rgb)
    return np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)


def lut3d_to_strip_png_data_url(lut_3d: np.ndarray) -> str:
    """Encode a 33^3 residual 3D LUT tensor to a lossless 1089x33 PNG base64 Data URL."""
    strip_rgb = lut3d_to_strip_rgb(lut_3d)
    strip_bgr = cv2.cvtColor(strip_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", strip_bgr)
    if not ok:
        raise RuntimeError("Failed to encode 1089x33 AI LUT strip PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def dual_lut3d_to_strip_png_data_url(lut_fg: np.ndarray, lut_bg: np.ndarray) -> str:
    """Encode foreground + background 33^3 3D LUT tensors into a 1089x66 PNG Data URL.

    Top 33 rows (`y in [0..32]`) store `lut_fg`, bottom 33 rows (`y in [33..65]`) store `lut_bg`,
    matching `ColorNet-Pro-Max` Phase P1 and PASS4 WebGL2 dual-LUT shader layout bit-for-bit.
    """
    fg_strip = lut3d_to_strip_rgb(lut_fg)
    bg_strip = lut3d_to_strip_rgb(lut_bg)
    dual_rgb = np.concatenate([fg_strip, bg_strip], axis=0)  # (66, 1089, 3)
    dual_bgr = cv2.cvtColor(dual_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", dual_bgr)
    if not ok:
        raise RuntimeError("Failed to encode 1089x66 dual AI LUT strip PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def tri_lut3d_to_strip_png_data_url(
    lut_skin: np.ndarray,
    lut_cloth: np.ndarray,
    lut_bg: np.ndarray,
) -> str:
    """Encode 3-zone `[skin, cloth, bg]` 33^3 3D LUT tensors into a 1089x99 PNG Data URL.

    Band layout matching ColorNet-Pro-Max v4 and PASS4 WebGL2 3-zone shader:
      - rows `0..32`  : `lut_skin`  (faceSkin / bodySkin / neck)
      - rows `33..65` : `lut_cloth` (clothes / hair / non-skin foreground)
      - rows `66..98` : `lut_bg`    (background)
    """
    skin_strip = lut3d_to_strip_rgb(lut_skin)
    cloth_strip = lut3d_to_strip_rgb(lut_cloth)
    bg_strip = lut3d_to_strip_rgb(lut_bg)
    tri_rgb = np.concatenate([skin_strip, cloth_strip, bg_strip], axis=0)  # (99, 1089, 3)
    tri_bgr = cv2.cvtColor(tri_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", tri_bgr)
    if not ok:
        raise RuntimeError("Failed to encode 1089x99 3-zone AI LUT strip PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _guard_colornet_pro_sliders(
    result: Dict[str, Any],
    small_rgb: np.ndarray,
    person_mask: Optional[np.ndarray],
    *,
    dual_lut: bool = False,
) -> Dict[str, Any]:
    """Prevent Stage 1b ColorNet-Pro from blowing out bright skin, flattening facial relief,
    or turning white highlights/skin chalky gray-white on bright backlit portraits.
    """
    lab = _rgb_to_lab_f32(small_rgb.astype(np.float32) / 255.0)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(A, B)

    skin_mask = _detect_skin_mask(small_rgb, lab)
    if person_mask is not None and person_mask.size > 0:
        sh, sw = small_rgb.shape[:2]
        pm = cv2.resize(
            np.clip(person_mask.astype(np.float32), 0.0, 1.0),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        person_skin = skin_mask & (pm > 0.30)
        if np.count_nonzero(person_skin) >= 24:
            skin_mask = person_skin

    has_skin = int(np.count_nonzero(skin_mask)) >= 24
    p95, p98 = [float(x) for x in np.percentile(L, [95, 98])]
    med_chroma = float(np.median(chroma))

    skin_l50 = 50.0
    skin_l90 = 70.0
    skin_iqr = 20.0
    skin_chroma = med_chroma
    if has_skin:
        sL = L[skin_mask]
        skin_l25, skin_l50, skin_l75, skin_l90 = [
            float(x) for x in np.percentile(sL, [25, 50, 75, 90])
        ]
        skin_iqr = skin_l75 - skin_l25
        skin_chroma = float(np.median(chroma[skin_mask]))

    # 1. Bright-skin & bright-scene positive exposure headroom guard (primarily for single-LUT Stage 1b)
    exp = float(result.get("exposure", 0.0))
    if exp > 0.0 and not dual_lut:
        cap = exp
        if has_skin and (skin_l50 >= 58.0 or skin_l90 >= 74.0):
            ev_by_p90 = max(0.08, (88.0 - skin_l90) / 24.0)
            ev_by_p50 = max(0.12, (74.0 - skin_l50) / 18.0)
            cap = min(cap, ev_by_p90, ev_by_p50)
        if p95 >= 84.0 and (not has_skin or skin_l50 >= 52.0):
            ev_by_scene = max(0.22, (96.0 - p95) / 18.0)
            cap = min(cap, ev_by_scene)
        result["exposure"] = round(min(exp, cap), 2)

    # 2. Avoid muddy gray-white ceiling from extreme negative highlights + negative whites
    hl = float(result.get("highlights", 0.0))
    wh = float(result.get("whites", 0.0))
    if hl < -28.0 and float(result["exposure"]) <= 0.35:
        floor_hl = -35.0 if p98 > 95.0 else -28.0
        result["highlights"] = round(max(hl, floor_hl), 1)
    if float(result.get("highlights", 0.0)) < -15.0 and wh < -10.0:
        result["whites"] = round(max(wh, -10.0), 1)

    # 3. Prevent negative vibrance from draining skin into chalky pale gray-white
    vb = float(result.get("vibrance", 0.0))
    if has_skin and vb < -3.5 and skin_chroma < 28.0 and med_chroma < 30.0:
        result["vibrance"] = -3.5

    # 4. Prevent negative contrast from flattening soft-lit facial 3D relief
    ct = float(result.get("contrast", 0.0))
    if has_skin and ct < -4.0 and skin_iqr < 14.0:
        result["contrast"] = -4.0

    return result


def _build_colornet_feeds(
    sess: Any,
    rgb: np.ndarray,
    person_mask: Optional[np.ndarray],
    zones_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    inputs = sess.get_inputs()
    in_names = [inp.name for inp in inputs]
    in_shape = inputs[0].shape if inputs else []
    input_size = (
        int(in_shape[2])
        if len(in_shape) >= 4 and isinstance(in_shape[2], int) and int(in_shape[2]) >= 64
        else _COLORNET_INPUT_SIZE
    )

    small = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    img_nchw = np.transpose(small.astype(np.float32) / 255.0, (2, 0, 1))[None, :, :, :].astype(
        np.float32
    )

    feeds: Dict[str, np.ndarray] = {in_names[0]: img_nchw}
    if len(in_names) >= 3:
        mask_shape = inputs[1].shape
        wants_3zone = len(mask_shape) >= 2 and isinstance(mask_shape[1], int) and int(mask_shape[1]) == 3

        if wants_3zone:
            z_tensor: Optional[np.ndarray] = None
            if zones_mask is not None and zones_mask.ndim == 3 and zones_mask.shape[0] == 3 and zones_mask.size > 0:
                fg_ratio = float(np.mean((1.0 - zones_mask[2]) > 0.2))
                if fg_ratio >= 0.005:
                    z_resized = np.stack(
                        [
                            cv2.resize(
                                np.clip(zones_mask[c].astype(np.float32), 0.0, 1.0),
                                (input_size, input_size),
                                interpolation=cv2.INTER_AREA,
                            )
                            for c in range(3)
                        ],
                        axis=0,
                    )
                    z_sum = np.maximum(z_resized.sum(axis=0, keepdims=True), 1e-6)
                    z_tensor = (z_resized / z_sum)[None, :, :, :].astype(np.float32)
            elif (
                person_mask is not None
                and person_mask.size > 0
                and float(np.mean(person_mask > 0.2)) >= 0.005
            ):
                pm_res = cv2.resize(
                    np.clip(person_mask.astype(np.float32), 0.0, 1.0),
                    (input_size, input_size),
                    interpolation=cv2.INTER_AREA,
                )
                lab_res = _rgb_to_lab_f32(small.astype(np.float32) / 255.0)
                skin_heur = _detect_skin_mask(small, lab_res).astype(np.float32)
                z_skin = np.clip(pm_res * skin_heur, 0.0, 1.0)
                z_bg = np.clip(1.0 - pm_res, 0.0, 1.0)
                z_cloth = np.clip(pm_res - z_skin, 0.0, 1.0)
                z_stack = np.stack([z_skin, z_cloth, z_bg], axis=0)
                z_sum = np.maximum(z_stack.sum(axis=0, keepdims=True), 1e-6)
                z_tensor = (z_stack / z_sum)[None, :, :, :].astype(np.float32)

            if z_tensor is not None:
                feeds[in_names[1]] = z_tensor
                feeds[in_names[2]] = np.ones((1, 1), dtype=np.float32)
            else:
                feeds[in_names[1]] = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
                feeds[in_names[2]] = np.zeros((1, 1), dtype=np.float32)
        else:
            use_mask = (
                person_mask is not None
                and person_mask.size > 0
                and float(np.mean(person_mask > 0.2)) >= 0.005
            )
            if use_mask and person_mask is not None:
                m_res = cv2.resize(
                    np.clip(person_mask.astype(np.float32), 0.0, 1.0),
                    (input_size, input_size),
                    interpolation=cv2.INTER_AREA,
                )
                feeds[in_names[1]] = m_res[None, None, :, :].astype(np.float32)
                feeds[in_names[2]] = np.ones((1, 1), dtype=np.float32)
            else:
                feeds[in_names[1]] = np.zeros((1, 1, input_size, input_size), dtype=np.float32)
                feeds[in_names[2]] = np.zeros((1, 1), dtype=np.float32)
    return small, feeds


def _guard_colornet_v4_highlights(
    result: Dict[str, Any],
    small_rgb: np.ndarray,
    person_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Surgical highlight & white-clothing clipping guard for ColorNet-Pro-Max v4 (3-zone).

    Preserves 100% of v4's learned filmic vibrance, clarity, temp, tint, contrast, and shadows,
    while smoothly capping excessive positive `exposure`, positive `whites`, and positive
    `highlights` ONLY when the input photo already has bright white clothing or bright skin near 255.
    Underexposed / dark photos remain completely untouched.
    """
    lab = _rgb_to_lab_f32(small_rgb.astype(np.float32) / 255.0)
    L = lab[:, :, 0]

    skin_mask = _detect_skin_mask(small_rgb, lab)
    if person_mask is not None and person_mask.size > 0:
        sh, sw = small_rgb.shape[:2]
        pm = cv2.resize(
            np.clip(person_mask.astype(np.float32), 0.0, 1.0),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        person_skin = skin_mask & (pm > 0.30)
        if np.count_nonzero(person_skin) >= 24:
            skin_mask = person_skin

    has_skin = int(np.count_nonzero(skin_mask)) >= 24
    p90, p95, p98 = [float(x) for x in np.percentile(L, [90, 95, 98])]

    skin_l50 = 50.0
    skin_l90 = 70.0
    if has_skin:
        sL = L[skin_mask]
        skin_l50, skin_l90 = [float(x) for x in np.percentile(sL, [50, 90])]

    # 1. Cap excessive positive exposure when skin or white highlights are already bright
    exp = float(result.get("exposure", 0.0))
    if exp > 0.0:
        cap = exp
        if has_skin and (skin_l50 >= 62.0 or skin_l90 >= 75.0):
            ev_by_p90 = max(0.10, (90.0 - skin_l90) / 22.0)
            ev_by_p50 = max(0.14, (76.0 - skin_l50) / 18.0)
            cap = min(cap, ev_by_p90, ev_by_p50)
        if p95 >= 84.0:
            # Allow modest extra lift if the subject's face is genuinely dark backlit
            backlit_bonus = 0.14 if (has_skin and skin_l50 < 52.0) else 0.0
            ev_by_scene = max(0.18, (96.0 - p95) / 16.0) + backlit_bonus
            cap = min(cap, ev_by_scene)
        exp = round(min(exp, cap), 2)
        result["exposure"] = exp

    # 2. Cap positive `whites` whenever effective white point is already near clipping
    #    (PASS4 applies whites AFTER the exposure highlight shoulder, so high +whites hard-clips!)
    eff_p95 = p95 + max(0.0, exp) * 18.0
    eff_p98 = p98 + max(0.0, exp) * 16.0
    wh = float(result.get("whites", 0.0))
    if wh > 0.0 and (eff_p98 >= 86.0 or eff_p95 >= 80.0):
        max_wh_p98 = max(0.0, (98.5 - eff_p98) * 1.6)
        max_wh_p95 = max(0.0, (94.0 - eff_p95) * 2.0)
        wh_cap = min(max_wh_p98, max_wh_p95)
        if p90 >= 86.0:
            # Large white clothing / high-key bright area (>=10% of frame) needs extra fold protection
            wh_cap = min(wh_cap, 4.0)
        result["whites"] = round(min(wh, wh_cap), 1)

    # 3. Avoid pushing already-near-255 highlights further up
    hl = float(result.get("highlights", 0.0))
    if eff_p98 >= 92.0 and hl > 0.0:
        result["highlights"] = 0.0
    elif eff_p95 >= 91.0 and exp >= 0.15 and hl > -10.0:
        result["highlights"] = -10.0

    return result


def _calibrate_v5_studio_style(result: Dict[str, Any]) -> Dict[str, Any]:
    """Give ColorNet-Pro-Max v5 Slot 4 (`AI 影棚质感`) crisp sculptural studio tonal separation.

    During v5 256px student distillation, slot 4 (`ppr10k_expert_a`) converged within ~0.7/255 MAE
    of slot 0 (`editorial_personal`). Applying a bounded, highlight-safe studio micro-tonal profile
    (richer shadow/black depth, clean neutral-cool WB, subtle highlight roll-off, clarity kept at 0.0)
    restores clear editorial-studio differentiation (~5-7/255 MAE) while preserving ~0% skin clipping.
    """
    exp = float(result.get("exposure", 0.0))
    con = float(result.get("contrast", 0.0))
    hl = float(result.get("highlights", 0.0))
    sh = float(result.get("shadows", 0.0))
    wh = float(result.get("whites", 0.0))
    bl = float(result.get("blacks", 0.0))
    tmp = float(result.get("temp", 0.0))
    vib = float(result.get("vibrance", 0.0))

    result["exposure"] = round(float(np.clip(exp - 0.08, -1.0, 2.5)), 2)
    result["contrast"] = round(float(np.clip(con + 18.0, -40.0, 24.0)), 1)
    result["highlights"] = round(float(np.clip(hl - 8.0, -35.0, 20.0)), 1)
    result["shadows"] = round(float(np.clip(sh - 14.0, -28.0, 40.0)), 1)
    result["whites"] = round(float(min(wh, -3.0)), 1)
    result["blacks"] = round(float(np.clip(bl - 14.0, -18.0, 35.0)), 1)
    result["temp"] = round(float(np.clip(tmp - 4.0, -60.0, 60.0)), 1)
    result["vibrance"] = round(float(np.clip(vib - 6.0, -28.0, 25.0)), 1)
    result["clarity"] = 0.0
    return result


def _build_colornet_style_result(
    sliders_vec: np.ndarray,
    *,
    small_rgb: np.ndarray,
    person_mask: Optional[np.ndarray],
    rule_params: Dict[str, Any],
    style_id: int,
    lut_fg: Optional[np.ndarray],
    lut_bg: Optional[np.ndarray],
    engine_name: str,
    lut_cloth: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    from core.model_manager import StrictModelUnavailableError

    sliders = np.asarray(sliders_vec, dtype=np.float32).reshape(-1)
    if sliders.size < len(_COLORNET_SLIDER_NAMES):
        raise StrictModelUnavailableError(
            "colornet_pro", f"Expected 10 sliders, got shape {sliders.shape}"
        )

    tri_lut = lut_fg is not None and lut_cloth is not None and lut_bg is not None
    dual_lut = (not tri_lut) and (lut_fg is not None and lut_bg is not None)

    is_v5 = engine_name == "colornet_promax_v5"
    slider_names = _COLORNET_TRI_ZONE_SLIDER_NAMES if tri_lut else _COLORNET_SLIDER_NAMES
    result: Dict[str, Any] = {}
    for idx, name in enumerate(slider_names):
        if name == "clarity" and is_v5:
            # ColorNet-Pro-Max v5 locks clarity=0.0 natively (at index 8) to guarantee 100% pore/sharpness retention
            result[name] = 0.0
        elif name == "clarity" and not tri_lut:
            # Stage 1b & v2 did not jointly train clarity; keep resolution-dependent rule clarity
            result[name] = rule_params[name]
        else:
            val = float(sliders[idx])
            if not np.isfinite(val):
                val = float(rule_params[name])
            if name == "exposure":
                val = float(np.clip(val, -3.0, 3.0))
                result[name] = round(val, 2)
            else:
                val = float(np.clip(val, -100.0, 100.0))
                result[name] = round(val, 1)

    # ColorNet-Pro-Max v5 has native 57-dim per-zone highlight telemetry & 0.0% clipping training,
    # so we preserve its exact calibrated sliders untouched (with studio tonal separation on slot 4).
    # v4 keeps its highlight headroom guard; 1-zone and 2-zone models keep Stage 1b/v2 guardrails.
    if tri_lut and is_v5:
        if int(style_id) == 4:
            _calibrate_v5_studio_style(result)
    elif tri_lut and not is_v5:
        _guard_colornet_v4_highlights(result, small_rgb, person_mask)
    elif not tri_lut:
        _guard_colornet_pro_sliders(result, small_rgb, person_mask, dual_lut=dual_lut)

    result["sceneLabel"] = rule_params["sceneLabel"]
    result["engine"] = engine_name
    result["style"] = int(style_id)
    if tri_lut and lut_fg is not None and lut_cloth is not None and lut_bg is not None:
        result["aiLutDataUrl"] = tri_lut3d_to_strip_png_data_url(lut_fg, lut_cloth, lut_bg)
        result["dualLut"] = False
        result["lutZones"] = 3
    elif dual_lut and lut_fg is not None and lut_bg is not None:
        result["aiLutDataUrl"] = dual_lut3d_to_strip_png_data_url(lut_fg, lut_bg)
        result["dualLut"] = True
        result["lutZones"] = 2
    elif lut_fg is not None:
        result["aiLutDataUrl"] = lut3d_to_strip_png_data_url(lut_fg)
        result["dualLut"] = False
        result["lutZones"] = 1
    else:
        result["aiLutDataUrl"] = None
        result["dualLut"] = False
        result["lutZones"] = 0
    return result


def _is_tri_zone_multistyle_outputs(outs: list[Any]) -> bool:
    return (
        len(outs) >= 4
        and np.asarray(outs[1]).ndim == 6
        and np.asarray(outs[2]).ndim == 6
        and np.asarray(outs[3]).ndim == 6
    )


def _resolve_tri_zone_engine_name(style: Optional[int] = None) -> str:
    from core.pro_models import pro_model_manager

    active_eng = pro_model_manager.active_variant_engine_name("colornet_pro", style=style)
    if active_eng in ("colornet_promax_v5", "colornet_promax_v4"):
        return active_eng
    return "colornet_promax_v4"


def compute_auto_color_promax_multistyle(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
    session: Optional[Any] = None,
) -> Dict[int, Dict[str, Any]]:
    """Run unified ColorNet-Pro-Max Multi-Style ONCE (v5/v4 5-style 3-zone or v2 3-style 2-zone)."""
    from core.model_manager import StrictModelUnavailableError
    from core.pro_models import pro_model_manager

    styles_order = pro_model_manager.colornet_multistyle_order()
    primary_style = styles_order[0]
    sess = (
        session
        if session is not None
        else pro_model_manager.require_session("colornet_pro", style=primary_style)
    )
    rule_params = compute_auto_color(rgb)
    small, feeds = _build_colornet_feeds(sess, rgb, person_mask, zones_mask=zones_mask)

    try:
        with pro_model_manager.lock_for("colornet_pro", style=primary_style):
            outs = sess.run(None, feeds)
    except Exception as exc:
        raise StrictModelUnavailableError("colornet_pro", f"ONNX inference failed: {exc}") from exc

    sliders_all = np.asarray(outs[0], dtype=np.float32)
    if sliders_all.ndim != 3 or len(outs) < 3:
        raise StrictModelUnavailableError(
            "colornet_pro",
            f"Expected multi-style outputs (sliders [B,S,10], lut bands...), got {len(outs)} outputs with shape {sliders_all.shape}",
        )

    is_tri = _is_tri_zone_multistyle_outputs(outs)
    tri_engine = _resolve_tri_zone_engine_name(style=primary_style) if is_tri else "colornet_promax"
    num_slots = int(sliders_all.shape[1])
    if len(styles_order) < num_slots:
        styles_order = tuple(range(num_slots))

    lut1_all = np.asarray(outs[1], dtype=np.float32)
    lut2_all = np.asarray(outs[2], dtype=np.float32)
    lut3_all = np.asarray(outs[3], dtype=np.float32) if is_tri else None

    results: Dict[int, Dict[str, Any]] = {}
    for slot_idx, style_id in enumerate(styles_order):
        if slot_idx >= num_slots:
            break
        if is_tri and lut3_all is not None:
            results[int(style_id)] = _build_colornet_style_result(
                sliders_all[0, slot_idx],
                small_rgb=small,
                person_mask=person_mask,
                rule_params=rule_params,
                style_id=int(style_id),
                lut_fg=lut1_all[0, slot_idx],
                lut_cloth=lut2_all[0, slot_idx],
                lut_bg=lut3_all[0, slot_idx],
                engine_name=tri_engine,
            )
        else:
            results[int(style_id)] = _build_colornet_style_result(
                sliders_all[0, slot_idx],
                small_rgb=small,
                person_mask=person_mask,
                rule_params=rule_params,
                style_id=int(style_id),
                lut_fg=lut1_all[0, slot_idx],
                lut_bg=lut2_all[0, slot_idx],
                engine_name="colornet_promax",
            )
    return results


def compute_auto_color_pro(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
    style: Optional[int] = None,
    session: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run ColorNet-Pro-Max v5/v4 (3-zone 5-style), v2 (dual FG/BG), or Stage 1b ColorNet-Pro."""
    from core.model_manager import StrictModelUnavailableError
    from core.pro_models import default_color_style, pro_model_manager

    resolved_style = default_color_style() if style is None else int(style)
    if resolved_style not in (0, 1, 2, 3, 4):
        resolved_style = default_color_style()

    sess = (
        session
        if session is not None
        else pro_model_manager.require_session("colornet_pro", style=resolved_style)
    )
    rule_params = compute_auto_color(rgb)
    small, feeds = _build_colornet_feeds(sess, rgb, person_mask, zones_mask=zones_mask)

    try:
        with pro_model_manager.lock_for("colornet_pro", style=resolved_style):
            outs = sess.run(None, feeds)
    except Exception as exc:
        raise StrictModelUnavailableError("colornet_pro", f"ONNX inference failed: {exc}") from exc

    raw_sliders = np.asarray(outs[0], dtype=np.float32)
    if raw_sliders.ndim == 3 and len(outs) >= 3:
        is_tri = _is_tri_zone_multistyle_outputs(outs)
        styles_order = pro_model_manager.colornet_multistyle_order()
        if resolved_style in styles_order:
            slot_idx = styles_order.index(resolved_style)
        else:
            slot_idx = 0
            resolved_style = styles_order[0]
        if is_tri:
            tri_engine = _resolve_tri_zone_engine_name(style=resolved_style)
            return _build_colornet_style_result(
                raw_sliders[0, slot_idx],
                small_rgb=small,
                person_mask=person_mask,
                rule_params=rule_params,
                style_id=resolved_style,
                lut_fg=np.asarray(outs[1], dtype=np.float32)[0, slot_idx],
                lut_cloth=np.asarray(outs[2], dtype=np.float32)[0, slot_idx],
                lut_bg=np.asarray(outs[3], dtype=np.float32)[0, slot_idx],
                engine_name=tri_engine,
            )
        return _build_colornet_style_result(
            raw_sliders[0, slot_idx],
            small_rgb=small,
            person_mask=person_mask,
            rule_params=rule_params,
            style_id=resolved_style,
            lut_fg=np.asarray(outs[1], dtype=np.float32)[0, slot_idx],
            lut_bg=np.asarray(outs[2], dtype=np.float32)[0, slot_idx],
            engine_name="colornet_promax",
        )

    # Single-style 3-zone or 2-zone or 1-zone fallback
    is_single_tri = (
        len(outs) >= 4
        and np.asarray(outs[1]).ndim == 5
        and np.asarray(outs[2]).ndim == 5
        and np.asarray(outs[3]).ndim == 5
    )
    if is_single_tri:
        tri_engine = _resolve_tri_zone_engine_name(style=resolved_style)
        return _build_colornet_style_result(
            raw_sliders[0],
            small_rgb=small,
            person_mask=person_mask,
            rule_params=rule_params,
            style_id=resolved_style,
            lut_fg=outs[1],
            lut_cloth=outs[2],
            lut_bg=outs[3],
            engine_name=tri_engine,
        )

    dual_lut = len(outs) >= 3 and np.asarray(outs[2]).ndim == 5
    return _build_colornet_style_result(
        raw_sliders[0],
        small_rgb=small,
        person_mask=person_mask,
        rule_params=rule_params,
        style_id=resolved_style,
        lut_fg=outs[1] if len(outs) >= 2 else None,
        lut_bg=outs[2] if dual_lut else None,
        engine_name="colornet_promax" if dual_lut else "colornet_pro",
    )


def compute_best_auto_color(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
    style: Optional[int] = None,
) -> Dict[str, Any]:
    """Use ColorNet-Pro-Max v4/v2 or Stage 1b ColorNet-Pro when active, else rule-based auto-color."""
    from core.pro_models import default_color_style, pro_model_manager

    fallback_style = default_color_style()
    resolved_style = fallback_style if style is None else int(style)
    if resolved_style not in (0, 1, 2, 3, 4):
        resolved_style = fallback_style

    if pro_model_manager.is_active("colornet_pro", style=resolved_style):
        return compute_auto_color_pro(
            rgb, person_mask=person_mask, zones_mask=zones_mask, style=resolved_style
        )
    # Fall back to default style (or 0) if caller requested a style whose weight isn't installed in auto mode
    for cand_style in (fallback_style, 0):
        if cand_style != resolved_style and pro_model_manager.is_active("colornet_pro", style=cand_style):
            return compute_auto_color_pro(
                rgb, person_mask=person_mask, zones_mask=zones_mask, style=cand_style
            )
    out = compute_auto_color(rgb)
    out["engine"] = "rule"
    return out


# ---------------------------------------------------------------------------
# Smart Per-Image Preset Recommendation (AI Custom Presets + Scene-Ranked Builtins)
# ---------------------------------------------------------------------------

# AI custom presets are pure neural color-grading looks (zero hidden smoothing or whitening):
# applying beauty before PASS4 double-brightens skin and blurs pores that ColorNet never saw.
# Beauty stays explicitly controlled via 美颜 tab or the dedicated "AI 一键精修" action.
_AI_STYLE_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "AI 通透",
        "subtitle": "AI 专属调色 · 清透平衡肤色与立体层次",
        "reason": "通透清亮 · 肤色自然",
        "previewGradient": "linear-gradient(135deg, #f3dfd2 0%, #d8a78c 55%, #5b4942 100%)",
        "beauty": {},
    },
    1: {
        "name": "AI 暖润",
        "subtitle": "AI 专属调色 · 柔和奶油暖调与细腻光感",
        "reason": "暖润柔和 · 奶油光感",
        "previewGradient": "linear-gradient(135deg, #f8e4cf 0%, #e5b794 55%, #845e49 100%)",
        "beauty": {},
    },
    2: {
        "name": "AI 质感",
        "subtitle": "AI 专属调色 · 饱满反差与胶片级通透光影",
        "reason": "质感立体 · 层次分明",
        "previewGradient": "linear-gradient(135deg, #e5d8cd 0%, #9b8c82 55%, #2f2c2d 100%)",
        "beauty": {},
    },
    # Pro-Max v2 dual-LUT style metadata (3=Pure Translucent, 4=Film)
    3: {
        "name": "AI 清透",
        "subtitle": "Pro-Max 商业清透双 LUT · 人物背景分离精调",
        "reason": "商业清透 · 零发灰",
        "previewGradient": "linear-gradient(135deg, #f6ebe3 0%, #dfbfb0 55%, #7b6660 100%)",
        "beauty": {},
    },
    4: {
        "name": "AI 胶片",
        "subtitle": "Pro-Max 自然胶片双 LUT · 温润肤色与电影感环境",
        "reason": "自然胶片 · 氛围浓郁",
        "previewGradient": "linear-gradient(135deg, #f0d7b5 0%, #c4926c 55%, #4e4138 100%)",
        "beauty": {},
    },
}

# ColorNet-Pro-Max v4 5-in-1 3-Zone ([skin, cloth, bg]) Commercial Style Metadata
_AI_V4_STYLE_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "AI 清透",
        "subtitle": "Pro-Max v4 三区清透 · 肤色衣物背景独立精调",
        "reason": "商业清透 · 三区精调",
        "previewGradient": "linear-gradient(135deg, #f7ece4 0%, #e1bfb0 55%, #75635d 100%)",
        "beauty": {},
    },
    1: {
        "name": "AI 富士负片",
        "subtitle": "Pro-Max v4 富士经典负片 · 克制影调与高级质感",
        "reason": "富士经典负片 · 高级克制",
        "previewGradient": "linear-gradient(135deg, #d8d3c8 0%, #869896 55%, #374345 100%)",
        "beauty": {},
    },
    2: {
        "name": "AI 奶油胶片",
        "subtitle": "Pro-Max v4 柯达 Portra 400+ · 暖润奶油肤色",
        "reason": "奶油胶片 · 暖润肤色",
        "previewGradient": "linear-gradient(135deg, #f9e6cf 0%, #dfae84 55%, #7b5740 100%)",
        "beauty": {},
    },
    3: {
        "name": "AI 日系空气",
        "subtitle": "Pro-Max v4 富士 400H · 清新空气感与通透青绿",
        "reason": "日系空气感 · 清新通透",
        "previewGradient": "linear-gradient(135deg, #edf3ef 0%, #b7d2c6 55%, #5d7c74 100%)",
        "beauty": {},
    },
    4: {
        "name": "AI 影棚质感",
        "subtitle": "Pro-Max v4 影棚精修 · 扎实立体光影与精准白平衡",
        "reason": "影棚质感 · 立体光影",
        "previewGradient": "linear-gradient(135deg, #e7dcd3 0%, #a59489 55%, #312d2f 100%)",
        "beauty": {},
    },
}

# ColorNet-Pro-Max v5 5-in-1 3-Zone ([skin, cloth, bg]) 3-Layer Distilled Style Metadata
_AI_V5_STYLE_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "AI 清透",
        "subtitle": "Pro-Max v5 三区清透 · 零过曝高光滚降与原生毛孔锐度",
        "reason": "商业清透 · 零过曝通透",
        "previewGradient": "linear-gradient(135deg, #f7ece4 0%, #e1bfb0 55%, #75635d 100%)",
        "beauty": {},
    },
    1: {
        "name": "AI 富士负片",
        "subtitle": "Pro-Max v5 富士经典负片 · 克制影调与高级胶片质感",
        "reason": "富士经典负片 · 高级克制",
        "previewGradient": "linear-gradient(135deg, #d8d3c8 0%, #869896 55%, #374345 100%)",
        "beauty": {},
    },
    2: {
        "name": "AI 奶油胶片",
        "subtitle": "Pro-Max v5 柯达 Portra 400+ · 暖润奶油肤色与自然高光",
        "reason": "奶油胶片 · 暖润肤色",
        "previewGradient": "linear-gradient(135deg, #f9e6cf 0%, #dfae84 55%, #7b5740 100%)",
        "beauty": {},
    },
    3: {
        "name": "AI 日系空气",
        "subtitle": "Pro-Max v5 富士 400H · 清新空气感与通透青绿",
        "reason": "日系空气感 · 清新通透",
        "previewGradient": "linear-gradient(135deg, #edf3ef 0%, #b7d2c6 55%, #5d7c74 100%)",
        "beauty": {},
    },
    4: {
        "name": "AI 影棚质感",
        "subtitle": "Pro-Max v5 影棚精修 · 扎实立体光影与精准白平衡",
        "reason": "影棚质感 · 立体光影",
        "previewGradient": "linear-gradient(135deg, #e7dcd3 0%, #a59489 55%, #312d2f 100%)",
        "beauty": {},
    },
}


def analyze_scene_profile(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Extract fast lighting, color-distribution, and portrait-framing cues for preset recommendation."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 256.0 / max(h, w))
    sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    rgb_f = small.astype(np.float32) / 255.0
    lab = _rgb_to_lab_f32(rgb_f)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(A, B)

    skin_mask = _detect_skin_mask(small, lab)
    skin_ratio = float(np.mean(skin_mask))

    if person_mask is not None and person_mask.size > 0:
        pm_small = cv2.resize(
            np.clip(person_mask.astype(np.float32), 0.0, 1.0),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        person_ratio = float(np.mean(pm_small > 0.35))
        bg_mask = pm_small <= 0.25
    else:
        person_ratio = min(1.0, skin_ratio * 3.2)
        bg_mask = ~skin_mask

    has_portrait = person_ratio >= 0.08 or skin_ratio >= 0.025
    is_closeup = skin_ratio >= 0.12 or person_ratio >= 0.38

    p10, p25, p50, p75, p90, p98 = [float(x) for x in np.percentile(L, [10, 25, 50, 75, 90, 98])]
    iqr = p75 - p25
    med_chroma = float(np.median(chroma))

    skin_l = float(np.median(L[skin_mask])) if np.count_nonzero(skin_mask) > 24 else p50
    bg_l = float(np.median(L[bg_mask])) if np.count_nonzero(bg_mask) > 64 else p50
    is_backlit = has_portrait and (bg_l - skin_l > 11.0 or (p90 > 82.0 and skin_l < 58.0))
    is_low_light = p50 < 40.0
    is_high_key = p50 > 64.0 and p10 > 24.0
    is_monochrome = med_chroma < 4.5

    # Hue distribution on non-skin / background pixels (OpenCV HSV H in 0..179 -> deg = H*2)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue_deg = hsv[:, :, 0].astype(np.float32) * 2.0
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    non_skin = ~skin_mask
    non_skin_count = max(1, int(np.count_nonzero(non_skin)))

    green_foliage = float(
        np.count_nonzero(non_skin & (hue_deg >= 62.0) & (hue_deg <= 165.0) & (sat >= 0.18) & (val >= 0.14))
    ) / non_skin_count
    blue_cool = float(
        np.count_nonzero(non_skin & (hue_deg >= 188.0) & (hue_deg <= 258.0) & (sat >= 0.16) & (val >= 0.15))
    ) / non_skin_count
    warm_gold = float(
        np.count_nonzero(non_skin & (hue_deg >= 14.0) & (hue_deg <= 54.0) & (sat >= 0.24) & (val >= 0.28))
    ) / non_skin_count
    neon_accent = float(
        np.count_nonzero(
            (val >= 0.55) & (sat >= 0.48) & ((hue_deg >= 270.0) | (hue_deg <= 18.0) | ((hue_deg >= 175.0) & (hue_deg <= 235.0)))
        )
    ) / max(1, sw * sh)
    is_night_neon = is_low_light and (neon_accent >= 0.025 or blue_cool >= 0.18)

    neutral_mask = (L > 18.0) & (L < 93.0) & (chroma < np.percentile(chroma, 55)) & non_skin
    cast_b = float(np.median(B[neutral_mask])) if np.count_nonzero(neutral_mask) > 48 else float(np.mean(B))

    tags: list[str] = []
    if has_portrait:
        tags.append("人像特写" if is_closeup else "人像")
    if is_backlit:
        tags.append("逆光")
    if is_night_neon:
        tags.append("夜景氛围")
    elif is_low_light:
        tags.append("暗光")
    elif is_high_key:
        tags.append("高调明亮")
    if green_foliage >= 0.16:
        tags.append("户外森系")
    elif warm_gold >= 0.18:
        tags.append("暖阳光感")
    elif blue_cool >= 0.20:
        tags.append("冷调环境")
    if is_monochrome:
        tags.append("低饱和极简")

    if is_monochrome:
        summary = "极简光影人像" if has_portrait else "极简高反差影调"
    elif is_backlit:
        summary = "逆光暖调人像" if warm_gold >= 0.12 else "逆光人像"
    elif is_night_neon:
        summary = "夜景氛围人像" if has_portrait else "城市夜景光影"
    elif green_foliage >= 0.16:
        summary = "户外森系人像" if has_portrait else "森系自然风光"
    elif warm_gold >= 0.18:
        summary = "暖阳光感人像" if has_portrait else "日落暖调风光"
    elif blue_cool >= 0.20 and p50 < 54.0:
        summary = "蓝调冷色人像" if has_portrait else "蓝调冷色风光"
    elif is_high_key and has_portrait:
        summary = "清透高调人像"
    elif is_low_light:
        summary = "室内暗光人像" if has_portrait else "暗调氛围光影"
    elif is_closeup:
        summary = "质感人像特写"
    elif has_portrait:
        summary = "自然柔和人像"
    else:
        summary = "自然层次光影"

    return {
        "lumaMedian": round(p50, 1),
        "lumaP10": round(p10, 1),
        "lumaP90": round(p90, 1),
        "lumaP98": round(p98, 1),
        "iqr": round(iqr, 1),
        "medChroma": round(med_chroma, 1),
        "castB": round(cast_b, 2),
        "skinRatio": round(skin_ratio, 4),
        "personRatio": round(person_ratio, 4),
        "hasPortrait": has_portrait,
        "isCloseUp": is_closeup,
        "isBacklit": is_backlit,
        "isLowLight": is_low_light,
        "isNightNeon": is_night_neon,
        "isHighKey": is_high_key,
        "isMonochrome": is_monochrome,
        "greenFoliage": round(green_foliage, 4),
        "blueCool": round(blue_cool, 4),
        "warmGold": round(warm_gold, 4),
        "sceneSummary": summary,
        "sceneTags": tags[:4],
    }


def rank_builtin_presets(profile: Dict[str, Any], top_k: int = 2) -> list[Dict[str, Any]]:
    """Score non-overlapping stylistic built-in presets (film/mood/bw) against the scene profile
    and pick diverse top-K complements so recommended fixed filters never duplicate AI portrait looks.
    """
    has_p = bool(profile["hasPortrait"])
    closeup = bool(profile["isCloseUp"])
    backlit = bool(profile["isBacklit"])
    low_light = bool(profile["isLowLight"])
    night_neon = bool(profile["isNightNeon"])
    high_key = bool(profile["isHighKey"])
    mono = bool(profile["isMonochrome"])
    green = float(profile["greenFoliage"])
    blue = float(profile["blueCool"])
    warm = float(profile["warmGold"])
    iqr = float(profile["iqr"])
    chroma = float(profile["medChroma"])

    # (preset_id, category, score, reason) — stylistic complements only (film / mood / bw)
    scored: list[tuple[str, str, float, str]] = [
        (
            "film-portra400",
            "film",
            0.50
            + (0.16 if has_p else 0.08)
            + (0.20 if backlit or warm > 0.14 else 0.0)
            + (0.10 if 40 <= float(profile["lumaMedian"]) <= 68 else 0.0),
            "适配暖调人像胶片" if has_p else "经典柯达负片",
        ),
        (
            "film-fuji400h",
            "film",
            0.44
            + (0.28 if green > 0.14 else 0.0)
            + (0.14 if high_key else 0.0)
            + (0.10 if has_p else 0.06),
            "适配户外青绿胶片",
        ),
        (
            "film-classicchrome",
            "film",
            0.42
            + (0.22 if not has_p else 0.02)
            + (0.18 if chroma < 16.0 else 0.0)
            + (0.14 if iqr > 44.0 else 0.0),
            "适配纪实质感影调",
        ),
        (
            "film-cinestill800t",
            "film",
            0.34
            + (0.48 if night_neon else (0.34 if low_light else -0.10))
            + (0.12 if blue > 0.14 else 0.0),
            "适配夜景电影灯光",
        ),
        (
            "mood-hkwarm",
            "mood",
            0.38
            + (0.26 if low_light else 0.0)
            + (0.22 if warm > 0.14 else 0.0)
            + (0.10 if has_p else 0.05),
            "适配复古暖调氛围",
        ),
        (
            "mood-sunsetgold",
            "mood",
            0.38
            + (0.36 if warm > 0.16 else 0.0)
            + (0.26 if backlit else 0.0)
            + (0.08 if not low_light else -0.08),
            "适配逆光日落暖阳",
        ),
        (
            "mood-darkforest",
            "mood",
            0.32
            + (0.46 if green > 0.16 else (-0.12 if green < 0.05 else 0.0))
            + (0.12 if not high_key else -0.06),
            "适配森系深绿环境",
        ),
        (
            "mood-bluehour",
            "mood",
            0.34
            + (0.38 if blue > 0.18 else 0.0)
            + (0.24 if low_light or night_neon else 0.0),
            "适配蓝调冷色氛围",
        ),
        (
            "bw-soft",
            "bw",
            0.28 + (0.42 if mono else 0.0) + (0.14 if closeup and iqr < 38 else 0.0),
            "适配柔和黑白人像",
        ),
        (
            "bw-contrast",
            "bw",
            0.26 + (0.46 if mono else 0.0) + (0.22 if iqr > 48 else 0.0) + (0.10 if low_light else 0.0),
            "适配高反差戏剧光影",
        ),
        (
            "bw-silver",
            "bw",
            0.26 + (0.40 if mono else 0.0) + (0.16 if not has_p and chroma < 14 else 0.0),
            "适配银盐纪实颗粒",
        ),
    ]

    # Pick top_k with gentle category diversity so recommendations offer varied looks
    remaining = list(scored)
    picked: list[Dict[str, Any]] = []
    used_cats: Dict[str, int] = {}

    while remaining and len(picked) < max(1, top_k):
        best_idx = 0
        best_eff = -1e9
        for idx, (_pid, cat, base_score, _reason) in enumerate(remaining):
            penalty = used_cats.get(cat, 0) * 0.14
            eff = base_score - penalty
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        pid, cat, base_score, reason = remaining.pop(best_idx)
        used_cats[cat] = used_cats.get(cat, 0) + 1
        picked.append(
            {
                "id": pid,
                "score": round(max(0.0, min(1.0, base_score)), 3),
                "reason": reason,
            }
        )
    return picked


def _rank_ai_styles_for_profile(
    styles: list[int],
    profile: Dict[str, Any],
    *,
    is_v4: bool = False,
) -> list[int]:
    """Order available neural styles so the best-fitting style for this photo appears first."""
    has_p = bool(profile["hasPortrait"])
    closeup = bool(profile["isCloseUp"])
    backlit = bool(profile["isBacklit"])
    low_light = bool(profile["isLowLight"])
    high_key = bool(profile["isHighKey"])
    green = float(profile["greenFoliage"])
    warm = float(profile["warmGold"])
    iqr = float(profile["iqr"])
    chroma = float(profile["medChroma"])

    if is_v4:
        def score_v4(s: int) -> float:
            if s == 0:  # 0_editorial_translucent (primary 3-zone commercial editorial)
                return 0.96 + (0.08 if has_p else -0.02) + (0.05 if backlit or high_key else 0.0)
            if s == 2:  # 2_kodak_portra_creamy (warm golden / portrait film)
                return 0.87 + (0.12 if warm > 0.14 or backlit or closeup else 0.0)
            if s == 3:  # 3_fuji_400h_japanese_airy (outdoor foliage / high-key airy)
                return 0.86 + (0.14 if green > 0.14 or high_key else 0.0)
            if s == 1:  # 1_fuji_classic_chrome (editorial muted / street / high contrast)
                return 0.84 + (0.14 if (not has_p) or low_light or iqr > 44.0 or chroma < 16.0 else 0.0)
            if s == 4:  # 4_studio_robust (studio / close-up / indoor)
                return 0.83 + (0.12 if closeup or (low_light and has_p) else 0.0)
            return 0.5

        return sorted(styles, key=score_v4, reverse=True)

    def score_style(s: int) -> float:
        if s == 3:  # Pro-Max Pure Translucent (primary commercial portrait)
            return 0.95 + (0.10 if has_p else -0.05) + (0.05 if high_key or backlit else 0.0)
        if s == 4:  # Pro-Max Film
            return 0.86 + (0.14 if warm > 0.15 or low_light else 0.0)
        if s == 0:  # ColorNet-Pro Expert A (balanced luminous)
            return 0.88 + (0.08 if backlit or high_key else 0.0)
        if s == 1:  # ColorNet-Pro Expert B (soft warm)
            return 0.84 + (0.12 if closeup or warm > 0.14 else 0.0)
        if s == 2:  # ColorNet-Pro Expert C (crisp dimensional)
            return 0.82 + (0.12 if (not has_p) or iqr < 34.0 or low_light else 0.0)
        return 0.5

    return sorted(styles, key=score_style, reverse=True)


def compute_preset_recommendations(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Generate per-image AI custom presets + scene-ranked stylistic built-in complements."""
    from core.pro_models import pro_model_manager

    if person_mask is None and zones_mask is not None and zones_mask.ndim == 3 and zones_mask.shape[0] == 3:
        person_mask = np.clip(1.0 - zones_mask[2].astype(np.float32), 0.0, 1.0)

    profile = analyze_scene_profile(rgb, person_mask=person_mask)
    has_portrait = bool(profile["hasPortrait"])
    builtin_recs = rank_builtin_presets(profile, top_k=2)

    active_styles = pro_model_manager.available_color_styles()
    active_engine_name = pro_model_manager.active_variant_engine_name("colornet_pro") or ""
    is_v5 = active_engine_name == "colornet_promax_v5"
    is_v4 = active_engine_name == "colornet_promax_v4"
    is_tri_style = is_v5 or is_v4
    ordered_styles = _rank_ai_styles_for_profile(active_styles, profile, is_v4=is_tri_style)

    custom_presets: list[Dict[str, Any]] = []
    engine_used = "rule"

    if ordered_styles:
        use_multistyle = pro_model_manager.is_colornet_multistyle_active()
        precomputed: Dict[int, Dict[str, Any]] = (
            compute_auto_color_promax_multistyle(
                rgb, person_mask=person_mask, zones_mask=zones_mask
            )
            if use_multistyle
            else {}
        )
        engine_used = (
            "colornet_promax_v5"
            if is_v5
            else (
                "colornet_promax_v4"
                if is_v4
                else ("colornet_promax" if use_multistyle else "colornet_pro")
            )
        )
        style_profiles = (
            _AI_V5_STYLE_PROFILES
            if is_v5
            else (_AI_V4_STYLE_PROFILES if is_v4 else _AI_STYLE_PROFILES)
        )
        for rank_idx, style_id in enumerate(ordered_styles):
            res = (
                precomputed[style_id]
                if style_id in precomputed
                else compute_auto_color_pro(
                    rgb, person_mask=person_mask, zones_mask=zones_mask, style=style_id
                )
            )
            meta = style_profiles.get(style_id, style_profiles[0])
            color_dict = {name: res[name] for name in _COLORNET_SLIDER_NAMES if name in res}
            custom_presets.append(
                {
                    "id": f"ai-rec-s{style_id}",
                    "name": meta["name"],
                    "subtitle": f"{meta['subtitle']}（{res['sceneLabel']}）",
                    "reason": res["sceneLabel"] if rank_idx == 0 else meta["reason"],
                    "badge": "最佳" if rank_idx == 0 else "AI",
                    "style": style_id,
                    "engine": res.get("engine", engine_used),
                    "dualLut": bool(res.get("dualLut", False)),
                    "lutZones": int(res.get("lutZones", 2 if res.get("dualLut") else 1)),
                    "previewGradient": meta["previewGradient"],
                    "color": color_dict,
                    "aiLutDataUrl": res.get("aiLutDataUrl"),
                    "lutIntensity": 100,
                    "beauty": dict(meta["beauty"]) if has_portrait else {},
                }
            )
    else:
        # Clean rule-based fallback when Pro weights are absent (e.g., CPU/test mode)
        base = compute_auto_color(rgb)
        base_color = {name: base[name] for name in _COLORNET_SLIDER_NAMES if name in base}
        warm_color = {
            **base_color,
            "temp": round(float(np.clip(float(base_color["temp"]) + 7.0, -45.0, 45.0)), 1),
            "contrast": round(float(np.clip(float(base_color["contrast"]) - 4.0, -30.0, 30.0)), 1),
            "shadows": round(float(np.clip(float(base_color["shadows"]) + 6.0, -30.0, 50.0)), 1),
        }
        custom_presets.append(
            {
                "id": "ai-rec-rule-0",
                "name": "AI 通透",
                "subtitle": f"智能光影校正 · {base['sceneLabel']}",
                "reason": str(base["sceneLabel"]),
                "badge": "最佳",
                "style": 0,
                "engine": "rule",
                "dualLut": False,
                "lutZones": 0,
                "previewGradient": _AI_STYLE_PROFILES[0]["previewGradient"],
                "color": base_color,
                "aiLutDataUrl": None,
                "lutIntensity": 0,
                "beauty": dict(_AI_STYLE_PROFILES[0]["beauty"]) if has_portrait else {},
            }
        )
        custom_presets.append(
            {
                "id": "ai-rec-rule-1",
                "name": "AI 暖润",
                "subtitle": f"柔和暖调光影 · {base['sceneLabel']}",
                "reason": "暖润柔和 · 层次自然",
                "badge": "AI",
                "style": 1,
                "engine": "rule",
                "dualLut": False,
                "lutZones": 0,
                "previewGradient": _AI_STYLE_PROFILES[1]["previewGradient"],
                "color": warm_color,
                "aiLutDataUrl": None,
                "lutIntensity": 0,
                "beauty": dict(_AI_STYLE_PROFILES[1]["beauty"]) if has_portrait else {},
            }
        )

    return {
        "sceneSummary": profile["sceneSummary"],
        "sceneTags": profile["sceneTags"],
        "hasPortrait": has_portrait,
        "engine": engine_used,
        "customPresets": custom_presets,
        "builtinRecommendations": builtin_recs,
    }
