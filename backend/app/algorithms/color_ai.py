"""Strict ColorNet-Pro-Max v5 AI Auto Color & Preset Recommendation Engine (Zero-Fallback).

Runs ONLY `colornet_promax_v5_multistyle_3zone.fp16.onnx` (256px single-pass 5-style [0..4],
10 sliders + 3-zone [skin/cloth/bg] 33^3 3D LUT). All legacy v1/v2/v4 models and OpenCV rule-based
auto-color fallbacks have been permanently removed; missing/failed weights raise HTTP 503.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import cv2
import numpy as np

# Exact 10-slider output order of ColorNet-Pro-Max v5 ONNX: [8]=clarity (locked 0.0), [9]=vibrance.
_COLORNET_SLIDER_NAMES = (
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
_COLORNET_INPUT_SIZE = 256
_COLORNET_V5_ENGINE = "colornet_promax_v5"


def _rgb_to_lab_f32(rgb_01: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] array (..., 3) to perceptual CIE L*a*b*."""
    orig_shape = rgb_01.shape
    flat = rgb_01.reshape(-1, 1, 3).astype(np.float32)
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
    return lab.reshape(orig_shape)


def _detect_skin_mask(rgb_u8: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Lightweight YCrCb + Lab skin mask used for UI scene diagnosis labels & ranking cues."""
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


def classify_scene_label(rgb: np.ndarray) -> str:
    """Classify lighting condition into a concise Chinese scene label for UI badges/toasts."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 256.0 / max(h, w))
    small = cv2.resize(
        rgb, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    lab = _rgb_to_lab_f32(small.astype(np.float32) / 255.0)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(A, B)

    skin_mask = _detect_skin_mask(small, lab)
    has_skin = float(np.mean(skin_mask)) >= 0.018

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

    p50, p90, p98 = [float(x) for x in np.percentile(L, [50, 90, 98])]
    skin_l = float(np.median(L[skin_mask])) if has_skin else p50
    bg_l = float(np.median(L[~skin_mask])) if has_skin and np.count_nonzero(~skin_mask) > 64 else p50
    is_backlit = has_skin and (bg_l - skin_l > 11.0 or (p90 > 82.0 and skin_l < 58.0))

    if is_backlit:
        return "逆光提亮 · 肤色校正"
    if p98 > 93.0:
        return "高光修复 · 质感增强"
    if cast_a < -3.0 or abs(cast_b - 2.2) > 5.5:
        return "环境偏色中和 · 清透肤色"
    if p50 < 44.0:
        return "暗光提亮 · 层次优化"
    return "通透影调 · 色彩增强"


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


def tri_lut3d_to_strip_png_data_url(
    lut_skin: np.ndarray,
    lut_cloth: np.ndarray,
    lut_bg: np.ndarray,
) -> str:
    """Encode 3-zone `[skin, cloth, bg]` 33^3 3D LUT tensors into a 1089x99 PNG Data URL."""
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


def _build_colornet_feeds(
    sess: Any,
    rgb: np.ndarray,
    person_mask: Optional[np.ndarray] = None,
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
    return small, feeds


def _calibrate_v5_studio_style(result: Dict[str, Any]) -> Dict[str, Any]:
    """Give ColorNet-Pro-Max v5 Slot 4 (`AI 影棚质感`) crisp sculptural studio tonal separation."""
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
    scene_label: str,
    style_id: int,
    lut_skin: np.ndarray,
    lut_cloth: np.ndarray,
    lut_bg: np.ndarray,
) -> Dict[str, Any]:
    from core.model_manager import StrictModelUnavailableError

    sliders = np.asarray(sliders_vec, dtype=np.float32).reshape(-1)
    if sliders.size < len(_COLORNET_SLIDER_NAMES):
        raise StrictModelUnavailableError(
            "colornet_pro", f"Expected 10 sliders, got shape {sliders.shape}"
        )

    result: Dict[str, Any] = {}
    for idx, name in enumerate(_COLORNET_SLIDER_NAMES):
        if name == "clarity":
            # ColorNet-Pro-Max v5 locks clarity=0.0 natively (index 8) for 100% pore/sharpness retention
            result[name] = 0.0
            continue
        val = float(sliders[idx])
        if not np.isfinite(val):
            val = 0.0
        if name == "exposure":
            result[name] = round(float(np.clip(val, -3.0, 3.0)), 2)
        else:
            result[name] = round(float(np.clip(val, -100.0, 100.0)), 1)

    if int(style_id) == 4:
        _calibrate_v5_studio_style(result)

    result["sceneLabel"] = scene_label
    result["engine"] = _COLORNET_V5_ENGINE
    result["style"] = int(style_id)
    result["aiLutDataUrl"] = tri_lut3d_to_strip_png_data_url(lut_skin, lut_cloth, lut_bg)
    result["dualLut"] = False
    result["lutZones"] = 3
    return result


def compute_auto_color_promax_multistyle(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
    session: Optional[Any] = None,
) -> Dict[int, Dict[str, Any]]:
    """Strictly run ColorNet-Pro-Max v5 5-style 3-zone ONNX ONCE (zero fallback)."""
    from core.model_manager import StrictModelUnavailableError
    from core.pro_models import pro_model_manager

    styles_order = pro_model_manager.colornet_multistyle_order()
    sess = session if session is not None else pro_model_manager.require_session("colornet_pro")
    scene_label = classify_scene_label(rgb)
    _, feeds = _build_colornet_feeds(sess, rgb, person_mask, zones_mask=zones_mask)

    try:
        with pro_model_manager.lock_for("colornet_pro"):
            outs = sess.run(None, feeds)
    except Exception as exc:
        raise StrictModelUnavailableError("colornet_pro", f"ONNX inference failed: {exc}") from exc

    sliders_all = np.asarray(outs[0], dtype=np.float32)
    if (
        len(outs) < 4
        or sliders_all.ndim != 3
        or np.asarray(outs[1]).ndim != 6
        or np.asarray(outs[2]).ndim != 6
        or np.asarray(outs[3]).ndim != 6
    ):
        raise StrictModelUnavailableError(
            "colornet_pro",
            f"Expected ColorNet v5 5-style 3-zone outputs, got {len(outs)} outputs (sliders shape {sliders_all.shape})",
        )

    lut_skin_all = np.asarray(outs[1], dtype=np.float32)
    lut_cloth_all = np.asarray(outs[2], dtype=np.float32)
    lut_bg_all = np.asarray(outs[3], dtype=np.float32)
    num_slots = int(sliders_all.shape[1])

    results: Dict[int, Dict[str, Any]] = {}
    for slot_idx, style_id in enumerate(styles_order):
        if slot_idx >= num_slots:
            break
        results[int(style_id)] = _build_colornet_style_result(
            sliders_all[0, slot_idx],
            scene_label=scene_label,
            style_id=int(style_id),
            lut_skin=lut_skin_all[0, slot_idx],
            lut_cloth=lut_cloth_all[0, slot_idx],
            lut_bg=lut_bg_all[0, slot_idx],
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
    """Strictly run ColorNet-Pro-Max v5 and return the requested style (zero fallback)."""
    from core.pro_models import default_color_style

    resolved_style = default_color_style() if style is None else int(style)
    if resolved_style not in (0, 1, 2, 3, 4):
        resolved_style = default_color_style()

    all_styles = compute_auto_color_promax_multistyle(
        rgb, person_mask=person_mask, zones_mask=zones_mask, session=session
    )
    return all_styles[resolved_style]


def compute_best_auto_color(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
    style: Optional[int] = None,
) -> Dict[str, Any]:
    """Strictly invoke ColorNet-Pro-Max v5 (rule-based fallback permanently removed)."""
    return compute_auto_color_pro(
        rgb, person_mask=person_mask, zones_mask=zones_mask, style=style
    )


# ---------------------------------------------------------------------------
# Smart Per-Image Preset Recommendation (ColorNet-Pro-Max v5 5-Style + Scene Ranking)
# ---------------------------------------------------------------------------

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
    """Extract fast lighting, color-distribution, and portrait-framing cues for preset ranking."""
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
            (val >= 0.55)
            & (sat >= 0.48)
            & ((hue_deg >= 270.0) | (hue_deg <= 18.0) | ((hue_deg >= 175.0) & (hue_deg <= 235.0)))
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
        summary = "暖阳氛围人像" if has_portrait else "暖阳日落光影"
    elif is_high_key:
        summary = "清透高调人像" if has_portrait else "清透明亮画面"
    elif is_low_light:
        summary = "室内暗光人像" if has_portrait else "暗调氛围光影"
    elif has_portrait:
        summary = "人像特写" if is_closeup else "自然光人像"
    else:
        summary = "日常光影画面"

    return {
        "hasPortrait": has_portrait,
        "isCloseUp": is_closeup,
        "isBacklit": is_backlit,
        "isLowLight": is_low_light,
        "isNightNeon": is_night_neon,
        "isHighKey": is_high_key,
        "isMonochrome": is_monochrome,
        "greenFoliage": round(green_foliage, 3),
        "blueCool": round(blue_cool, 3),
        "warmGold": round(warm_gold, 3),
        "lumaMedian": round(p50, 1),
        "lumaP98": round(p98, 1),
        "iqr": round(iqr, 1),
        "medChroma": round(med_chroma, 1),
        "castB": round(cast_b, 1),
        "sceneSummary": summary,
        "sceneTags": tags[:4] or ["自然光"],
    }


def rank_builtin_presets(profile: Dict[str, Any], top_k: int = 2) -> list[Dict[str, Any]]:
    """Score non-overlapping stylistic built-in presets (film/mood/bw) against the scene profile."""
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

    remaining = list(scored)
    picked: list[Dict[str, Any]] = []
    used_cats: Dict[str, int] = {}

    while remaining and len(picked) < max(1, top_k):
        best_idx = 0
        best_eff = -1e9
        for idx, (_pid, cat, base_score, _reason) in enumerate(remaining):
            eff = base_score - used_cats.get(cat, 0) * 0.14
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


def _rank_ai_styles_for_profile(styles: list[int], profile: Dict[str, Any]) -> list[int]:
    """Order the 5 ColorNet-Pro-Max v5 styles so the best-fitting style for this photo appears first."""
    has_p = bool(profile["hasPortrait"])
    closeup = bool(profile["isCloseUp"])
    backlit = bool(profile["isBacklit"])
    low_light = bool(profile["isLowLight"])
    high_key = bool(profile["isHighKey"])
    green = float(profile["greenFoliage"])
    warm = float(profile["warmGold"])
    iqr = float(profile["iqr"])
    chroma = float(profile["medChroma"])

    def score_v5(s: int) -> float:
        if s == 0:  # AI 清透 (Editorial Translucent)
            return 0.96 + (0.08 if has_p else -0.02) + (0.05 if backlit or high_key else 0.0)
        if s == 2:  # AI 奶油胶片 (Kodak Portra 400+)
            return 0.87 + (0.12 if warm > 0.14 or backlit or closeup else 0.0)
        if s == 3:  # AI 日系空气 (Fuji 400H)
            return 0.86 + (0.14 if green > 0.14 or high_key else 0.0)
        if s == 1:  # AI 富士负片 (Fuji Classic Chrome)
            return 0.84 + (0.14 if (not has_p) or low_light or iqr > 44.0 or chroma < 16.0 else 0.0)
        if s == 4:  # AI 影棚质感 (Studio Sculpted)
            return 0.83 + (0.12 if closeup or (low_light and has_p) else 0.0)
        return 0.5

    return sorted(styles, key=score_v5, reverse=True)


def compute_preset_recommendations(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    zones_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Generate per-image ColorNet-Pro-Max v5 5-style AI presets (strict zero-fallback)."""
    from core.pro_models import pro_model_manager

    if person_mask is None and zones_mask is not None and zones_mask.ndim == 3 and zones_mask.shape[0] == 3:
        person_mask = np.clip(1.0 - zones_mask[2].astype(np.float32), 0.0, 1.0)

    profile = analyze_scene_profile(rgb, person_mask=person_mask)
    has_portrait = bool(profile["hasPortrait"])
    builtin_recs = rank_builtin_presets(profile, top_k=2)

    precomputed = compute_auto_color_promax_multistyle(
        rgb, person_mask=person_mask, zones_mask=zones_mask
    )
    ordered_styles = _rank_ai_styles_for_profile(
        list(pro_model_manager.colornet_multistyle_order()), profile
    )

    custom_presets: list[Dict[str, Any]] = []
    for rank_idx, style_id in enumerate(ordered_styles):
        res = precomputed[style_id]
        meta = _AI_V5_STYLE_PROFILES[style_id]
        color_dict = {name: res[name] for name in _COLORNET_SLIDER_NAMES if name in res}
        custom_presets.append(
            {
                "id": f"ai-rec-s{style_id}",
                "name": meta["name"],
                "subtitle": f"{meta['subtitle']}（{res['sceneLabel']}）",
                "reason": res["sceneLabel"] if rank_idx == 0 else meta["reason"],
                "badge": "最佳" if rank_idx == 0 else "AI",
                "style": style_id,
                "engine": _COLORNET_V5_ENGINE,
                "dualLut": False,
                "lutZones": 3,
                "previewGradient": meta["previewGradient"],
                "color": color_dict,
                "aiLutDataUrl": res["aiLutDataUrl"],
                "lutIntensity": 100,
                "beauty": {},
            }
        )

    return {
        "sceneSummary": profile["sceneSummary"],
        "sceneTags": profile["sceneTags"],
        "hasPortrait": has_portrait,
        "engine": _COLORNET_V5_ENGINE,
        "customPresets": custom_presets,
        "builtinRecommendations": builtin_recs,
    }
