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


def compute_auto_color_pro(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    style: Optional[int] = None,
    session: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run Stage 1b Ceivi-ColorNet-Pro (9 learned sliders + rule clarity + 33^3 residual 3D LUT)."""
    from core.model_manager import StrictModelUnavailableError
    from core.pro_models import default_color_style, pro_model_manager

    resolved_style = default_color_style() if style is None else int(style)
    if resolved_style not in (0, 1, 2):
        resolved_style = 0

    sess = (
        session
        if session is not None
        else pro_model_manager.require_session("colornet_pro", style=resolved_style)
    )
    rule_params = compute_auto_color(rgb)

    small = cv2.resize(
        rgb, (_COLORNET_INPUT_SIZE, _COLORNET_INPUT_SIZE), interpolation=cv2.INTER_AREA
    )
    img_nchw = np.transpose(small.astype(np.float32) / 255.0, (2, 0, 1))[None, :, :, :].astype(
        np.float32
    )

    in_names = [inp.name for inp in sess.get_inputs()]
    feeds: Dict[str, np.ndarray] = {in_names[0]: img_nchw}
    if len(in_names) >= 3:
        if person_mask is not None and person_mask.size > 0:
            m_256 = cv2.resize(
                np.clip(person_mask.astype(np.float32), 0.0, 1.0),
                (_COLORNET_INPUT_SIZE, _COLORNET_INPUT_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            feeds[in_names[1]] = m_256[None, None, :, :].astype(np.float32)
            feeds[in_names[2]] = np.ones((1, 1), dtype=np.float32)
        else:
            feeds[in_names[1]] = np.zeros(
                (1, 1, _COLORNET_INPUT_SIZE, _COLORNET_INPUT_SIZE), dtype=np.float32
            )
            feeds[in_names[2]] = np.zeros((1, 1), dtype=np.float32)

    try:
        with pro_model_manager.lock_for("colornet_pro", style=resolved_style):
            outs = sess.run(None, feeds)
    except Exception as exc:
        raise StrictModelUnavailableError("colornet_pro", f"ONNX inference failed: {exc}") from exc

    sliders = np.asarray(outs[0][0], dtype=np.float32).reshape(-1)
    if sliders.size < len(_COLORNET_SLIDER_NAMES):
        raise StrictModelUnavailableError(
            "colornet_pro", f"Expected 10 sliders, got shape {outs[0].shape}"
        )

    result: Dict[str, Any] = {}
    for idx, name in enumerate(_COLORNET_SLIDER_NAMES):
        if idx == _COLORNET_CLARITY_INDEX:
            # Stage 1a/1b deliberately keeps resolution-dependent clarity from rule analysis
            result[name] = rule_params[name]
        else:
            val = float(sliders[idx])
            if not np.isfinite(val):
                val = float(rule_params[name])
            result[name] = round(val, 2 if name == "exposure" else 1)

    result["sceneLabel"] = rule_params["sceneLabel"]
    result["engine"] = "colornet_pro"
    result["style"] = resolved_style
    if len(outs) >= 2:
        result["aiLutDataUrl"] = lut3d_to_strip_png_data_url(outs[1])
    else:
        result["aiLutDataUrl"] = None
    return result


def compute_best_auto_color(
    rgb: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    style: Optional[int] = None,
) -> Dict[str, Any]:
    """Use Stage 1b Ceivi-ColorNet-Pro when active, else rule-based portrait-aware auto-color."""
    from core.pro_models import default_color_style, pro_model_manager

    resolved_style = default_color_style() if style is None else int(style)
    if resolved_style not in (0, 1, 2):
        resolved_style = 0

    if pro_model_manager.is_active("colornet_pro", style=resolved_style):
        return compute_auto_color_pro(rgb, person_mask=person_mask, style=resolved_style)
    # Fall back to style 0 if caller requested a style whose weight isn't installed in auto mode
    if style is not None and resolved_style != 0 and pro_model_manager.is_active("colornet_pro", style=0):
        return compute_auto_color_pro(rgb, person_mask=person_mask, style=0)
    out = compute_auto_color(rgb)
    out["engine"] = "rule"
    return out
