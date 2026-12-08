"""CPU reference renderer mirroring the WebGL colour pipeline (frontend/src/engine/shaders.ts).

Ports PASS4_COLOR_FRAG steps 2-7 (white balance, exposure, brightness, highlights/shadows,
whites/blacks, contrast, dehaze, clarity, vibrance, saturation, HSL + B&W, style LUT with the
exact strip trilinear semantics) and the vignette/grain of the output pass. Relight, masks,
curves, colour grading and colour match are not used by presets and are skipped.
"""

from __future__ import annotations

import numpy as np

from lutlib import sample_cube

LUMA = np.array([0.2126, 0.7152, 0.0722])


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _luma(c):
    return c @ LUMA


def skin_fallback(rgb):
    y = rgb @ np.array([0.299, 0.587, 0.114])
    cb = rgb @ np.array([-0.168736, -0.331264, 0.5]) + 0.5
    cr = rgb @ np.array([0.5, -0.418688, -0.081312]) + 0.5
    wy = _smooth(0.10, 0.24, y) * (1 - _smooth(0.92, 0.99, y))
    wcb = _smooth(0.28, 0.35, cb) * (1 - _smooth(0.50, 0.56, cb))
    wcr = _smooth(0.50, 0.54, cr) * (1 - _smooth(0.69, 0.75, cr))
    return np.clip(wy * wcb * wcr, 0, 1)


def _rgb2hsl(c):
    mx = c.max(-1)
    mn = c.min(-1)
    d = mx - mn
    l = 0.5 * (mx + mn)
    s = np.where(d > 1e-5, np.where(l > 0.5, d / np.maximum(2 - mx - mn, 1e-5), d / np.maximum(mx + mn, 1e-5)), 0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    dd = np.maximum(d, 1e-5)
    h = np.where(
        mx == r,
        (g - b) / dd + np.where(g < b, 6, 0),
        np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4),
    )
    h = np.where(d > 1e-5, h * 60, 0)
    return h, s, l


def _hue2rgb(p, q, t):
    t = np.where(t < 0, t + 1, t)
    t = np.where(t > 1, t - 1, t)
    return np.where(
        t < 1 / 6, p + (q - p) * 6 * t, np.where(t < 0.5, q, np.where(t < 2 / 3, p + (q - p) * (2 / 3 - t) * 6, p))
    )


def _hsl2rgb(h, s, l):
    h = np.mod(h, 360) / 360
    s = np.clip(s, 0, 1)
    l = np.clip(l, 0, 1)
    q = np.where(l < 0.5, l * (1 + s), l + s - l * s)
    p = 2 * l - q
    out = np.stack([_hue2rgb(p, q, h + 1 / 3), _hue2rgb(p, q, h), _hue2rgb(p, q, h - 1 / 3)], -1)
    return np.where((s < 1e-5)[..., None], l[..., None], out)


def _band(h, c, w):
    diff = np.abs(np.mod(h - c + 540, 360) - 180)
    t = np.clip(diff / w, 0, 1)
    return 0.5 * (1 + np.cos(t * np.pi))


def _shift(img, dx, dy):
    """texture() sample at integer pixel offset with clamp-to-edge."""
    h, w = img.shape[:2]
    ys = np.clip(np.arange(h) + dy, 0, h - 1)
    xs = np.clip(np.arange(w) + dx, 0, w - 1)
    return img[ys][:, xs]


HSL_ORDER = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
HSL_CENTERS = np.array([0, 30, 60, 120, 180, 225, 275, 320], float)
HSL_WIDTHS = np.array([32, 32, 42, 60, 52, 50, 48, 42], float)


def render(src: np.ndarray, color: dict, lut_cube: np.ndarray | None, grain_seed: int = 0) -> np.ndarray:
    """src: float (H, W, 3) sRGB-encoded in [0,1]; color: ColorSettings JSON."""
    col = src.copy()
    inp = src
    skin_fb = skin_fallback(col)

    temp, tint = color["temp"] / 100, color["tint"] / 100
    if abs(temp) > 1e-4 or abs(tint) > 1e-4:
        wb = np.array([1 + temp * 0.24 + tint * 0.07, 1 + temp * 0.02 - tint * 0.16, 1 - temp * 0.26 + tint * 0.09])
        lb = _luma(col)
        sh = np.maximum(col * wb, 0)
        la = np.maximum(_luma(sh), 1e-4)
        col = np.clip(sh * (1 + (lb / la - 1) * 0.65)[..., None], 0, 1)

    exposure = color["exposure"]
    brightness = color["brightness"] / 100
    contrast = color["contrast"] / 100
    highlights = color["highlights"] / 100
    shadows = color["shadows"] / 100
    whites = color["whites"] / 100
    blacks = color["blacks"] / 100
    clarity = color["clarity"] / 100
    dehaze = color["dehaze"] / 100
    vibrance = color["vibrance"] / 100
    saturation = color["saturation"] / 100
    bw = bool(color["bw"])

    if abs(exposure) > 1e-4:
        lin = np.maximum(col, 0) ** 2.2
        lin = lin * 2 ** exposure
        lin = lin / (1 + np.maximum(lin - 0.95, 0) * 0.25)
        col = np.clip(lin, 0, 1) ** (1 / 2.2)

    if abs(brightness) > 1e-4:
        col = np.clip(col, 0, 1) ** (2 ** (-brightness * 0.65))

    if abs(highlights) > 1e-4 or abs(shadows) > 1e-4:
        lum = _luma(col)
        hi_w = _smooth(0.42, 0.96, lum)
        sh_w = 1 - _smooth(0.04, 0.56, lum)
        delta = highlights * hi_w * 0.34 + shadows * sh_w * 0.38
        target = np.clip(lum + delta, 0, 1)
        ratio = np.where(lum > 1e-4, target / np.maximum(lum, 1e-4), 1)
        a = col * ratio[..., None]
        b = col + delta[..., None]
        col = np.clip(a + (b - a) * 0.35, 0, 1)

    if abs(whites) > 1e-4 or abs(blacks) > 1e-4:
        bp = -blacks * 0.14
        wp = 1 - whites * 0.18
        col = np.clip((col - bp) / max(wp - bp, 0.15), 0, 1)

    if abs(contrast) > 1e-4:
        cf = 1 + contrast * 0.72
        lin_c = (col - 0.5) * cf + 0.5
        s_curve = col * col * (3 - 2 * col)
        inner = col + (s_curve - col) * (contrast * 0.75)
        col = np.clip(lin_c + (inner - lin_c) * 0.35, 0, 1)

    if abs(dehaze) > 1e-4:
        if dehaze > 0:
            lift = dehaze * 0.12
            col = np.clip((col - lift) / (1 - lift * 0.85), 0, 1)
            lum = _luma(col)[..., None]
            col = np.clip(lum + (col - lum) * (1 + dehaze * 0.25), 0, 1)
        else:
            mist = -dehaze * 0.28
            m = (mist * (1 - _luma(col) * 0.35))[..., None]
            col = col + (np.array([0.82, 0.84, 0.88]) - col) * m

    if abs(clarity) > 1e-4:
        # shader: 8 taps at 4.5 texels; nearest integer approximation (5 px)
        d = 5
        blur = sum(_shift(inp, dx, dy) for dx, dy in [(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (-d, -d), (d, -d), (-d, d)]) * 0.125
        orig_l = _luma(inp)
        blur_l = _luma(blur)
        mid = 4 * orig_l * (1 - orig_l)
        col = np.clip(col + ((orig_l - blur_l) * clarity * 1.15 * mid)[..., None], 0, 1)

    if abs(vibrance) > 1e-4:
        cur = col.max(-1) - col.min(-1)
        amt = vibrance * (1 - cur) * (1 - skin_fb * 0.45) * 0.75
        lum = _luma(col)[..., None]
        col = np.clip(lum + (col - lum) * (1 + amt)[..., None], 0, 1)
    if abs(saturation) > 1e-4:
        lum = _luma(col)[..., None]
        col = np.clip(lum + (col - lum) * (1 + saturation), 0, 1)

    hsl_vals = np.array([[color["hsl"][k]["h"], color["hsl"][k]["s"], color["hsl"][k]["l"]] for k in HSL_ORDER]) / 100
    has_hsl = np.any(np.abs(hsl_vals) > 1e-4)
    if has_hsl or bw:
        if has_hsl:
            h, s, l = _rgb2hsl(col)
            dh = np.zeros_like(h)
            ds = np.zeros_like(h)
            dl = np.zeros_like(h)
            for i in range(8):
                w = _band(h, HSL_CENTERS[i], HSL_WIDTHS[i])
                dh += w * hsl_vals[i, 0]
                ds += w * hsl_vals[i, 1]
                dl += w * hsl_vals[i, 2]
            mask = s > 0.01
            h2 = np.mod(h + dh * 32 + 360, 360)
            s2 = np.clip(s * (1 + ds * 0.95) + ds * 0.06 * _smooth(0.03, 0.2, s), 0, 1)
            gate = _smooth(0.02, 0.28, s)
            l2 = np.clip(l + dl * 0.30 * gate * (1 - np.abs(l - 0.5)), 0, 1)
            col = np.where(mask[..., None], _hsl2rgb(h2, s2, l2), col)
        if bw:
            y = col @ np.array([0.299, 0.587, 0.114])
            y = np.clip(y + (y * y * (3 - 2 * y) - y) * 0.12, 0, 1)
            col = np.repeat(y[..., None], 3, -1)

    li = color.get("lutIntensity", 0) / 100 if lut_cube is not None else 0
    if lut_cube is not None and li > 0.002:
        lut_col = sample_cube(lut_cube, np.clip(col, 0, 1))
        col = col + (lut_col - col) * min(li, 1.0)

    # Output pass: vignette + grain
    vig = color.get("vignette", 0) / 100
    hgt, wid = col.shape[:2]
    if abs(vig) > 0.005:
        aspect = wid / hgt
        yy, xx = np.mgrid[0:hgt, 0:wid]
        px = ((xx + 0.5) / wid - 0.5) * max(aspect, 1)
        py = ((yy + 0.5) / hgt - 0.5) * max(1 / aspect, 1)
        m = _smooth(0.28, 0.92, np.hypot(px, py))[..., None]
        col = col * (1 + vig * 0.78 * m) if vig < 0 else col + (1 - col) * (vig * 0.58 * m)
    grain = color.get("grain", 0) / 100
    if grain > 0.005:
        rng = np.random.default_rng(grain_seed)
        noise = rng.random((hgt, wid)) + rng.random((hgt, wid)) - 1
        lum = _luma(col)
        mw = 0.45 + 0.55 * (4 * lum * (1 - lum))
        col = col + (noise * grain * 0.14 * mw)[..., None]
    return np.clip(col, 0, 1)
