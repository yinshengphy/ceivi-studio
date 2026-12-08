"""Build the shipped 33^3 LUT strips for Ceivi built-in presets.

Usage:
    python3 tools/presets/build_luts.py [--hald /tmp/hald/HaldCLUT] [--out frontend/src/presets/luts]

Sources
-------
* Film stocks (Portra 400, Fuji 400H) are derived from the RawTherapee "Film Simulation"
  HaldCLUT collection (2015-09-20, CC BY-SA 4.0, Pat David / Pavlov Dmitry / Michael Ezra):
  https://rawtherapee.com/shared/HaldCLUT.zip  (level-12, sRGB). The cube is resampled to
  33^3, its tone and colour components are tempered separately in OKLab, lightly smoothed,
  and skin-protected. Other looks (portrait / mood / Classic Chrome / CineStill / B&W) are
  synthesised in OKLab (filmic tone curves, hue-band moves, split toning, soft chroma knee).

Every colour LUT goes through `protect_skin` (OKLCh hue ~22-82 deg): bounded hue shift,
bounded chroma ratio and bounded lightness change, so faces never turn green/grey/magenta.
Out-of-gamut results are mapped back by chroma reduction at constant L/h.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lutlib import (  # noqa: E402
    N,
    hue_diff,
    identity_cube,
    lab_to_lch,
    lch_to_lab,
    load_hald,
    oklab_to_srgb_gamut,
    resample_cube,
    save_strip,
    skin_weight_lch,
    smoothstep,
    srgb_to_oklab,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_OUT = os.path.join(ROOT, "frontend", "src", "presets", "luts")

# ---------------------------------------------------------------------------
# Curve helpers
# ---------------------------------------------------------------------------


def pchip(xs, ys):
    """Monotone cubic (Fritsch-Carlson) interpolator."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros_like(ys)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        t = (x - xs[i]) / h[i]
        h00 = (1 + 2 * t) * (1 - t) ** 2
        h10 = t * (1 - t) ** 2
        h01 = t * t * (3 - 2 * t)
        h11 = t * t * (t - 1)
        return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]

    return f


def band(h, center, width):
    d = np.abs(hue_diff(h, center))
    return 0.5 * (1 + np.cos(np.clip(d / width, 0, 1) * np.pi))


# ---------------------------------------------------------------------------
# OKLab operations. Each takes (lab, lab_in) and returns new lab.
# ---------------------------------------------------------------------------


def op_tone(points, chroma_follow=0.5):
    xs, ys = zip(*points)
    f = pchip(xs, ys)

    def run(lab, lab_in):
        L = lab[..., 0]
        L2 = f(L)
        ratio = np.clip((L2 + 0.02) / (L + 0.02), 0.6, 1.6) ** chroma_follow
        out = lab.copy()
        out[..., 0] = L2
        out[..., 1:] *= ratio[..., None]
        return out

    return run


def op_chroma(scale=1.0, vib=0.0, knee=0.13, soft=0.10, lo_l_desat=0.0, hi_l_desat=0.0):
    """Global chroma scale + vibrance (boost low chroma more) + soft knee compression.
    lo_l_desat / hi_l_desat: extra desaturation in deep shadows / bright highlights (film-like)."""

    def run(lab, lab_in):
        lch = lab_to_lch(lab)
        L, C = lch[..., 0], lch[..., 1]
        s = scale + vib * (1 - smoothstep(0.0, 0.14, C))
        s = s * (1 - lo_l_desat * (1 - smoothstep(0.08, 0.4, L)))
        s = s * (1 - hi_l_desat * smoothstep(0.75, 1.0, L))
        C2 = C * s
        over = np.maximum(C2 - knee, 0)
        C2 = np.where(C2 > knee, knee + over / (1 + over / soft), C2)
        lch[..., 1] = C2
        return lch_to_lab(lch)

    return run


def op_hue(bands):
    """bands: list of dicts(center, width, dh=deg, cs=chroma scale, dl=lightness delta)."""

    def run(lab, lab_in):
        lch = lab_to_lch(lab)
        L, C, h = lch[..., 0], lch[..., 1], lch[..., 2]
        gate = smoothstep(0.01, 0.05, C)
        dh = np.zeros_like(h)
        cs = np.ones_like(h)
        dl = np.zeros_like(h)
        for b in bands:
            w = band(h, b["center"], b["width"]) * gate
            dh += w * b.get("dh", 0.0)
            cs *= 1 + w * (b.get("cs", 1.0) - 1)
            dl += w * b.get("dl", 0.0) * smoothstep(0.02, 0.12, C)
        lch[..., 2] = (h + dh) % 360
        lch[..., 1] = C * cs
        lch[..., 0] = np.clip(L + dl, 0, 1)
        return lch_to_lab(lch)

    return run


def op_split(shadow=(0, 0), mid=(0, 0), highlight=(0, 0), pivot=0.5, neutral_only=0.0, skin_guard=0.0):
    """Additive OKLab a/b tint per tonal zone.
    neutral_only (0..1) restricts tint to low-chroma colours;
    skin_guard (0..1) shields skin hues so stylized cool/blue splits keep faces warm & natural."""

    def run(lab, lab_in):
        L = lab[..., 0]
        C = np.hypot(lab[..., 1], lab[..., 2])
        ws = 1 - smoothstep(0.05, pivot + 0.05, L)
        wh = smoothstep(pivot - 0.05, 0.98, L)
        wm = np.clip(1 - ws - wh, 0, 1)
        g = 1 - neutral_only * smoothstep(0.03, 0.12, C)
        if skin_guard > 0:
            g = g * (1 - skin_guard * skin_protect_weight(lab_to_lch(lab_in)))
        out = lab.copy()
        for k, (zw, ab) in enumerate(((ws, shadow), (wm, mid), (wh, highlight))):
            out[..., 1] += zw * ab[0] * g
            out[..., 2] += zw * ab[1] * g
        return out

    return run


def op_mono(weights=(0.30, 0.59, 0.11)):
    """Convert to neutral luminance (used for B&W LUTs; the engine also converts before the LUT)."""

    def run(lab, lab_in):
        # lab_in is the grid input; derive mono from its sRGB luma for a well-defined LUT.
        from lutlib import oklab_to_srgb_unclipped, srgb_to_oklab as s2o

        rgb = np.clip(oklab_to_srgb_unclipped(lab), 0, 1)
        y = rgb @ np.asarray(weights)
        mono = s2o(np.repeat(y[..., None], 3, axis=-1))
        return mono

    return run


# ---------------------------------------------------------------------------
# Skin protection + smoothing
# ---------------------------------------------------------------------------


def skin_protect_weight(lch: np.ndarray) -> np.ndarray:
    """Plateau-topped OKLCh skin weight covering Fitzpatrick I-VI (lit & shadowed).
    Full protection (1.0) across core skin hues 38..64 deg, C in 0.026..0.145, L in 0.24..0.92,
    tapering smoothly to 0 outside [16..86 deg], [0.008..0.22], [0.12..0.99] so neutral shadows
    and non-skin backgrounds still receive the full look without banding."""
    L, C, h = lch[..., 0], lch[..., 1], lch[..., 2]
    d = np.abs(hue_diff(h, 51.0))
    t_h = np.clip((d - 13.0) / 22.0, 0.0, 1.0)
    wh = 0.5 * (1.0 + np.cos(t_h * np.pi))
    wc = smoothstep(0.008, 0.026, C) * (1.0 - smoothstep(0.145, 0.22, C))
    wl = smoothstep(0.12, 0.24, L) * (1.0 - smoothstep(0.92, 0.99, L))
    return wh * wc * wl


def protect_skin(lab, lab_in, max_dh=6.0, hue_lo=30.0, hue_hi=70.0, c_lo=0.86, c_hi=1.12, max_dl=0.10):
    lin = lab_to_lch(lab_in)
    lout = lab_to_lch(lab)
    w = skin_protect_weight(lin)
    dh = hue_diff(lout[..., 2], lin[..., 2])
    dh_c = np.clip(dh, -max_dh, max_dh)
    # keep result inside the plausible skin hue window (only if the input was inside it)
    target = lin[..., 2] + dh_c
    inside = (lin[..., 2] >= hue_lo) & (lin[..., 2] <= hue_hi)
    target = np.where(inside, np.clip(target, hue_lo, hue_hi), target)
    dh_c = hue_diff(target, lin[..., 2])
    h = lin[..., 2] + dh + w * (dh_c - dh)
    cin = np.maximum(lin[..., 1], 1e-5)
    cr = lout[..., 1] / cin
    cr_c = np.clip(cr, c_lo, c_hi)
    C = cin * (cr + w * (cr_c - cr))
    dl = lout[..., 0] - lin[..., 0]
    dl_c = np.clip(dl, -max_dl, max_dl)
    L = lin[..., 0] + dl + w * (dl_c - dl)
    return lch_to_lab(np.stack([L, C, h % 360], axis=-1))


def gaussian_smooth_delta(rgb, rgb_in, sigma):
    if sigma <= 0:
        return rgb
    rad = max(1, int(np.ceil(sigma * 2.5)))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    k /= k.sum()
    d = rgb - rgb_in
    for axis in range(3):
        pad = [(0, 0)] * 4
        pad[axis] = (rad, rad)
        dp = np.pad(d, pad, mode="edge")
        acc = 0
        for i, kv in enumerate(k):
            sl = [slice(None)] * 4
            sl[axis] = slice(i, i + d.shape[axis])
            acc = acc + kv * dp[tuple(sl)]
        d = acc
    return np.clip(rgb_in + d, 0, 1)


# ---------------------------------------------------------------------------
# Look specifications
# ---------------------------------------------------------------------------

SPECS: dict[str, dict] = {
    # ---------------- 人像 ----------------
    "natural": dict(
        ops=[
            op_tone([(0, 0.012), (0.18, 0.175), (0.5, 0.505), (0.82, 0.835), (1, 0.99)]),
            op_chroma(scale=1.0, vib=0.08, knee=0.14, soft=0.10),
            op_hue([dict(center=140, width=50, dh=-3, cs=0.94)]),
        ],
        skin=dict(c_lo=0.95, c_hi=1.06, max_dh=3.5),
    ),
    "cream": dict(
        ops=[
            op_tone([(0, 0.048), (0.2, 0.235), (0.5, 0.54), (0.8, 0.835), (1, 0.985)], chroma_follow=0.3),
            op_split(shadow=(0.004, 0.006), mid=(0.004, 0.010), highlight=(0.002, 0.010)),
            op_chroma(scale=0.9, vib=0.0, knee=0.11, soft=0.08),
            op_hue([dict(center=135, width=55, dh=-8, cs=0.75), dict(center=250, width=45, cs=0.85)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.05, max_dh=4.5),
    ),
    "coolwhite": dict(
        ops=[
            op_tone([(0, 0.025), (0.2, 0.22), (0.5, 0.55), (0.8, 0.855), (1, 0.992)], chroma_follow=0.2),
            op_split(shadow=(-0.004, -0.010), mid=(-0.002, -0.007), highlight=(0.0, -0.006), neutral_only=0.6, skin_guard=0.65),
            op_chroma(scale=0.9, knee=0.12, soft=0.09),
            op_hue([dict(center=95, width=35, cs=0.7, dh=-6), dict(center=140, width=50, dh=8, cs=0.85)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.02, max_dh=2.5, hue_lo=36.0),
    ),
    "jfresh": dict(
        hald="Fuji 400H 3 +",
        tone_k=0.35,
        color_k=0.7,
        hald_smooth=0.6,
        smooth=0.25,
        ops=[
            op_tone([(0, 0.055), (0.25, 0.295), (0.5, 0.555), (0.8, 0.85), (1, 0.985)], chroma_follow=0.2),
            op_split(shadow=(-0.008, -0.006), mid=(-0.002, -0.003), neutral_only=0.5, skin_guard=0.45),
            op_chroma(scale=0.86, knee=0.11, soft=0.08),
            op_hue([dict(center=135, width=55, dh=14, cs=0.85), dict(center=230, width=40, dh=-8)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.04, max_dh=4.5),
    ),
    "kmag": dict(
        ops=[
            op_tone([(0, 0.035), (0.2, 0.215), (0.5, 0.53), (0.8, 0.84), (1, 0.985)], chroma_follow=0.3),
            op_split(shadow=(0.002, -0.008), mid=(0.003, -0.002), highlight=(0.004, 0.002), neutral_only=0.6, skin_guard=0.45),
            op_chroma(scale=0.88, knee=0.12, soft=0.08),
            op_hue([
                dict(center=20, width=30, cs=0.95),
                dict(center=110, width=45, dh=10, cs=0.7),
                dict(center=150, width=50, cs=0.8),
            ]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.03, max_dh=3.5, hue_lo=34.0),
    ),
    # ---------------- 胶片 ----------------
    "portra400": dict(
        hald="Kodak Portra 400 2",
        tone_k=0.6,
        color_k=0.85,
        hald_smooth=0.6,
        smooth=0.25,
        ops=[op_chroma(scale=1.0, knee=0.14, soft=0.10)],
        skin=dict(max_dh=5.0),
    ),
    "fuji400h": dict(
        hald="Fuji 400H 2",
        tone_k=0.6,
        color_k=0.85,
        hald_smooth=0.6,
        smooth=0.25,
        ops=[op_chroma(scale=1.0, knee=0.14, soft=0.10)],
        skin=dict(max_dh=5.0),
    ),
    "classicchrome": dict(
        ops=[
            op_tone([(0, 0.02), (0.15, 0.12), (0.4, 0.38), (0.7, 0.72), (0.88, 0.89), (1, 0.982)], chroma_follow=0.2),
            op_chroma(scale=0.78, knee=0.11, soft=0.07, lo_l_desat=0.3),
            op_hue([
                dict(center=25, width=35, cs=0.85, dh=4),
                dict(center=130, width=55, dh=-12, cs=0.75),
                dict(center=240, width=45, dh=-10, cs=0.9),
            ]),
            op_split(shadow=(-0.004, -0.004), highlight=(0.002, 0.008), neutral_only=0.3),
        ],
        skin=dict(c_lo=0.85, c_hi=1.02, max_dh=4.5),
    ),
    "cinestill800t": dict(
        ops=[
            op_tone([(0, 0.03), (0.2, 0.18), (0.5, 0.5), (0.8, 0.84), (1, 0.985)], chroma_follow=0.3),
            op_split(shadow=(-0.018, -0.022), mid=(-0.006, -0.010), highlight=(0.010, 0.014), skin_guard=0.55),
            op_chroma(scale=0.95, knee=0.13, soft=0.09),
            op_hue([dict(center=20, width=35, cs=1.1), dict(center=130, width=55, dh=25, cs=0.75)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.08, max_dh=4.5),
    ),
    # ---------------- 氛围 ----------------
    "hkwarm": dict(
        ops=[
            op_tone([(0, 0.04), (0.2, 0.19), (0.5, 0.5), (0.8, 0.835), (1, 0.975)], chroma_follow=0.3),
            op_split(shadow=(-0.010, 0.004), mid=(0.004, 0.016), highlight=(0.008, 0.022), skin_guard=0.25),
            op_chroma(scale=1.02, knee=0.13, soft=0.09),
            op_hue([dict(center=25, width=30, cs=1.12), dict(center=140, width=50, dh=-10, cs=0.8)]),
        ],
        skin=dict(c_lo=0.9, c_hi=1.1, max_dh=5.0),
    ),
    "sunsetgold": dict(
        ops=[
            op_tone([(0, 0.02), (0.2, 0.19), (0.5, 0.51), (0.8, 0.835), (1, 0.985)], chroma_follow=0.3),
            op_split(shadow=(0.004, 0.006), mid=(0.010, 0.026), highlight=(0.012, 0.032)),
            op_chroma(scale=1.04, knee=0.14, soft=0.10),
            op_hue([dict(center=70, width=40, cs=1.1, dh=-6), dict(center=240, width=50, cs=0.75)]),
        ],
        skin=dict(c_lo=0.9, c_hi=1.12, max_dh=6.0),
    ),
    "darkforest": dict(
        ops=[
            op_tone([(0, 0.03), (0.2, 0.155), (0.5, 0.44), (0.78, 0.76), (0.92, 0.90), (1, 0.97)], chroma_follow=0.4),
            op_split(shadow=(-0.008, 0.0), mid=(-0.003, 0.004), highlight=(0.004, 0.008), neutral_only=0.4),
            op_chroma(scale=0.85, knee=0.11, soft=0.08, lo_l_desat=0.3),
            op_hue([dict(center=130, width=55, dh=-14, cs=0.7, dl=-0.03), dict(center=220, width=50, cs=0.75)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.04, max_dh=4.5, max_dl=0.055),
    ),
    "bluehour": dict(
        ops=[
            op_tone([(0, 0.03), (0.2, 0.18), (0.5, 0.48), (0.82, 0.83), (1, 0.982)], chroma_follow=0.3),
            op_split(shadow=(-0.006, -0.028), mid=(-0.002, -0.016), highlight=(0.002, -0.006), skin_guard=0.82),
            op_chroma(scale=0.95, knee=0.13, soft=0.09),
            op_hue([dict(center=250, width=50, cs=1.1, dh=8), dict(center=130, width=50, dh=30, cs=0.7)]),
        ],
        skin=dict(c_lo=0.88, c_hi=1.04, max_dh=3.2, hue_lo=36.0),
    ),
    # ---------------- 黑白 (input is already monochrome in the engine) ----------------
    "bwsoft": dict(
        mono=True,
        ops=[
            op_mono(),
            op_tone([(0, 0.055), (0.2, 0.235), (0.5, 0.53), (0.8, 0.825), (1, 0.972)], chroma_follow=0),
            op_split(shadow=(0.0, 0.002), mid=(0.002, 0.006), highlight=(0.002, 0.006)),
        ],
    ),
    "bwcontrast": dict(
        mono=True,
        ops=[
            op_mono(),
            op_tone([(0, 0.0), (0.15, 0.08), (0.4, 0.34), (0.6, 0.64), (0.85, 0.92), (1, 1.0)], chroma_follow=0),
        ],
    ),
    "bwsilver": dict(
        mono=True,
        ops=[
            op_mono(),
            op_tone([(0, 0.03), (0.18, 0.14), (0.45, 0.43), (0.7, 0.73), (0.88, 0.90), (1, 0.98)], chroma_follow=0),
            op_split(shadow=(-0.002, -0.004), highlight=(0.003, 0.008)),
        ],
    ),
}


def find_hald(root: str, name: str) -> str:
    hits = glob.glob(os.path.join(root, "**", name + ".png"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"HaldCLUT '{name}' not found under {root}")
    return hits[0]


def build_cube(spec: dict, hald_root: str) -> np.ndarray:
    rgb_in = identity_cube(N)
    lab_in = srgb_to_oklab(rgb_in)
    lab = lab_in.copy()
    if spec.get("hald"):
        cube = resample_cube(load_hald(find_hald(hald_root, spec["hald"])), N)
        cube = gaussian_smooth_delta(cube, rgb_in, spec.get("hald_smooth", 0.0))
        lab_h = srgb_to_oklab(cube)
        tk, ck = spec.get("tone_k", 1.0), spec.get("color_k", 1.0)
        lab[..., 0] = lab_in[..., 0] + tk * (lab_h[..., 0] - lab_in[..., 0])
        lab[..., 1:] = lab_in[..., 1:] + ck * (lab_h[..., 1:] - lab_in[..., 1:])
    for op in spec.get("ops", []):
        lab = op(lab, lab_in)
    if not spec.get("mono"):
        lab = protect_skin(lab, lab_in, **spec.get("skin", {}))
    rgb = oklab_to_srgb_gamut(lab)
    rgb = gaussian_smooth_delta(rgb, rgb_in, spec.get("smooth", 0.0))
    return rgb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hald", default="/tmp/hald/HaldCLUT")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("only", nargs="*")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {}
    for name, spec in SPECS.items():
        if args.only and name not in args.only:
            continue
        cube = build_cube(spec, args.hald)
        path = os.path.join(args.out, f"{name}.png")
        save_strip(cube, path)
        report[name] = os.path.getsize(path)
        print(f"{name:14s} {report[name] / 1024:7.1f} KB  ({spec.get('hald', 'synthetic')})")
    print(f"total {sum(report.values()) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
