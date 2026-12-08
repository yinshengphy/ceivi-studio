"""Shared color science + 3D LUT helpers for Ceivi preset tooling.

All LUT cubes in this module are float32 arrays of shape (N, N, N, 3) indexed
as cube[r, g, b] with values in sRGB-encoded [0, 1] (the same space the WebGL
engine samples the 1089x33 strip in).

Strip layout (must match frontend/src/types/recipe.ts + shaders.ts sampleLut3D):
    width = 33 * 33, height = 33, pixel (x = b * 33 + r, y = g).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

N = 33

# ---------------------------------------------------------------------------
# sRGB <-> linear <-> OKLab
# ---------------------------------------------------------------------------


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lms = rgb @ _M1.T
    lms = np.cbrt(lms)
    return lms @ _M2.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    lms = lab @ _M2_INV.T
    lms = lms ** 3
    return lms @ _M1_INV.T


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    return linear_to_oklab(srgb_to_linear(rgb))


def oklab_to_srgb_unclipped(lab: np.ndarray) -> np.ndarray:
    return linear_to_srgb(oklab_to_linear(lab))


def lab_to_lch(lab: np.ndarray) -> np.ndarray:
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([L, C, h], axis=-1)


def lch_to_lab(lch: np.ndarray) -> np.ndarray:
    hr = np.radians(lch[..., 2])
    return np.stack([lch[..., 0], lch[..., 1] * np.cos(hr), lch[..., 1] * np.sin(hr)], axis=-1)


def oklab_to_srgb_gamut(lab: np.ndarray, iters: int = 14) -> np.ndarray:
    """OKLab -> sRGB with hue/lightness-preserving chroma reduction for out-of-gamut colors."""
    lab = np.asarray(lab, dtype=np.float64).copy()
    lab[..., 0] = np.clip(lab[..., 0], 0.0, 1.0)
    lin = oklab_to_linear(lab)
    eps = 1e-5
    oog = np.any((lin < -eps) | (lin > 1 + eps), axis=-1)
    if np.any(oog):
        sub = lab[oog]
        lo = np.zeros(sub.shape[0])
        hi = np.ones(sub.shape[0])
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            test = sub.copy()
            test[:, 1:] *= mid[:, None]
            tl = oklab_to_linear(test)
            ok = np.all((tl >= -eps) & (tl <= 1 + eps), axis=-1)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        sub[:, 1:] *= lo[:, None]
        lin[oog] = oklab_to_linear(sub)
    return np.clip(linear_to_srgb(np.clip(lin, 0, 1)), 0, 1)


# ---------------------------------------------------------------------------
# Grid / cube helpers
# ---------------------------------------------------------------------------


def identity_cube(n: int = N) -> np.ndarray:
    v = np.linspace(0, 1, n)
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def sample_cube(cube: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Trilinear sample cube[r,g,b] at rgb (..., 3) in [0,1]."""
    n = cube.shape[0]
    p = np.clip(rgb, 0, 1) * (n - 1)
    i0 = np.floor(p).astype(np.int64)
    i0 = np.clip(i0, 0, n - 2)
    f = p - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    out = 0
    for dr in (0, 1):
        wr = fr if dr else (1 - fr)
        for dg in (0, 1):
            wg = fg if dg else (1 - fg)
            for db in (0, 1):
                wb = fb if db else (1 - fb)
                out = out + cube[r0 + dr, g0 + dg, b0 + db] * (wr * wg * wb)
    return out


def load_hald(path: str) -> np.ndarray:
    """Load a HaldCLUT PNG as a cube[r,g,b] (level L -> L*L entries per axis)."""
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    total = im.shape[0] * im.shape[1]
    n = int(round(total ** (1 / 3)))
    assert n ** 3 == total, f"not a hald clut: {im.shape}"
    flat = im.reshape(-1, 3)  # index = r + g*n + b*n*n
    cube = flat.reshape(n, n, n, 3)  # [b, g, r]
    return np.ascontiguousarray(cube.transpose(2, 1, 0, 3))


def resample_cube(cube: np.ndarray, n: int = N) -> np.ndarray:
    return sample_cube(cube, identity_cube(n))


def cube_to_strip(cube: np.ndarray) -> np.ndarray:
    """cube[r,g,b] (33^3) -> uint8 strip (33, 1089, 3) with x = b*33 + r, y = g."""
    n = cube.shape[0]
    q = np.clip(np.round(cube * 255.0), 0, 255).astype(np.uint8)
    # strip[y=g, x=b*n+r] = cube[r, g, b]
    strip = q.transpose(1, 2, 0, 3).reshape(n, n * n, 3)
    return strip


def strip_to_cube(strip: np.ndarray) -> np.ndarray:
    n = strip.shape[0]
    s = strip.astype(np.float64)[..., :3] / 255.0
    return np.ascontiguousarray(s.reshape(n, n, n, 3).transpose(2, 0, 1, 3))


def save_strip(cube: np.ndarray, path: str) -> None:
    Image.fromarray(cube_to_strip(cube), "RGB").save(path, optimize=True)


def load_strip(path: str) -> np.ndarray:
    return strip_to_cube(np.asarray(Image.open(path).convert("RGB")))


def apply_cube(img: np.ndarray, cube: np.ndarray) -> np.ndarray:
    """img float (H, W, 3) in [0,1]."""
    return sample_cube(cube, img)


# ---------------------------------------------------------------------------
# Skin model (OKLCh)
# ---------------------------------------------------------------------------

SKIN_HUE_CENTER = 52.0  # OKLCh degrees (measured: pale..deep skin 45-66, pinkish ~30)
SKIN_HUE_HALF = 30.0  # raised-cosine half width -> covers ~22..82 deg


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def hue_diff(h1, h0):
    return (h1 - h0 + 540.0) % 360.0 - 180.0


def skin_weight_lch(lch: np.ndarray) -> np.ndarray:
    L, C, h = lch[..., 0], lch[..., 1], lch[..., 2]
    d = np.abs(hue_diff(h, SKIN_HUE_CENTER))
    wh = 0.5 * (1 + np.cos(np.clip(d / SKIN_HUE_HALF, 0, 1) * np.pi))
    wc = smoothstep(0.012, 0.035, C) * (1 - smoothstep(0.15, 0.21, C))
    wl = smoothstep(0.18, 0.32, L) * (1 - smoothstep(0.94, 0.995, L))
    return wh * wc * wl
