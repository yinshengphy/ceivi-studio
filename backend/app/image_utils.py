"""Image decoding, resizing, Fast Guided Filter, and encoding helpers."""

from __future__ import annotations

import base64
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def decode_image_bytes(data: bytes) -> Tuple[np.ndarray, int, int]:
    """Decode uploaded image bytes to EXIF-oriented RGB uint8 ndarray (H, W, 3).

    Returns (rgb_array, orig_width, orig_height).
    """
    with Image.open(io.BytesIO(data)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
        h, w = rgb.shape[:2]
        return np.ascontiguousarray(rgb), w, h


def decode_mask_bytes(data: bytes, target_w: int, target_h: int) -> np.ndarray:
    """Decode uploaded mask PNG/image to float32 [0, 1] array sized (target_h, target_w)."""
    with Image.open(io.BytesIO(data)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "RGBA":
            arr = np.asarray(pil_img, dtype=np.uint8)
            alpha = arr[:, :, 3].astype(np.float32) / 255.0
            rgb_max = arr[:, :, :3].max(axis=2).astype(np.float32) / 255.0
            # Support both transparent-canvas brush strokes (alpha carries stroke)
            # and opaque white-on-black grayscale masks.
            if alpha.min() < 0.98 and alpha.max() > 0.05:
                mask = alpha * np.where(rgb_max > 0.02, 1.0, 0.0)
                if mask.max() < 0.05:
                    mask = alpha
            else:
                mask = rgb_max
        else:
            gray = pil_img.convert("L")
            mask = np.asarray(gray, dtype=np.float32) / 255.0

    if mask.shape[1] != target_w or mask.shape[0] != target_h:
        mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def resize_long_edge(rgb: np.ndarray, max_long_edge: int) -> Tuple[np.ndarray, float]:
    """Resize RGB array so max(H, W) <= max_long_edge. Returns (resized, scale)."""
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_long_edge or max_long_edge <= 0:
        return rgb, 1.0
    scale = max_long_edge / float(long_edge)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def fast_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 12,
    eps: float = 1e-3,
    subsample: int = 2,
) -> np.ndarray:
    """Fast Guided Filter (He & Sun 2015) with cv2.ximgproc or pure-OpenCV boxFilter.

    Supports grayscale or 3-channel guide in float32 [0, 1] and 1-channel or 3-channel
    src in float32 [0, 1].
    """
    guide_f = guide.astype(np.float32)
    src_f = src.astype(np.float32)
    if guide_f.max() > 1.5:
        guide_f = guide_f / 255.0
    if src_f.max() > 1.5:
        src_f = src_f / 255.0

    h, w = src_f.shape[:2]
    s = max(1, int(subsample))
    r_sub = max(1, int(round(radius / s)))

    if s > 1 and min(h, w) > 96:
        small_w = max(16, w // s)
        small_h = max(16, h // s)
        g_small = cv2.resize(guide_f, (small_w, small_h), interpolation=cv2.INTER_AREA)
        p_small = cv2.resize(src_f, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        g_small = guide_f
        p_small = src_f

    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    if g_small.ndim == 3:
        # Use luminance guide for speed & stability on 2-core CPU
        g_gray = (
            0.299 * g_small[:, :, 0]
            + 0.587 * g_small[:, :, 1]
            + 0.114 * g_small[:, :, 2]
        )
        g_full = (
            0.299 * guide_f[:, :, 0]
            + 0.587 * guide_f[:, :, 1]
            + 0.114 * guide_f[:, :, 2]
        )
    else:
        g_gray = g_small
        g_full = guide_f

    mean_I = cv2.boxFilter(g_gray, cv2.CV_32F, ksize)
    corr_I = cv2.boxFilter(g_gray * g_gray, cv2.CV_32F, ksize)
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)

    def _filter_1ch(p_s: np.ndarray) -> np.ndarray:
        mean_p = cv2.boxFilter(p_s, cv2.CV_32F, ksize)
        corr_Ip = cv2.boxFilter(g_gray * p_s, cv2.CV_32F, ksize)
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
        if mean_a.shape[:2] != (h, w):
            mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
            mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
        return mean_a * g_full + mean_b

    if p_small.ndim == 2:
        return np.clip(_filter_1ch(p_small), 0.0, 1.0)

    channels = [_filter_1ch(p_small[:, :, c]) for c in range(p_small.shape[2])]
    return np.clip(np.stack(channels, axis=2), 0.0, 1.0)


def feather_mask(mask_f: np.ndarray, radius_px: int = 5) -> np.ndarray:
    """Apply smooth Gaussian feathering to a float32 [0, 1] mask."""
    if radius_px <= 0:
        return np.clip(mask_f, 0.0, 1.0)
    k = max(3, int(radius_px) * 2 + 1)
    out = cv2.GaussianBlur(mask_f.astype(np.float32), (k, k), 0)
    return np.clip(out, 0.0, 1.0)


def encode_png_data_url(rgb_or_gray: np.ndarray) -> str:
    """Encode RGB or grayscale uint8 array to data:image/png;base64,..."""
    arr = np.clip(rgb_or_gray, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        img = Image.fromarray(arr, mode="RGB")
    elif arr.ndim == 3 and arr.shape[2] == 4:
        img = Image.fromarray(arr, mode="RGBA")
    else:
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=4)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def crop_face_thumbnail_data_url(
    rgb: np.ndarray, bbox_norm: Tuple[float, float, float, float], size: int = 96
) -> str:
    """Crop padded square avatar for a detected face and return compact JPEG DataURL."""
    h, w = rgb.shape[:2]
    bx, by, bw, bh = bbox_norm
    cx = (bx + bw * 0.5) * w
    cy = (by + bh * 0.48) * h
    side = max(bw * w, bh * h) * 1.48
    half = side * 0.5

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        crop = rgb
    else:
        crop = rgb[y1:y2, x1:x2]

    pil_crop = Image.fromarray(crop, mode="RGB").resize(
        (size, size), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    pil_crop.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
