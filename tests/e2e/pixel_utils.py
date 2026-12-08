"""Canvas & image pixel-level verification utilities for Ceivi Studio (曦微影像) E2E tests."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


@dataclass
class ImageStats:
    width: int
    height: int
    mean_rgb: Tuple[float, float, float]
    std_rgb: Tuple[float, float, float]
    overall_mean: float
    overall_std: float
    is_black: bool
    is_white: bool
    is_flat: bool


@dataclass
class PixelDiff:
    rmse: float
    mae: float
    max_diff: float
    pct_changed: float  # percentage of pixels with L_inf diff > 3
    delta_rgb: Tuple[float, float, float]


def bytes_to_rgb_array(png_bytes: bytes) -> np.ndarray:
    """Decode PNG/JPEG bytes into an HxWx3 uint8 numpy array."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def compute_image_stats(arr: np.ndarray) -> ImageStats:
    """Compute basic sanity stats to ensure a canvas/export is not blank, black, white, or flat."""
    h, w = arr.shape[:2]
    f = arr.astype(np.float32)
    mean_rgb = (float(f[:, :, 0].mean()), float(f[:, :, 1].mean()), float(f[:, :, 2].mean()))
    std_rgb = (float(f[:, :, 0].std()), float(f[:, :, 1].std()), float(f[:, :, 2].std()))
    overall_mean = float(f.mean())
    overall_std = float(f.std())
    return ImageStats(
        width=w,
        height=h,
        mean_rgb=mean_rgb,
        std_rgb=std_rgb,
        overall_mean=overall_mean,
        overall_std=overall_std,
        is_black=overall_mean < 5.0 and overall_std < 3.0,
        is_white=overall_mean > 250.0 and overall_std < 3.0,
        is_flat=overall_std < 2.0,
    )


def assert_valid_canvas_image(arr: np.ndarray, label: str = "canvas") -> ImageStats:
    """Assert the rendered canvas is non-empty, non-black, non-white, and non-flat."""
    stats = compute_image_stats(arr)
    assert stats.width >= 64 and stats.height >= 64, (
        f"[{label}] Canvas too small: {stats.width}x{stats.height}"
    )
    assert not stats.is_black, (
        f"[{label}] Canvas appears all-black! mean={stats.overall_mean:.2f}, std={stats.overall_std:.2f}"
    )
    assert not stats.is_white, (
        f"[{label}] Canvas appears all-white! mean={stats.overall_mean:.2f}, std={stats.overall_std:.2f}"
    )
    assert not stats.is_flat, (
        f"[{label}] Canvas appears solid/flat! mean={stats.overall_mean:.2f}, std={stats.overall_std:.2f}"
    )
    return stats


def compute_pixel_diff(
    before: np.ndarray,
    after: np.ndarray,
    change_threshold: float = 3.0,
) -> PixelDiff:
    """Compute pixel-wise RMSE, MAE, max diff, changed pixel percentage, and RGB shift."""
    if before.shape != after.shape:
        # Resize after to match before if viewport/canvas jittered by 1-2px
        img_after = Image.fromarray(after).resize(
            (before.shape[1], before.shape[0]), Image.Resampling.BILINEAR
        )
        after = np.asarray(img_after, dtype=np.uint8)

    b = before.astype(np.float32)
    a = after.astype(np.float32)
    diff = a - b
    abs_diff = np.abs(diff)

    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(abs_diff))
    max_diff = float(np.max(abs_diff))
    changed_mask = np.max(abs_diff, axis=2) > change_threshold
    pct_changed = float(np.mean(changed_mask) * 100.0)
    delta_rgb = (
        float(diff[:, :, 0].mean()),
        float(diff[:, :, 1].mean()),
        float(diff[:, :, 2].mean()),
    )
    return PixelDiff(
        rmse=rmse,
        mae=mae,
        max_diff=max_diff,
        pct_changed=pct_changed,
        delta_rgb=delta_rgb,
    )


def compute_region_diff(
    before: np.ndarray,
    after: np.ndarray,
    box_norm: Tuple[float, float, float, float],
) -> PixelDiff:
    """Compute diff inside a normalized region (x0, y0, x1, y1) in [0, 1]."""
    h, w = before.shape[:2]
    x0 = max(0, min(w - 1, int(box_norm[0] * w)))
    y0 = max(0, min(h - 1, int(box_norm[1] * h)))
    x1 = max(x0 + 1, min(w, int(box_norm[2] * w)))
    y1 = max(y0 + 1, min(h, int(box_norm[3] * h)))
    if before.shape != after.shape:
        img_after = Image.fromarray(after).resize((w, h), Image.Resampling.BILINEAR)
        after = np.asarray(img_after, dtype=np.uint8)
    return compute_pixel_diff(before[y0:y1, x0:x1], after[y0:y1, x0:x1])


def validate_exported_jpeg(path: Path) -> ImageStats:
    """Validate that a downloaded file is a real, non-blank JPEG image."""
    assert path.exists(), f"Exported file does not exist: {path}"
    size = path.stat().st_size
    assert size > 2048, f"Exported JPEG is suspiciously small: {size} bytes"
    with Image.open(path) as img:
        fmt = (img.format or "").upper()
        assert fmt in ("JPEG", "JPG"), f"Expected JPEG format, got {fmt!r}"
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return assert_valid_canvas_image(rgb, label=f"export:{path.name}")
