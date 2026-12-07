"""High-resolution (1800x2400) sharpness retention regression test for v2.7.0.

Verifies that applying the `all_creamy_skin` preset (with acne=72, oilShine=48,
darkCircles=52, neutralGray=84) on a high-resolution portrait whose AI delta maps
are computed at 1024px preserves native high-frequency micro-detail (Laplacian energy)
on full-size export instead of collapsing to 1024px bilinear blur.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("PIXCAKE_URL", "http://127.0.0.1:8000").rstrip("/")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TMP_DIR = Path(__file__).resolve().parent / "downloads"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _make_highres_textured_portrait(out_path: Path) -> np.ndarray:
    """Create an 1800x2400 portrait (2.34x larger than 1024px AI delta) with crisp micro-texture."""
    src = REPO_ROOT / "frontend" / "public" / "demo" / "portrait_studio.jpg"
    im = Image.open(src).convert("RGB").resize((1800, 2400), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)

    rng = np.random.default_rng(2026)
    fine = rng.normal(0.0, 4.2, size=(2400, 1800, 1)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (3, 3), 0.7)[:, :, None]
    arr = np.clip(arr + fine, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(out_path, format="JPEG", quality=96)
    return arr


def _laplacian_sharpness(rgb: np.ndarray, roi: tuple[slice, slice]) -> float:
    crop = rgb[roi[0], roi[1]]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def test_highres_preset_preserves_native_sharpness():
    hi_path = TMP_DIR / "highres_1800x2400_portrait.jpg"
    orig_rgb = _make_highres_textured_portrait(hi_path)
    face_roi = (slice(675, 1500), slice(560, 1240))
    orig_sharp = _laplacian_sharpness(orig_rgb, face_roi)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = context.new_page()
        try:
            page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(800)

            page.locator('header[data-testid="top-bar"] input[type="file"]').set_input_files(str(hi_path))
            page.wait_for_timeout(1000)

            page.wait_for_function(
                "() => !document.querySelector('[data-testid=\"ai-progress-pill\"]')",
                timeout=90000,
            )
            page.wait_for_timeout(600)

            page.get_by_test_id("preset-card-all_creamy_skin").click()
            page.wait_for_timeout(900)

            page.get_by_test_id("open-export-btn").click()
            page.get_by_test_id("export-modal").wait_for(state="visible", timeout=5000)
            with page.expect_download(timeout=60000) as dl_info:
                page.get_by_test_id("confirm-export-btn").click(timeout=60000, no_wait_after=True)
            export_path = TMP_DIR / "highres_1800x2400_creamy_export.jpg"
            dl_info.value.save_as(str(export_path))

            exp_rgb = np.asarray(Image.open(export_path).convert("RGB"))
            assert exp_rgb.shape == orig_rgb.shape, f"Expected full-size 1800x2400, got {exp_rgb.shape}"

            exp_sharp = _laplacian_sharpness(exp_rgb, face_roi)
            ratio = exp_sharp / max(orig_sharp, 1e-6)
            print(f"[sharpness-1800x2400] orig_lap_var={orig_sharp:.2f}, after_preset_lap_var={exp_sharp:.2f}, retention={ratio*100:.1f}%")
            assert ratio >= 0.65, (
                f"Preset caused excessive sharpness drop on 1800x2400 portrait: "
                f"orig={orig_sharp:.2f}, after={exp_sharp:.2f} (retention={ratio*100:.1f}% < 65%)"
            )
        finally:
            context.close()
            browser.close()
