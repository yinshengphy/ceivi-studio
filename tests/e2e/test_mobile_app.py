"""End-to-end Playwright verification for Ceivi Studio (曦微影像) Mobile-First Web App.

Runs against the built production bundle (`vite preview`) at both iPhone (390x844) and
Android (412x915) touch viewports with deterministic mocked `/api/*` endpoints so every
interactive flow, WebGL2 pixel render, lazy AI trigger, IndexedDB persistence, and
full-resolution JPEG export is verified end to end.
"""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from PIL import Image, ImageDraw
from playwright.sync_api import Page, Route, sync_playwright

from pixel_utils import (
    assert_valid_canvas_image,
    bytes_to_rgb_array,
    compute_pixel_diff,
    validate_exported_jpeg,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
GOLDEN_PORTRAIT = REPO_ROOT / "tools" / "presets" / "golden" / "g01_cafe_window.jpg"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ok(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # pragma: no cover
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Preview server did not become ready at {url}: {last_err}")


def _make_sample_portrait_file(tmp_path: Path) -> Path:
    if GOLDEN_PORTRAIT.exists():
        return GOLDEN_PORTRAIT
    path = tmp_path / "sample_portrait.jpg"
    img = Image.new("RGB", (900, 1200), (218, 210, 200))
    draw = ImageDraw.Draw(img)
    # Soft studio gradient + face oval + features
    for y in range(1200):
        c = int(175 + 45 * (1 - y / 1200))
        draw.line([(0, y), (900, y)], fill=(c, c - 8, c - 15))
    draw.ellipse([260, 220, 640, 720], fill=(232, 194, 168))
    draw.ellipse([345, 390, 415, 430], fill=(48, 36, 30))
    draw.ellipse([485, 390, 555, 430], fill=(48, 36, 30))
    draw.ellipse([395, 560, 505, 610], fill=(195, 108, 102))
    draw.rectangle([200, 740, 700, 1200], fill=(55, 65, 82))
    img.save(path, format="JPEG", quality=92)
    return path


def _make_png_mask(w: int, h: int, kind: str) -> bytes:
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    if kind == "person":
        draw.ellipse([int(w * 0.22), int(h * 0.14), int(w * 0.78), int(h * 0.98)], fill=255)
    elif kind == "face":
        draw.ellipse([int(w * 0.30), int(h * 0.18), int(w * 0.70), int(h * 0.56)], fill=255)
    elif kind == "background":
        img = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(img)
        draw.ellipse([int(w * 0.22), int(h * 0.14), int(w * 0.78), int(h * 0.98)], fill=0)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_neutral_gray_png(w: int, h: int) -> bytes:
    arr = np.full((h, w, 3), 128, dtype=np.uint8)
    # Slight smooth brightening in center so neutralGray slider makes measurable pixel change
    arr[h // 4 : h // 2, w // 3 : 2 * w // 3] = 148
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_rgb_plate_jpg(w: int, h: int, tint: Tuple[int, int, int]) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = tint
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _capture_webgl_canvas_rgb(page: Page) -> np.ndarray:
    data_url = page.evaluate(
        """() => {
            const c = document.querySelector('[data-testid="editor-webgl-canvas"]');
            if (!c) return null;
            return c.toDataURL('image/png');
        }"""
    )
    assert data_url and data_url.startswith("data:image/png;base64,"), "Failed to read WebGL canvas"
    png_bytes = base64.b64decode(data_url.split(",", 1)[1])
    return bytes_to_rgb_array(png_bytes)


def _assert_no_horizontal_overflow(page: Page, viewport_w: int, label: str) -> None:
    scroll_w = page.evaluate("() => document.documentElement.scrollWidth")
    assert scroll_w <= viewport_w + 1, f"[{label}] Horizontal overflow: scrollWidth={scroll_w} > {viewport_w}"


def _drag_slider_to_fraction(page: Page, test_id: str, frac: float) -> None:
    slider = page.locator(f'[data-testid="{test_id}"] [role="slider"]').first
    slider.scroll_into_view_if_needed()
    box = slider.bounding_box()
    assert box is not None and box["width"] > 20, f"Slider {test_id} has invalid bounding box: {box}"
    start_x = box["x"] + box["width"] * 0.5
    end_x = box["x"] + box["width"] * max(0.02, min(0.98, frac))
    y = box["y"] + box["height"] * 0.5
    page.mouse.move(start_x, y)
    page.mouse.down()
    page.mouse.move(end_x, y, steps=8)
    page.mouse.up()


@pytest.fixture(scope="module")
def preview_server():
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if not dist_index.exists():
        subprocess.run(["npm", "run", "build"], cwd=str(FRONTEND_DIR), check=True)

    port = _free_port()
    proc = subprocess.Popen(
        ["npx", "vite", "preview", "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_http_ok(base_url)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.parametrize(
    "device_tag,viewport",
    [
        ("iphone_390x844", {"width": 390, "height": 844}),
        ("android_412x915", {"width": 412, "height": 915}),
    ],
)
def test_mobile_end_to_end_flows(
    preview_server: str,
    tmp_path: Path,
    device_tag: str,
    viewport: Dict[str, int],
):
    portrait_path = _make_sample_portrait_file(tmp_path)
    screenshot_root = os.environ.get("CEIVI_SCREENSHOT_DIR")
    shot_dir = Path(screenshot_root) / device_tag if screenshot_root else None
    if shot_dir:
        shot_dir.mkdir(parents=True, exist_ok=True)

    def snap(page: Page, name: str) -> None:
        if shot_dir:
            page.screenshot(path=str(shot_dir / f"{name}.png"), animations="disabled")

    # Pre-built mock binary assets
    mask_person = _make_png_mask(256, 340, "person")
    mask_face = _make_png_mask(256, 340, "face")
    mask_bg = _make_png_mask(256, 340, "background")
    ng_png = _make_neutral_gray_png(256, 340)
    blemish_jpg = _make_rgb_plate_jpg(256, 340, (226, 198, 180))
    deep_jpg = _make_rgb_plate_jpg(256, 340, (232, 206, 190))
    inpaint_jpg = _make_rgb_plate_jpg(256, 340, (190, 205, 220))

    api_calls: Dict[str, List[str]] = {
        "health": [],
        "analyze": [],
        "matting": [],
        "auto_color": [],
        "inpaint": [],
    }

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ],
        )
        context = browser.new_context(
            viewport=viewport,
            device_scale_factor=2,
            is_mobile=True,
            has_touch=True,
            accept_downloads=True,
        )
        page = context.new_page()

        console_errors: List[str] = []
        page_errors: List[str] = []
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        def handle_api(route: Route) -> None:
            url = route.request.url
            path = "/" + url.split("://", 1)[1].split("/", 1)[1].split("?", 1)[0]

            if path == "/api/health":
                api_calls["health"].append(url)
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "status": "ok",
                            "version": "3.0.0",
                            "features": {"deepRetouch": True},
                            "models": {"face": "CPU"},
                        }
                    ),
                )
                return

            if path == "/api/analyze/portrait/jobs":
                post_data = route.request.post_data_buffer or b""
                is_deep = b'name="deep_retouch"' in post_data
                api_calls["analyze"].append("deep" if is_deep else "standard")
                deltas = {
                    "neutralGrayDelta": "/api/cache/mock/ng.png",
                    "blemishDelta": "/api/cache/mock/blemish.jpg",
                    "wrinkleDelta": "/api/cache/mock/blemish.jpg",
                }
                if is_deep:
                    deltas["deepRetouchDelta"] = "/api/cache/mock/deep.jpg"
                result = {
                    "photoHash": "mock_hash_deep" if is_deep else "mock_hash_std",
                    "width": 900,
                    "height": 1200,
                    "faces": [
                        {
                            "id": "face_0",
                            "label": "人物 1",
                            "role": "female_adult",
                            "bbox": [0.28, 0.18, 0.42, 0.40],
                            "landmarks": [],
                            "keyPoints": {
                                "forehead": [0.50, 0.21],
                                "chin": [0.50, 0.56],
                                "leftEye": [0.42, 0.34],
                                "rightEye": [0.58, 0.34],
                                "leftCheek": [0.33, 0.41],
                                "rightCheek": [0.67, 0.41],
                                "leftJaw": [0.36, 0.49],
                                "rightJaw": [0.64, 0.49],
                                "noseTip": [0.50, 0.42],
                                "leftMouth": [0.43, 0.49],
                                "rightMouth": [0.57, 0.49],
                            },
                        }
                    ],
                    "pose": None,
                    "masks": {
                        "person": "/api/cache/mock/person.png",
                        "faceSkin": "/api/cache/mock/face.png",
                        "skin": "/api/cache/mock/face.png",
                        "background": "/api/cache/mock/bg.png",
                    },
                    "deltas": deltas,
                    "cleanBgPlate": "",
                    "timingMs": 18.5,
                    **(
                        {"deepRetouch": {"requested": True, "applied": True, "available": True}}
                        if is_deep
                        else {}
                    ),
                }
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "jobId": "job_mock_1",
                            "kind": "analyze_portrait",
                            "status": "completed",
                            "stage": "done",
                            "stageLabel": "完成",
                            "progress": 100,
                            "elapsedMs": 18.5,
                            "result": result,
                            "error": None,
                            "retryable": False,
                        }
                    ),
                )
                return

            if path == "/api/matting":
                api_calls["matting"].append(url)
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "photoHash": "mock_matting",
                            "alphaMatteUrl": "/api/cache/mock/person.png",
                            "decontaminatedFgUrl": "/api/cache/mock/blemish.jpg",
                            "timingMs": 25.0,
                        }
                    ),
                )
                return

            if path == "/api/auto-color":
                api_calls["auto_color"].append(url)
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "photoHash": "mock_auto",
                            "temp": 14,
                            "tint": -3,
                            "exposure": 0.35,
                            "contrast": 14,
                            "highlights": -16,
                            "shadows": 16,
                            "whites": 6,
                            "blacks": -4,
                            "timingMs": 11.0,
                        }
                    ),
                )
                return

            if path == "/api/inpaint":
                api_calls["inpaint"].append(url)
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "photoHash": "mock_inpaint",
                            "resultUrl": "/api/cache/mock/inpaint.jpg",
                            "timingMs": 32.0,
                        }
                    ),
                )
                return

            if path == "/api/cache/mock/person.png":
                route.fulfill(status=200, content_type="image/png", body=mask_person)
                return
            if path == "/api/cache/mock/face.png":
                route.fulfill(status=200, content_type="image/png", body=mask_face)
                return
            if path == "/api/cache/mock/bg.png":
                route.fulfill(status=200, content_type="image/png", body=mask_bg)
                return
            if path == "/api/cache/mock/ng.png":
                route.fulfill(status=200, content_type="image/png", body=ng_png)
                return
            if path == "/api/cache/mock/blemish.jpg":
                route.fulfill(status=200, content_type="image/jpeg", body=blemish_jpg)
                return
            if path == "/api/cache/mock/deep.jpg":
                route.fulfill(status=200, content_type="image/jpeg", body=deep_jpg)
                return
            if path == "/api/cache/mock/inpaint.jpg":
                route.fulfill(status=200, content_type="image/jpeg", body=inpaint_jpg)
                return

            route.fallback()

        page.route("**/api/**", handle_api)

        # 1. Home Screen + Settings Sheet
        page.goto(preview_server, wait_until="networkidle")
        page.wait_for_selector('[data-testid="home-screen"]')
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:home_empty")
        snap(page, "01_home_empty")

        page.click('[data-testid="home-settings-btn"]')
        page.wait_for_selector('[data-testid="settings-sheet"]')
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:settings")
        snap(page, "02_settings")
        page.locator('[data-testid="settings-sheet"] button[aria-label="关闭弹窗"]').click(
            position={"x": 24, "y": 40}
        )
        page.wait_for_selector('[data-testid="settings-sheet"]', state="detached")

        # 2. Import real portrait photo
        with page.expect_file_chooser() as fc_info:
            page.click('[data-testid="home-import-btn"]')
        fc_info.value.set_files(str(portrait_path))

        page.wait_for_selector('[data-testid="editor-screen"]')
        page.wait_for_selector('[data-testid="presets-tab"]')
        # Wait for live preset thumbnail images + portrait analysis to finish
        page.wait_for_function(
            """() => {
                const imgs = document.querySelectorAll('[data-testid="presets-tab"] img[src^="data:image/jpeg"]');
                return imgs.length >= 3;
            }""",
            timeout=15000,
        )
        page.wait_for_timeout(300)

        assert len(api_calls["analyze"]) >= 1, "Portrait analysis should run on photo open"
        assert len(api_calls["matting"]) == 0, "Matting must NOT run before entering Background tab"

        base_rgb = _capture_webgl_canvas_rgb(page)
        assert_valid_canvas_image(base_rgb, label=f"{device_tag}:initial_canvas")
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:presets_initial")

        # 3. Presets Tab — apply preset & verify real WebGL pixel delta
        page.click('[data-testid="preset-card-portrait-cream"]')
        page.wait_for_timeout(350)
        preset_rgb = _capture_webgl_canvas_rgb(page)
        assert_valid_canvas_image(preset_rgb, label=f"{device_tag}:preset_cream")
        preset_diff = compute_pixel_diff(base_rgb, preset_rgb)
        assert preset_diff.rmse > 1.5, f"Preset cream caused no visible change: rmse={preset_diff.rmse}"
        snap(page, "03_presets")

        # Switch category to B&W and back to Portrait
        page.click('[data-testid="preset-cat-bw"]')
        page.wait_for_timeout(200)
        page.click('[data-testid="preset-card-bw-soft"]')
        page.wait_for_timeout(350)
        bw_rgb = _capture_webgl_canvas_rgb(page)
        bw_diff = compute_pixel_diff(preset_rgb, bw_rgb)
        assert bw_diff.rmse > 4.0, f"B&W preset caused insufficient change: rmse={bw_diff.rmse}"

        # Reset back to portrait-cream so portrait looks great in subsequent screenshots
        page.click('[data-testid="preset-cat-portrait"]')
        page.wait_for_timeout(150)
        page.click('[data-testid="preset-card-portrait-cream"]')
        page.wait_for_timeout(250)

        # Verify Compare button shows original while pressed
        cmp_btn = page.locator('[data-testid="compare-original-btn"]')
        cmp_box = cmp_btn.bounding_box()
        assert cmp_box is not None
        page.mouse.move(cmp_box["x"] + cmp_box["width"] / 2, cmp_box["y"] + cmp_box["height"] / 2)
        page.mouse.down()
        page.wait_for_timeout(200)
        page.wait_for_selector('[data-testid="comparing-original-badge"]')
        comparing_rgb = _capture_webgl_canvas_rgb(page)
        cmp_diff = compute_pixel_diff(base_rgb, comparing_rgb)
        assert cmp_diff.rmse < 2.0, f"Compare original did not match base image: rmse={cmp_diff.rmse}"
        page.mouse.up()
        page.wait_for_timeout(150)

        # 4. Beauty Tab — adjust smoothing + toggle deep retouch
        page.click('[data-testid="tab-beauty"]')
        page.wait_for_selector('[data-testid="beauty-tab"]')
        before_beauty = _capture_webgl_canvas_rgb(page)
        _drag_slider_to_fraction(page, "beauty-slider", 0.72)
        page.wait_for_timeout(300)
        after_beauty = _capture_webgl_canvas_rgb(page)
        beauty_diff = compute_pixel_diff(before_beauty, after_beauty)
        assert beauty_diff.rmse > 0.4, f"Beauty slider caused no pixel change: rmse={beauty_diff.rmse}"

        # Toggle deep retouch -> triggers backend with deep_retouch=true
        page.click('[data-testid="deep-retouch-toggle"]')
        page.wait_for_timeout(350)
        assert "deep" in api_calls["analyze"], "Deep retouch toggle did not submit deep_retouch=true"
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:beauty")
        snap(page, "04_beauty")

        # 5. Adjust Tab — Auto Color + Exposure + Pro Sheet (Curve + HSL)
        page.click('[data-testid="tab-adjust"]')
        page.wait_for_selector('[data-testid="adjust-tab"]')
        before_auto = _capture_webgl_canvas_rgb(page)
        page.click('[data-testid="auto-color-btn"]')
        page.wait_for_timeout(350)
        assert len(api_calls["auto_color"]) == 1, "Auto color API was not called"
        after_auto = _capture_webgl_canvas_rgb(page)
        auto_diff = compute_pixel_diff(before_auto, after_auto)
        assert auto_diff.rmse > 2.0, f"Auto color caused no visible change: rmse={auto_diff.rmse}"
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:adjust")
        snap(page, "05_adjust")

        # Open Pro Adjust Sheet (Curves + HSL)
        pro_chip = page.locator('[data-testid="tool-chip-pro"]')
        pro_chip.scroll_into_view_if_needed()
        pro_chip.click()
        page.wait_for_selector('[data-testid="pro-adjust-sheet"]')
        curve_svg = page.locator('[data-testid="curve-svg"]')
        cbox = curve_svg.bounding_box()
        assert cbox is not None
        page.mouse.move(cbox["x"] + cbox["width"] * 0.5, cbox["y"] + cbox["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(cbox["x"] + cbox["width"] * 0.5, cbox["y"] + cbox["height"] * 0.38, steps=5)
        page.mouse.up()
        page.wait_for_timeout(200)
        snap(page, "06_pro_curve")

        # Switch to HSL panel
        page.click('[data-testid="pro-mode-switch-hsl"]')
        page.wait_for_selector('[data-testid="pro-hsl-panel"]')
        _drag_slider_to_fraction(page, "hsl-slider-s", 0.65)
        page.wait_for_timeout(200)
        snap(page, "07_pro_hsl")

        # Close Pro Sheet
        page.locator('[data-testid="pro-adjust-sheet"] button[aria-label="关闭弹窗"]').click(
            position={"x": 24, "y": 40}
        )
        page.wait_for_selector('[data-testid="pro-adjust-sheet"]', state="detached")

        # 6. Background Tab — lazy matting + solid background replacement
        page.click('[data-testid="tab-background"]')
        page.wait_for_selector('[data-testid="background-tab"]')
        page.wait_for_timeout(350)
        assert len(api_calls["matting"]) == 1, f"Expected lazy matting call=1, got {len(api_calls['matting'])}"
        before_bg = _capture_webgl_canvas_rgb(page)
        page.click('[data-testid="tool-chip-solid"]')
        page.wait_for_timeout(350)
        after_bg = _capture_webgl_canvas_rgb(page)
        bg_diff = compute_pixel_diff(before_bg, after_bg)
        assert bg_diff.rmse > 5.0, f"Solid background swap had no visible effect: rmse={bg_diff.rmse}"
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:background")
        snap(page, "08_background")
        # Restore original background for clean portrait in remaining screens
        page.click('[data-testid="tool-chip-original"]')
        page.wait_for_timeout(200)

        # 7. Crop Tab — aspect ratio + rotate 90° + flip H
        page.click('[data-testid="tab-crop"]')
        page.wait_for_selector('[data-testid="crop-tab"]')
        page.wait_for_selector('[data-testid="crop-overlay"]')
        page.click('[data-testid="crop-aspect-3:4"]')
        page.wait_for_timeout(200)
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:crop")
        snap(page, "09_crop")
        page.click('[data-testid="crop-rotate90-btn"]')
        page.wait_for_timeout(200)
        page.click('[data-testid="crop-fliph-btn"]')
        page.wait_for_timeout(200)
        page.click('[data-testid="crop-reset-btn"]')
        page.wait_for_timeout(200)

        # 8. Erase Tab — paint coral stroke + call /api/inpaint
        page.click('[data-testid="tab-erase"]')
        page.wait_for_selector('[data-testid="erase-tab"]')
        overlay = page.locator('[data-testid="erase-canvas-overlay"]')
        obox = overlay.bounding_box()
        assert obox is not None
        page.mouse.move(obox["x"] + obox["width"] * 0.65, obox["y"] + obox["height"] * 0.30)
        page.mouse.down()
        page.mouse.move(obox["x"] + obox["width"] * 0.72, obox["y"] + obox["height"] * 0.55, steps=10)
        page.mouse.up()
        page.wait_for_timeout(150)
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:erase")
        snap(page, "10_erase")

        with page.expect_response("**/api/inpaint", timeout=15000):
            page.click('[data-testid="erase-inpaint-btn"]')
        page.wait_for_timeout(250)
        assert len(api_calls["inpaint"]) == 1, "Inpaint endpoint was not called"

        # Undo inpaint cleanly
        page.click('[data-testid="editor-undo-btn"]')
        page.wait_for_timeout(150)

        # 9. Export Sheet — render full-res JPEG and verify downloaded file
        page.click('[data-testid="editor-export-btn"]')
        page.wait_for_selector('[data-testid="export-sheet"]')
        _assert_no_horizontal_overflow(page, viewport["width"], f"{device_tag}:export")
        snap(page, "11_export")

        page.click('[data-testid="export-size-switch-2k"]')
        with page.expect_download(timeout=20000) as dl_info:
            page.click('[data-testid="export-save-btn"]')
        dl = dl_info.value
        dl_path = tmp_path / f"{device_tag}_{dl.suggested_filename}"
        dl.save_as(str(dl_path))
        exp_stats = validate_exported_jpeg(dl_path)
        assert exp_stats.width >= 200 and exp_stats.height >= 200

        # 10. Navigate back to Home & verify IndexedDB Recent Edits persistence
        page.click('[data-testid="editor-back-btn"]')
        page.wait_for_selector('[data-testid="home-recent-grid"]')
        page.wait_for_timeout(250)
        snap(page, "12_home_with_recent")

        # Reload page to confirm IndexedDB persistence survives reload
        page.reload(wait_until="networkidle")
        page.wait_for_selector('[data-testid="home-recent-grid"]')
        cards = page.locator('[data-testid^="recent-card-"]')
        assert cards.count() >= 1, "Recent edit did not persist in IndexedDB across reload"

        # Assert zero console/page errors
        assert console_errors == [], f"[{device_tag}] Console errors detected: {console_errors}"
        assert page_errors == [], f"[{device_tag}] Uncaught page errors detected: {page_errors}"

        context.close()
        browser.close()
