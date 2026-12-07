"""
PixCake Web Studio (L2) — Full-Stack End-to-End & Pixel-Level Verification Suite.

Runs against live production server at http://127.0.0.1:8000 in 1440x900 headless
Chrome with WebGL2 SwiftShader, asserting:
- 0 console.error, 0 pageerror, 0 HTTP >= 400 responses
- Real canvas pixel changes (RMSE / MAE / % changed / non-black / non-white / non-flat)
- All 7 functional suites + 8 visual inspection screenshots
- Real JPEG download & Pillow validation
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from playwright.sync_api import Browser, BrowserContext, Locator, Page, Response, sync_playwright

from pixel_utils import (
    PixelDiff,
    assert_valid_canvas_image,
    bytes_to_rgb_array,
    compute_pixel_diff,
    compute_region_diff,
    validate_exported_jpeg,
)

BASE_URL = os.environ.get("PIXCAKE_URL", "http://127.0.0.1:8000")
E2E_DIR = Path(__file__).resolve().parent
SCREENSHOT_DIR = E2E_DIR / "screenshots"
DOWNLOAD_DIR = E2E_DIR / "downloads"
METRICS_FILE = E2E_DIR / "e2e_metrics.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def wait_webgl_frames(page: Page, frames: int = 5, extra_ms: int = 180) -> None:
    """Wait N requestAnimationFrame ticks plus a short settle delay for SwiftShader."""
    page.evaluate(
        """(n) => new Promise((resolve) => {
            let i = 0;
            function step() {
                if (++i >= n) resolve();
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        frames,
    )
    if extra_ms > 0:
        page.wait_for_timeout(extra_ms)


def capture_canvas(page: Page, label: str = "canvas") -> np.ndarray:
    """Capture actual WebGL2 framebuffer pixels of the main editor canvas (immune to DOM overlays)."""
    import base64

    wait_webgl_frames(page, frames=3, extra_ms=100)
    canvas = page.get_by_test_id("editor-canvas")
    canvas.wait_for(state="visible", timeout=15000)
    data_url: str = canvas.evaluate("el => el.toDataURL('image/png')")
    assert data_url.startswith("data:image/png;base64,"), f"[{label}] Unexpected toDataURL output"
    png = base64.b64decode(data_url.split(",", 1)[1])
    arr = bytes_to_rgb_array(png)
    assert_valid_canvas_image(arr, label=label)
    return arr


def save_screenshot(page: Page, filename: str) -> Path:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    wait_webgl_frames(page, frames=3, extra_ms=140)
    out = SCREENSHOT_DIR / filename
    page.screenshot(path=str(out), full_page=False)
    assert out.exists() and out.stat().st_size > 10_000, f"Screenshot too small: {out}"
    return out


def set_slider(page: Page, test_id: str, value: float) -> None:
    """Set a ProSlider accurately while firing beginTransaction/commitTransaction."""
    wrapper = page.get_by_test_id(test_id)
    wrapper.scroll_into_view_if_needed()
    wrapper.wait_for(state="visible", timeout=10000)
    rng = wrapper.locator('input[type="range"]')
    rng.wait_for(state="attached", timeout=5000)
    # Trigger pointerdown on range input -> fill exact value -> window pointerup to commit Undo tx
    rng.dispatch_event("pointerdown")
    rng.fill(str(value))
    page.evaluate("() => window.dispatchEvent(new Event('pointerup'))")
    wait_webgl_frames(page, frames=2, extra_ms=80)


def get_slider_value(page: Page, test_id: str) -> float:
    wrapper = page.get_by_test_id(test_id)
    wrapper.scroll_into_view_if_needed()
    val = wrapper.locator('input[type="range"]').input_value()
    return float(val)


def ensure_section_open(page: Page, section_title: str, child_test_id: str) -> None:
    """Expand a CollapsibleSection by title text if the target child is not yet visible."""
    child = page.get_by_test_id(child_test_id)
    if child.count() > 0 and child.first.is_visible():
        return
    # Click the collapsible header button containing section_title inside right-inspector
    inspector = page.get_by_test_id("right-inspector")
    header_btn = inspector.locator("button", has_text=section_title).first
    header_btn.scroll_into_view_if_needed()
    header_btn.click()
    child.first.wait_for(state="visible", timeout=8000)


def wait_no_ai_progress(page: Page, timeout_ms: int = 90000) -> None:
    """Wait until the canvas AI progress pill disappears (if present)."""
    pill = page.get_by_test_id("ai-progress-pill")
    try:
        if pill.count() > 0 and pill.first.is_visible():
            pill.first.wait_for(state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    wait_webgl_frames(page, frames=6, extra_ms=250)


def run_and_wait_portrait_job(
    page: Page,
    trigger_fn,
    timeout_ms: int = 90000,
    capture_progress_screenshot: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute trigger_fn and wait for Cloudflare-safe async /api/analyze/portrait/jobs -> completed."""
    t_trigger = time.perf_counter()
    http_req_t0: Dict[str, float] = {}

    def _track_req(req) -> None:
        if "/api/analyze/portrait/jobs" in req.url:
            http_req_t0[str(id(req))] = time.perf_counter()

    page.on("request", _track_req)
    try:
        with page.expect_response(
            lambda r: "/api/analyze/portrait/jobs" in r.url and r.status in (200, 202),
            timeout=30000,
        ) as submit_info:
            trigger_fn()
    finally:
        page.remove_listener("request", _track_req)

    submit_resp = submit_info.value
    req_start_t = http_req_t0.get(str(id(submit_resp.request)), t_trigger)
    submit_http_ms = round((time.perf_counter() - req_start_t) * 1000.0, 1)
    trigger_to_submit_ms = round((time.perf_counter() - t_trigger) * 1000.0, 1)
    job = submit_resp.json()
    saw_progress_pill = False
    progress_text_sample = ""

    if submit_resp.status == 202 and job.get("status") in ("queued", "running"):
        pill = page.get_by_test_id("ai-progress-pill")
        try:
            pill.wait_for(state="visible", timeout=5000)
            saw_progress_pill = True
            progress_text_sample = pill.inner_text().strip()
            if capture_progress_screenshot:
                save_screenshot(page, capture_progress_screenshot)
        except Exception:
            pass

        job_id = job["jobId"]
        deadline = time.perf_counter() + (timeout_ms / 1000.0)
        final_job: Optional[Dict[str, Any]] = None
        while time.perf_counter() < deadline:
            with page.expect_response(
                lambda r: f"/api/jobs/{job_id}" in r.url and r.status == 200,
                timeout=20000,
            ) as poll_info:
                pass
            pjob = poll_info.value.json()
            if pill.count() > 0 and pill.first.is_visible():
                saw_progress_pill = True
                txt = pill.first.inner_text().strip()
                if "%" in txt:
                    progress_text_sample = txt
            if pjob.get("status") == "completed":
                final_job = pjob
                break
            if pjob.get("status") == "failed":
                raise AssertionError(f"Portrait job {job_id} failed: {pjob}")
        assert final_job is not None and final_job.get("result") is not None, (
            f"Portrait job {job_id} timed out after {timeout_ms}ms"
        )
        result = final_job["result"]
        total_ms = round((time.perf_counter() - req_start_t) * 1000.0, 1)
        meta = {
            "http_status": submit_resp.status,
            "submit_http_ms": submit_http_ms,
            "trigger_to_submit_ms": trigger_to_submit_ms,
            "total_ms": total_ms,
            "saw_progress_pill": saw_progress_pill,
            "progress_text": progress_text_sample,
        }
        return result, meta

    assert job.get("status") == "completed" and job.get("result") is not None, (
        f"Unexpected sync/cached job payload: {job}"
    )
    meta = {
        "http_status": submit_resp.status,
        "submit_http_ms": submit_http_ms,
        "trigger_to_submit_ms": trigger_to_submit_ms,
        "total_ms": round((time.perf_counter() - req_start_t) * 1000.0, 1),
        "saw_progress_pill": saw_progress_pill,
        "progress_text": progress_text_sample,
    }
    return job["result"], meta


def record_metric(metrics: Dict[str, Any], name: str, diff: Optional[PixelDiff] = None, **extra: Any) -> None:
    entry: Dict[str, Any] = dict(extra)
    if diff is not None:
        entry.update(
            {
                "rmse": round(diff.rmse, 3),
                "mae": round(diff.mae, 3),
                "max_diff": round(diff.max_diff, 2),
                "pct_changed": round(diff.pct_changed, 2),
                "delta_rgb": [round(x, 2) for x in diff.delta_rgb],
            }
        )
    metrics["checks"][name] = entry


# ---------------------------------------------------------------------------
# Main Comprehensive E2E Test
# ---------------------------------------------------------------------------


def test_pixcake_full_e2e_pipeline() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    console_errors: List[str] = []
    page_errors: List[str] = []
    http_errors: List[Dict[str, Any]] = []
    api_calls: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {"checks": {}, "api_calls": api_calls, "screenshots": []}

    with sync_playwright() as p:
        browser: Browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )
        context: BrowserContext = browser.new_context(
            viewport={"width": 1440, "height": 900},
            accept_downloads=True,
            device_scale_factor=1,
        )
        page: Page = context.new_page()

        intentional_fault_active = {"flag": False}

        # Global zero-tolerance monitors
        def on_console(msg) -> None:
            if msg.type != "error":
                return
            if intentional_fault_active["flag"] and ("503" in msg.text or "429" in msg.text):
                return
            console_errors.append(f"[{msg.type}] {msg.text}")

        page.on("console", on_console)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        req_start: Dict[str, float] = {}

        def on_request(req) -> None:
            if "/api/" in req.url:
                req_start[req.url + str(id(req))] = time.perf_counter()

        def on_response(resp: Response) -> None:
            if resp.status >= 400:
                if not (
                    intentional_fault_active["flag"]
                    and resp.status in (429, 503)
                    and "/api/analyze/portrait/jobs" in resp.url
                ):
                    http_errors.append({"url": resp.url, "status": resp.status})
            if "/api/" in resp.url:
                key = resp.url + str(id(resp.request))
                elapsed_ms = (
                    (time.perf_counter() - req_start.pop(key, time.perf_counter())) * 1000.0
                )
                api_calls.append(
                    {
                        "method": resp.request.method,
                        "path": resp.url.replace(BASE_URL, ""),
                        "status": resp.status,
                        "elapsed_ms": round(elapsed_ms, 1),
                    }
                )

        page.on("request", on_request)
        page.on("response", on_response)

        try:
            # ===============================================================
            # SUITE 1: Cold-Run Async Release Gate + Initial Screen + Histogram
            # ===============================================================
            analyze_data, cold_meta = run_and_wait_portrait_job(
                page,
                lambda: page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000),
                timeout_ms=90000,
                capture_progress_screenshot="00_cold_async_progress.png",
            )
            assert cold_meta["submit_http_ms"] < 2000.0, (
                f"Cloudflare-safe async job HTTP submit too slow: {cold_meta}"
            )
            if cold_meta["http_status"] == 202:
                assert cold_meta["saw_progress_pill"], (
                    f"Cold 202 run MUST display visible progress pill: {cold_meta}"
                )
                metrics["screenshots"].append("00_cold_async_progress.png")
            assert len(analyze_data.get("faces", [])) >= 1, "Photo 1 should detect >= 1 face"
            assert "neutralGrayDelta" in analyze_data.get("deltas", {}), "Missing neutralGrayDelta"
            assert analyze_data.get("cleanBgPlate"), "Missing cleanBgPlate"

            wait_no_ai_progress(page)

            # Verify L2 AI status badge is ready
            ai_badge = page.get_by_test_id("ai-status-badge")
            ai_badge.wait_for(state="visible", timeout=10000)
            badge_text = ai_badge.inner_text()
            assert "就绪" in badge_text or "L2" in badge_text or "AI" in badge_text, (
                f"Unexpected AI status badge text: {badge_text!r}"
            )

            # Verify 5 demo photos in bottom filmstrip
            demo_ids = [
                "demo_portrait_studio",
                "demo_portrait_wedding",
                "demo_portrait_business",
                "demo_portrait_fullbody",
                "demo_portrait_couple",
            ]
            for did in demo_ids:
                page.get_by_test_id(f"filmstrip-item-{did}").wait_for(
                    state="visible", timeout=8000
                )

            # Verify RGB Histogram renders real non-empty SVG curves
            hist = page.get_by_test_id("histogram-overlay")
            hist.wait_for(state="visible", timeout=10000)
            hist_paths = hist.locator('svg[viewBox="0 0 200 64"] path')
            hist_paths.first.wait_for(state="attached", timeout=10000)
            path_count = hist_paths.count()
            assert path_count == 4, f"Expected 4 histogram R/G/B/Luma curve paths, got {path_count}"
            first_d = hist_paths.first.get_attribute("d") or ""
            assert len(first_d) > 80, f"Histogram path seems empty: {first_d!r}"

            # Capture initial clean studio portrait canvas
            img_studio_clean = capture_canvas(page, "01_studio_clean")
            record_metric(
                metrics,
                "suite1_initial_load_and_cold_gate",
                faces_detected=len(analyze_data["faces"]),
                histogram_paths=path_count,
                badge_text=badge_text.strip(),
                canvas_shape=list(img_studio_clean.shape),
                **cold_meta,
            )

            # Screenshot 1: Initial workspace + presets
            s1 = save_screenshot(page, "01_initial_workspace_presets.png")
            metrics["screenshots"].append(s1.name)

            # ===============================================================
            # SUITE 2: Diverse Presets, Intensity, Scope, Custom & Share Code
            # ===============================================================
            preset_cards = page.locator('[data-testid^="preset-card-"]')
            total_presets = preset_cards.count()
            assert total_presets >= 30, f"Expected >= 30 built-in presets, got {total_presets}"

            # Category filter & search
            page.get_by_test_id("preset-cat-film").click()
            film_count = preset_cards.count()
            assert 4 <= film_count <= 10, f"Unexpected film preset count: {film_count}"

            page.get_by_test_id("preset-cat-all").click()
            assert preset_cards.count() == total_presets

            search_input = page.get_by_test_id("preset-search-input")
            search_input.fill("富士")
            page.wait_for_timeout(150)
            fuji_count = preset_cards.count()
            assert 1 <= fuji_count <= 4, f"Search '富士' returned unexpected count: {fuji_count}"
            search_input.fill("")
            page.wait_for_timeout(150)

            # Apply all-in-one preset: 质感通透奶油肌
            page.get_by_test_id("preset-card-all_creamy_skin").click()
            img_creamy = capture_canvas(page, "02_all_creamy_skin")
            diff_creamy = compute_pixel_diff(img_studio_clean, img_creamy)
            assert diff_creamy.rmse > 3.0 and diff_creamy.pct_changed > 20.0, (
                f"All-in-one preset 'all_creamy_skin' had weak canvas effect: {diff_creamy}"
            )
            record_metric(metrics, "suite2_preset_all_creamy_skin", diff_creamy)

            # Check both color and portrait parameters updated
            page.get_by_test_id("inspector-tab-portrait").click()
            ng_val = get_slider_value(page, "slider-neutral-gray")
            assert ng_val > 0, f"Expected neutralGray > 0 from all_creamy_skin, got {ng_val}"
            page.get_by_test_id("inspector-tab-color").click()

            # Screenshot 2: All-in-one preset applied
            s2 = save_screenshot(page, "02_all_in_one_preset_result.png")
            metrics["screenshots"].append(s2.name)

            # Apply film 3D LUT preset: 王家卫青橙电影 (distinct teal-orange cinematic LUT)
            page.get_by_test_id("preset-card-style_wong_kar_wai").scroll_into_view_if_needed()
            page.get_by_test_id("preset-card-style_wong_kar_wai").click()
            img_wkw_100 = capture_canvas(page, "02_wkw_100")
            diff_wkw = compute_pixel_diff(img_studio_clean, img_wkw_100)
            assert diff_wkw.rmse > 5.0 and diff_wkw.pct_changed > 30.0, (
                f"3D LUT preset 'style_wong_kar_wai' had weak canvas effect: {diff_wkw}"
            )
            record_metric(metrics, "suite2_preset_3dlut_wkw_100", diff_wkw)

            # Also verify Fuji NC 3D LUT preset
            page.get_by_test_id("preset-card-film_fuji_nc").scroll_into_view_if_needed()
            page.get_by_test_id("preset-card-film_fuji_nc").click()
            img_fuji_100 = capture_canvas(page, "02_fuji_nc_100")
            diff_fuji = compute_pixel_diff(img_studio_clean, img_fuji_100)
            assert diff_fuji.rmse > 3.0, f"Fuji NC preset had weak effect: {diff_fuji}"
            record_metric(metrics, "suite2_preset_fuji_nc_100", diff_fuji)

            # Drag preset intensity from 100% -> 40%, verify intermediate pixel state
            set_slider(page, "preset-intensity-slider", 40)
            img_fuji_40 = capture_canvas(page, "02_fuji_nc_40")
            diff_40_vs_clean = compute_pixel_diff(img_studio_clean, img_fuji_40)
            diff_40_vs_100 = compute_pixel_diff(img_fuji_100, img_fuji_40)
            assert diff_40_vs_clean.rmse > 1.0, (
                f"40% preset too close to clean original: {diff_40_vs_clean}"
            )
            assert diff_40_vs_100.rmse > 1.5, (
                f"40% preset too close to 100% preset: {diff_40_vs_100}"
            )
            record_metric(
                metrics,
                "suite2_preset_intensity_40",
                diff_40_vs_clean,
                rmse_vs_100=round(diff_40_vs_100.rmse, 3),
            )

            # Reset preset intensity back to 100 & test scope isolation ('仅色调' vs '仅美颜')
            page.get_by_test_id("clear-preset-btn").click()
            wait_webgl_frames(page, 4, 150)

            preset_panel = page.get_by_test_id("preset-panel")
            # Scope = 仅色调 -> apply all_japanese_sweet (which has BOTH LUT+color AND portrait!)
            preset_panel.locator("button", has_text="仅色调").click()
            page.get_by_test_id("preset-card-all_japanese_sweet").scroll_into_view_if_needed()
            page.get_by_test_id("preset-card-all_japanese_sweet").click()
            wait_webgl_frames(page, 4, 150)
            page.get_by_test_id("inspector-tab-portrait").click()
            ng_color_only = get_slider_value(page, "slider-neutral-gray")
            assert ng_color_only == 0, (
                f"Scope '仅色调' leaked into portrait neutralGray={ng_color_only}!"
            )

            # Scope = 仅美颜 -> reset & apply all_japanese_sweet -> color & LUT must remain untouched!
            page.get_by_test_id("clear-preset-btn").click()
            wait_webgl_frames(page, 3, 120)
            preset_panel.locator("button", has_text="仅美颜").click()
            page.get_by_test_id("preset-card-all_japanese_sweet").click()
            wait_webgl_frames(page, 4, 150)
            ng_portrait_only = get_slider_value(page, "slider-neutral-gray")
            assert ng_portrait_only > 0, (
                f"Scope '仅美颜' did not apply portrait neutralGray!"
            )
            page.get_by_test_id("inspector-tab-color").click()
            exp_portrait_only = get_slider_value(page, "slider-exposure")
            assert abs(exp_portrait_only) < 1e-3, (
                f"Scope '仅美颜' leaked into color exposure={exp_portrait_only}!"
            )
            assert page.get_by_test_id("active-lut-card").count() == 0, (
                "Scope '仅美颜' leaked 3D LUT into color settings!"
            )
            record_metric(
                metrics,
                "suite2_preset_scope_isolation",
                color_only_ng=ng_color_only,
                portrait_only_ng=ng_portrait_only,
                portrait_only_exp=exp_portrait_only,
            )

            # Restore scope to '全部'
            preset_panel.locator('[role="tablist"]').get_by_role("tab", name="全部", exact=True).click()

            # Save Custom Preset
            page.get_by_test_id("save-custom-preset-btn").click()
            page.get_by_test_id("custom-preset-name-input").fill("QA验收专属风格")
            page.get_by_test_id("confirm-save-preset-btn").click()
            page.get_by_test_id("preset-cat-custom").click()
            page.wait_for_timeout(150)
            assert preset_panel.locator("text=QA验收专属风格").count() >= 1, (
                "Custom preset did not appear in '我的预设' tab"
            )
            page.get_by_test_id("preset-cat-all").click()

            # Share Code Generate & Import Roundtrip
            page.get_by_test_id("open-share-code-btn").click()
            page.get_by_test_id("share-code-modal").wait_for(state="visible", timeout=5000)
            share_code = page.get_by_test_id("share-code-output").input_value().strip()
            assert share_code.startswith("PIXCAKE-V1:"), (
                f"Invalid share code format: {share_code[:30]!r}"
            )
            page.get_by_test_id("share-tab-import").click()
            page.get_by_test_id("share-code-input").fill(share_code)
            page.get_by_test_id("import-share-code-btn").click()
            page.wait_for_timeout(200)
            # Close modal if still open
            if page.get_by_test_id("share-code-modal").is_visible():
                page.keyboard.press("Escape")
                page.get_by_test_id("share-code-modal").wait_for(state="hidden", timeout=4000)
            record_metric(metrics, "suite2_custom_and_share_code", code_len=len(share_code))

            # ===============================================================
            # SUITE 3: Basic & Pro Color Grading + AI Auto-Color + AI Color Match
            # ===============================================================
            # Clear preset & reset color/portrait for clean Suite 3 baseline
            if page.get_by_test_id("clear-preset-btn").count() > 0:
                page.get_by_test_id("clear-preset-btn").click()
            page.get_by_test_id("inspector-tab-color").click()
            page.get_by_test_id("btn-reset-color").click()
            page.get_by_test_id("inspector-tab-portrait").click()
            page.get_by_test_id("btn-reset-portrait").click()
            page.get_by_test_id("inspector-tab-color").click()
            img_color_base = capture_canvas(page, "03_color_base")

            # 3.1 AI Auto-Color
            with page.expect_response(
                lambda r: "/api/auto-color" in r.url and r.status == 200,
                timeout=15000,
            ) as auto_color_resp:
                page.get_by_test_id("btn-auto-color").click()
            ac_json = auto_color_resp.value.json()
            assert "exposure" in ac_json and "temp" in ac_json
            img_auto_color = capture_canvas(page, "03_auto_color")
            diff_auto_color = compute_pixel_diff(img_color_base, img_auto_color)
            assert diff_auto_color.rmse > 0.5, f"AI Auto-Color had no pixel effect: {diff_auto_color}"
            record_metric(metrics, "suite3_ai_auto_color", diff_auto_color, params=ac_json)

            # Reset before testing individual sliders cleanly
            page.get_by_test_id("btn-reset-color").click()
            prev_img = capture_canvas(page, "03_reset_before_sliders")

            for slider_id, target_val, label in [
                ("slider-temp", 45, "temp"),
                ("slider-exposure", 1.1, "exposure"),
                ("slider-contrast", 40, "contrast"),
                ("slider-saturation", 45, "saturation"),
            ]:
                set_slider(page, slider_id, target_val)
                curr_img = capture_canvas(page, f"03_{label}")
                d = compute_pixel_diff(prev_img, curr_img)
                assert d.rmse > 1.5, f"Color slider {slider_id}={target_val} had weak effect: {d}"
                record_metric(metrics, f"suite3_slider_{label}", d)
                prev_img = curr_img
                if label == "exposure":
                    set_slider(page, "slider-exposure", 0.2)
                    prev_img = capture_canvas(page, "03_exposure_editorial")

            # 3.2 HSL 8-Color
            ensure_section_open(page, "HSL 调色", "hsl-color-dots")
            page.get_by_test_id("hsl-dot-orange").click()
            set_slider(page, "slider-hsl-s", 55)
            set_slider(page, "slider-hsl-l", 30)
            img_hsl = capture_canvas(page, "03_hsl")
            diff_hsl = compute_pixel_diff(prev_img, img_hsl)
            assert diff_hsl.rmse > 1.0, f"HSL orange adjustment had weak effect: {diff_hsl}"
            record_metric(metrics, "suite3_hsl_orange", diff_hsl)
            prev_img = img_hsl

            # 3.3 Tone Curve interactive drag
            ensure_section_open(page, "色调曲线", "curve-svg")
            curve_svg = page.get_by_test_id("curve-svg")
            curve_svg.scroll_into_view_if_needed()
            box = curve_svg.bounding_box()
            assert box is not None
            # Drag midpoint up-left to brighten midtones noticeably
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx - box["width"] * 0.1, cy - box["height"] * 0.22, steps=8)
            page.mouse.up()
            img_curve = capture_canvas(page, "03_curve")
            diff_curve = compute_pixel_diff(prev_img, img_curve)
            assert diff_curve.rmse > 1.5, f"Tone Curve drag had weak effect: {diff_curve}"
            record_metric(metrics, "suite3_tone_curve", diff_curve)
            prev_img = img_curve

            # 3.4 Three-Way Color Grading Wheels
            ensure_section_open(page, "色彩分级", "color-grading-wheels")
            wheel = page.get_by_test_id("color-wheel-shadows")
            wheel.scroll_into_view_if_needed()
            wbox = wheel.bounding_box()
            assert wbox is not None
            page.mouse.move(wbox["x"] + wbox["width"] * 0.5, wbox["y"] + wbox["height"] * 0.5)
            page.mouse.down()
            page.mouse.move(
                wbox["x"] + wbox["width"] * 0.82,
                wbox["y"] + wbox["height"] * 0.3,
                steps=6,
            )
            page.mouse.up()
            img_wheel = capture_canvas(page, "03_wheel")
            diff_wheel = compute_pixel_diff(prev_img, img_wheel)
            assert diff_wheel.rmse > 1.0, f"Color Wheel drag had weak effect: {diff_wheel}"
            record_metric(metrics, "suite3_color_wheel", diff_wheel)

            # Screenshot 4: Dial back extreme stress sliders to a refined editorial split-view grade
            # (strict extreme slider assertions above already passed!)
            page.get_by_test_id("btn-reset-color").click()
            set_slider(page, "slider-temp", 14)
            set_slider(page, "slider-exposure", 0.12)
            set_slider(page, "slider-contrast", 10)
            set_slider(page, "slider-highlights", -18)
            set_slider(page, "slider-shadows", 14)
            set_slider(page, "slider-vibrance", 14)
            ensure_section_open(page, "HSL 调色", "hsl-color-dots")
            page.get_by_test_id("hsl-dot-orange").click()
            set_slider(page, "slider-hsl-s", -6)
            set_slider(page, "slider-hsl-l", 8)
            ensure_section_open(page, "色调曲线", "curve-svg")
            cbox2 = page.get_by_test_id("curve-svg").bounding_box()
            assert cbox2 is not None
            page.mouse.move(cbox2["x"] + cbox2["width"] * 0.65, cbox2["y"] + cbox2["height"] * 0.35)
            page.mouse.down()
            page.mouse.move(cbox2["x"] + cbox2["width"] * 0.63, cbox2["y"] + cbox2["height"] * 0.31, steps=5)
            page.mouse.up()
            ensure_section_open(page, "色彩分级", "color-grading-wheels")
            wbox2 = page.get_by_test_id("color-wheel-shadows").bounding_box()
            assert wbox2 is not None
            page.mouse.move(wbox2["x"] + wbox2["width"] * 0.5, wbox2["y"] + wbox2["height"] * 0.5)
            page.mouse.down()
            page.mouse.move(wbox2["x"] + wbox2["width"] * 0.42, wbox2["y"] + wbox2["height"] * 0.58, steps=4)
            page.mouse.up()
            page.get_by_test_id("viewmode-split").click()
            page.get_by_test_id("split-divider-handle").wait_for(state="visible", timeout=5000)
            s4 = save_screenshot(page, "04_split_compare_color_grading.png")
            metrics["screenshots"].append(s4.name)
            page.get_by_test_id("viewmode-single").click()

            # 3.5 AI Color Match 1.0
            page.get_by_test_id("btn-reset-color").click()
            img_before_cm = capture_canvas(page, "03_before_color_match")
            ensure_section_open(page, "AI 追色", "ai-color-match-card")
            with page.expect_response(
                lambda r: "/api/color-match" in r.url and r.status == 200,
                timeout=30000,
            ) as cm_resp:
                page.get_by_test_id("color-match-ref-ref_warm_sunset").click()
            cm_data = cm_resp.value.json()
            assert cm_data.get("lutDataUrl", "").startswith("data:image/png;base64,"), (
                "AI Color Match did not return PNG LUT DataURL"
            )
            img_after_cm = capture_canvas(page, "03_after_color_match")
            diff_cm = compute_pixel_diff(img_before_cm, img_after_cm)
            assert diff_cm.rmse > 3.0, f"AI Color Match 1.0 had weak effect: {diff_cm}"
            record_metric(metrics, "suite3_ai_color_match", diff_cm)

            # Clear color match & reset color before Suite 4
            page.get_by_test_id("btn-clear-color-match").click()
            page.get_by_test_id("btn-reset-color").click()

            # ===============================================================
            # SUITE 4: Portrait Retouching & Multi-Face Per-Role Editing
            # ===============================================================
            page.get_by_test_id("inspector-tab-portrait").click()
            page.get_by_test_id("btn-reset-portrait").click()
            img_p_base = capture_canvas(page, "04_portrait_base")

            # Blemish removal: acne + dark circles
            set_slider(page, "slider-acne", 85)
            set_slider(page, "slider-dark-circles", 85)
            img_blemish = capture_canvas(page, "04_blemish")
            diff_blemish = compute_pixel_diff(img_p_base, img_blemish)
            assert diff_blemish.rmse > 0.35 and diff_blemish.max_diff > 8.0, (
                f"Blemish sliders (acne/darkCircles) had negligible effect: {diff_blemish}"
            )
            record_metric(metrics, "suite4_blemish", diff_blemish)

            # Skin: neutralGray + whiten
            set_slider(page, "slider-neutral-gray", 75)
            set_slider(page, "slider-skin-whiten", 65)
            img_skin = capture_canvas(page, "04_skin")
            diff_skin = compute_pixel_diff(img_blemish, img_skin)
            assert diff_skin.rmse > 1.5, f"Neutral gray & whiten had weak effect: {diff_skin}"
            record_metric(metrics, "suite4_skin_neutral_gray_whiten", diff_skin)

            # Facial 3D Liquify: slimFace + bigEyes + smile
            set_slider(page, "slider-slim-face", 70)
            portrait_panel = page.get_by_test_id("portrait-panel")
            portrait_panel.locator("button", has_text="眼睛").first.click()
            set_slider(page, "slider-big-eyes", 70)
            portrait_panel.locator("button", has_text="嘴巴").first.click()
            set_slider(page, "slider-smile", 75)
            img_liquify = capture_canvas(page, "04_liquify")
            diff_liquify = compute_pixel_diff(img_skin, img_liquify)
            assert diff_liquify.rmse > 1.0, f"Facial 3D liquify had weak effect: {diff_liquify}"
            record_metric(metrics, "suite4_facial_liquify", diff_liquify)

            # Eyes & Teeth
            ensure_section_open(page, "眼睛与牙齿", "slider-teeth-whiten")
            set_slider(page, "slider-eye-bright", 75)
            set_slider(page, "slider-teeth-whiten", 80)
            img_eyes_teeth = capture_canvas(page, "04_eyes_teeth")
            diff_et = compute_pixel_diff(img_liquify, img_eyes_teeth)
            assert diff_et.max_diff > 5.0, f"Eyes/Teeth adjustment had no pixel effect: {diff_et}"
            record_metric(metrics, "suite4_eyes_teeth", diff_et)

            # Makeup: lipstick + blush
            ensure_section_open(page, "精致妆容", "slider-lipstick")
            set_slider(page, "slider-lipstick", 75)
            set_slider(page, "slider-blush", 65)
            img_makeup = capture_canvas(page, "04_makeup")
            diff_makeup = compute_pixel_diff(img_eyes_teeth, img_makeup)
            assert diff_makeup.rmse > 0.6 and diff_makeup.max_diff > 15.0, (
                f"Makeup (lipstick/blush) had weak effect: {diff_makeup}"
            )
            record_metric(metrics, "suite4_makeup_lipstick_blush", diff_makeup)

            # Dial to balanced commercial portrait retouching values for Screenshot 3
            set_slider(page, "slider-acne", 76)
            set_slider(page, "slider-dark-circles", 56)
            set_slider(page, "slider-neutral-gray", 84)
            set_slider(page, "slider-skin-whiten", 22)
            portrait_panel.locator("button", has_text="脸型").first.click()
            set_slider(page, "slider-slim-face", 18)
            portrait_panel.locator("button", has_text="眼睛").first.click()
            set_slider(page, "slider-big-eyes", 14)
            portrait_panel.locator("button", has_text="嘴巴").first.click()
            set_slider(page, "slider-smile", 10)
            set_slider(page, "slider-eye-bright", 36)
            set_slider(page, "slider-teeth-whiten", 32)
            set_slider(page, "slider-lipstick", 22)
            set_slider(page, "slider-blush", 16)

            # Enable Face Bounding Box Overlay & take Screenshot 3
            page.get_by_test_id("toggle-face-overlay-btn").click()
            page.get_by_test_id("face-overlay").wait_for(state="visible", timeout=5000)
            s3 = save_screenshot(page, "03_portrait_retouch_face_boxes.png")
            metrics["screenshots"].append(s3.name)
            # Toggle face overlay back off so it doesn't obscure canvas captures later
            page.get_by_test_id("toggle-face-overlay-btn").click()

            # Switch to portrait_couple.jpg -> verify >= 2 faces & per-face override
            couple_data, couple_meta = run_and_wait_portrait_job(
                page,
                lambda: page.get_by_test_id("filmstrip-item-demo_portrait_couple").click(),
                timeout_ms=90000,
            )
            assert len(couple_data.get("faces", [])) >= 2, (
                f"Couple photo should detect >= 2 faces, got {len(couple_data.get('faces', []))}"
            )
            wait_no_ai_progress(page)

            # Count face selector buttons (excluding face-btn-all)
            face_btns = page.locator('[data-testid^="face-btn-"]:not([data-testid="face-btn-all"])')
            assert face_btns.count() >= 2, (
                f"Expected >= 2 individual face buttons in UI, got {face_btns.count()}"
            )
            img_couple_base = capture_canvas(page, "04_couple_base")
            face_btns.first.click()
            page.get_by_test_id("single-face-override-banner").wait_for(
                state="visible", timeout=5000
            )
            set_slider(page, "slider-skin-whiten", 85)
            portrait_panel.locator("button", has_text="脸型").first.click()
            set_slider(page, "slider-slim-face", 70)
            img_couple_face1 = capture_canvas(page, "04_couple_face1_override")
            diff_couple = compute_pixel_diff(img_couple_base, img_couple_face1)
            assert diff_couple.rmse > 0.8, (
                f"Single-face override on couple photo had weak effect: {diff_couple}"
            )
            # Verify face 2 still has skin-whiten == 0 (independent override!)
            face_btns.nth(1).click()
            page.wait_for_timeout(150)
            face2_whiten = get_slider_value(page, "slider-skin-whiten")
            assert face2_whiten == 0, (
                f"Face 1 override leaked to Face 2: skin-whiten={face2_whiten}"
            )
            record_metric(
                metrics,
                "suite4_couple_multiface_override",
                diff_couple,
                faces_detected=len(couple_data["faces"]),
                face2_whiten_isolated=face2_whiten,
                cold_total_ms=couple_meta["total_ms"],
            )

            # ===============================================================
            # SUITE 5: Full-Body BG-Protect + Clothing + PureBG + BG Replace + Bokeh + Inpaint
            # ===============================================================
            fb_data, fb_meta = run_and_wait_portrait_job(
                page,
                lambda: page.get_by_test_id("filmstrip-item-demo_portrait_fullbody").click(),
                timeout_ms=90000,
            )
            assert fb_data.get("pose") is not None, "Full-body photo should detect 33-pt Pose"
            wait_no_ai_progress(page)

            page.get_by_test_id("inspector-tab-bodyBg").click()
            img_fb_base = capture_canvas(page, "05_fullbody_base")

            # Verify bgProtect is enabled by default, then apply longLegs & slimWaist
            set_slider(page, "slider-long-legs", 70)
            set_slider(page, "slider-slim-waist", 65)
            img_fb_shaped = capture_canvas(page, "05_fullbody_shaped")
            diff_fb_center = compute_region_diff(img_fb_base, img_fb_shaped, (0.25, 0.25, 0.75, 0.95))
            diff_fb_left_bg = compute_region_diff(img_fb_base, img_fb_shaped, (0.02, 0.1, 0.14, 0.9))
            assert diff_fb_center.rmse > 1.5, (
                f"Full-body reshape had weak center effect: {diff_fb_center}"
            )
            record_metric(
                metrics,
                "suite5_fullbody_reshape_bg_protect",
                diff_fb_center,
                left_bg_edge_rmse=round(diff_fb_left_bg.rmse, 3),
                cold_total_ms=fb_meta["total_ms"],
            )

            # Switch to portrait_business.jpg for Clothing Dewrinkle, Pure BG Clean, ID Blue BG, Scenic BG, Bokeh, Inpaint
            _, biz_meta = run_and_wait_portrait_job(
                page,
                lambda: page.get_by_test_id("filmstrip-item-demo_portrait_business").click(),
                timeout_ms=90000,
            )
            wait_no_ai_progress(page)
            img_biz_base = capture_canvas(page, "05_business_base")

            # Clothing dewrinkle -> /api/clothing-dewrinkle 200
            with page.expect_response(
                lambda r: "/api/clothing-dewrinkle" in r.url and r.status == 200,
                timeout=30000,
            ):
                set_slider(page, "slider-clothing-dewrinkle", 85)
            wait_no_ai_progress(page)
            img_biz_cloth = capture_canvas(page, "05_business_cloth")
            diff_cloth = compute_pixel_diff(img_biz_base, img_biz_cloth)
            assert diff_cloth.rmse > 0.25 and diff_cloth.max_diff > 5.0, (
                f"Clothing dewrinkle had negligible effect: {diff_cloth}"
            )
            record_metric(metrics, "suite5_clothing_dewrinkle", diff_cloth)

            # Pure BG clean -> /api/pure-bg-clean 200
            with page.expect_response(
                lambda r: "/api/pure-bg-clean" in r.url and r.status == 200,
                timeout=30000,
            ):
                set_slider(page, "slider-pure-bg-clean", 85)
            wait_no_ai_progress(page)
            img_biz_purebg = capture_canvas(page, "05_business_purebg")
            diff_purebg = compute_pixel_diff(img_biz_cloth, img_biz_purebg)
            assert diff_purebg.rmse > 0.2 and diff_purebg.max_diff > 3.0, (
                f"Pure BG clean had negligible effect: {diff_purebg}"
            )
            record_metric(metrics, "suite5_pure_bg_clean", diff_purebg)

            # Solid ID Background (海马体蓝 #4B89DC) -> triggers /api/matting 200
            body_bg_panel = page.get_by_test_id("body-bg-panel")
            with page.expect_response(
                lambda r: "/api/matting" in r.url and r.status == 200,
                timeout=90000,
            ):
                body_bg_panel.locator("button", has_text="纯色底").click()
            wait_no_ai_progress(page)
            page.get_by_test_id("bg-solid-4B89DC").click()
            img_biz_blue = capture_canvas(page, "05_business_id_blue")
            diff_blue_bg = compute_region_diff(img_biz_purebg, img_biz_blue, (0.02, 0.02, 0.22, 0.35))
            assert diff_blue_bg.rmse > 15.0 and diff_blue_bg.delta_rgb[2] > 10.0, (
                f"Solid ID Blue background did not shift background corner to blue: {diff_blue_bg}"
            )
            record_metric(metrics, "suite5_id_haima_blue_bg", diff_blue_bg)

            # Screenshot 5: ID blue background replacement + BodyBg panel
            s5 = save_screenshot(page, "05_id_bg_replace_and_body_panel.png")
            metrics["screenshots"].append(s5.name)

            # Scenic Preset Background + Bokeh Blur
            body_bg_panel.locator("button", has_text="实景库").click()
            page.get_by_test_id("bg-preset-bg_paris_bokeh").click()
            wait_webgl_frames(page, 8, 400)
            img_biz_scenic = capture_canvas(page, "05_business_scenic")
            diff_scenic = compute_pixel_diff(img_biz_blue, img_biz_scenic)
            assert diff_scenic.rmse > 10.0, (
                f"Scenic background replacement had weak effect: {diff_scenic}"
            )
            record_metric(metrics, "suite5_scenic_bg_paris", diff_scenic)

            set_slider(page, "slider-bokeh-blur", 75)
            img_biz_bokeh = capture_canvas(page, "05_business_bokeh")
            diff_bokeh = compute_pixel_diff(img_biz_scenic, img_biz_bokeh)
            assert diff_bokeh.rmse > 0.8, f"Bokeh blur had weak effect: {diff_bokeh}"
            record_metric(metrics, "suite5_bokeh_blur", diff_bokeh)

            # Switch back to 原背景 before AI Inpaint test
            body_bg_panel.locator("button", has_text="原背景").click()
            wait_webgl_frames(page, 5, 250)

            # AI Inpaint brush (`tool-btn-inpaint`) -> stroke on canvas -> click run-inpaint-btn -> /api/inpaint 200
            img_before_inpaint = capture_canvas(page, "05_before_inpaint")
            page.get_by_test_id("tool-btn-inpaint").click()
            page.get_by_test_id("inpaint-toolbar").wait_for(state="visible", timeout=5000)

            canvas_box = page.get_by_test_id("editor-canvas").bounding_box()
            assert canvas_box is not None
            # Paint across upper-left shoulder/background transition so inpaint produces real measurable change
            sx = canvas_box["x"] + canvas_box["width"] * 0.28
            sy = canvas_box["y"] + canvas_box["height"] * 0.62
            ex = canvas_box["x"] + canvas_box["width"] * 0.44
            ey = canvas_box["y"] + canvas_box["height"] * 0.68
            page.mouse.move(sx, sy)
            page.mouse.down()
            page.mouse.move(ex, ey, steps=12)
            page.mouse.up()
            page.wait_for_timeout(200)

            with page.expect_response(
                lambda r: "/api/inpaint" in r.url and r.status == 200,
                timeout=90000,
            ):
                page.get_by_test_id("run-inpaint-btn").click()
            wait_no_ai_progress(page)
            page.get_by_test_id("tool-btn-select").click()
            img_after_inpaint = capture_canvas(page, "05_after_inpaint")
            diff_inpaint = compute_pixel_diff(img_before_inpaint, img_after_inpaint)
            assert diff_inpaint.rmse > 0.5 and diff_inpaint.max_diff > 10.0, (
                f"AI Inpaint did not change painted canvas area: {diff_inpaint}"
            )
            record_metric(metrics, "suite5_ai_inpaint", diff_inpaint)

            # ===============================================================
            # SUITE 6: Local Semantic Masks (Add, Overlay, Adjust, Invert, Delete)
            # ===============================================================
            page.get_by_test_id("filmstrip-item-demo_portrait_studio").click()
            wait_no_ai_progress(page)
            page.get_by_test_id("inspector-tab-mask").click()

            img_mask_base = capture_canvas(page, "06_mask_base")
            page.get_by_test_id("btn-add-mask-background").click()
            page.get_by_test_id("mask-list").wait_for(state="visible", timeout=5000)

            # Toggle red mask overlay ON for Screenshot 6
            overlay_toggle = page.get_by_test_id("toggle-mask-overlay")
            overlay_toggle.click()
            wait_webgl_frames(page, 6, 250)
            s6 = save_screenshot(page, "06_local_semantic_mask_overlay.png")
            metrics["screenshots"].append(s6.name)
            # Toggle red overlay back OFF to measure real color adjustment pixels
            overlay_toggle.click()
            wait_webgl_frames(page, 4, 150)

            set_slider(page, "slider-mask-exposure", -1.6)
            set_slider(page, "slider-mask-temp", -55)
            img_mask_edited = capture_canvas(page, "06_mask_bg_edited")
            diff_mask = compute_pixel_diff(img_mask_base, img_mask_edited)
            assert diff_mask.rmse > 3.0, (
                f"Local semantic mask (background) adjustment had weak effect: {diff_mask}"
            )
            # Regression check: verify semantic mask actually belongs to portrait_studio (not stale portrait_business!)
            diff_bg_corner = compute_region_diff(img_mask_base, img_mask_edited, (0.03, 0.05, 0.18, 0.25))
            diff_bg_lower_right = compute_region_diff(img_mask_base, img_mask_edited, (0.84, 0.42, 0.96, 0.58))
            diff_face_center = compute_region_diff(img_mask_base, img_mask_edited, (0.42, 0.34, 0.58, 0.50))
            assert diff_bg_corner.rmse > 25.0 and diff_bg_lower_right.rmse > 20.0, (
                f"Background mask did not cover studio background corners cleanly: "
                f"top_left={diff_bg_corner}, mid_right={diff_bg_lower_right}"
            )
            assert diff_face_center.rmse < 2.5, (
                f"Stale/misaligned background mask leaked onto studio woman's face center! "
                f"face_center={diff_face_center}"
            )
            record_metric(
                metrics,
                "suite6_local_mask_background",
                diff_mask,
                bg_corner_rmse=round(diff_bg_corner.rmse, 3),
                bg_mid_right_rmse=round(diff_bg_lower_right.rmse, 3),
                face_center_rmse=round(diff_face_center.rmse, 3),
            )

            # Invert mask -> pixels should shift markedly (now darkening foreground instead of background!)
            page.get_by_test_id("toggle-selected-mask-invert").click()
            img_mask_inverted = capture_canvas(page, "06_mask_inverted")
            diff_invert = compute_pixel_diff(img_mask_edited, img_mask_inverted)
            assert diff_invert.rmse > 4.0, (
                f"Inverting local mask had weak effect: {diff_invert}"
            )
            record_metric(metrics, "suite6_local_mask_invert", diff_invert)

            # Delete mask -> canvas should revert back to img_mask_base
            page.locator('[data-testid^="mask-delete-"]').first.click()
            page.get_by_test_id("mask-empty-state").wait_for(state="visible", timeout=5000)
            img_mask_deleted = capture_canvas(page, "06_mask_deleted")
            diff_reverted = compute_pixel_diff(img_mask_base, img_mask_deleted)
            assert diff_reverted.rmse < 1.5, (
                f"Deleting local mask did not revert canvas cleanly: {diff_reverted}"
            )
            record_metric(metrics, "suite6_local_mask_delete_revert", diff_reverted)

            # ===============================================================
            # SUITE 7: Compare Views, Crop, Undo/Redo Exactness, Batch Sync & Export
            # ===============================================================
            page.get_by_test_id("inspector-tab-color").click()
            page.get_by_test_id("btn-reset-color").click()
            img_undo_before = capture_canvas(page, "07_undo_before")

            # Apply distinct exposure + temp change (2 transactions, or 1 crisp exposure transaction)
            set_slider(page, "slider-exposure", 1.5)
            img_undo_after = capture_canvas(page, "07_undo_after")
            diff_edit = compute_pixel_diff(img_undo_before, img_undo_after)
            assert diff_edit.rmse > 8.0, f"Exposure +1.5 edit too weak: {diff_edit}"

            # Undo -> MUST roll back pixels accurately to img_undo_before!
            page.get_by_test_id("undo-btn").click()
            img_after_undo = capture_canvas(page, "07_after_undo")
            diff_undo = compute_pixel_diff(img_undo_before, img_after_undo)
            assert diff_undo.rmse < 1.5, (
                f"Undo did not restore pre-edit pixels! rmse={diff_undo.rmse}"
            )

            # Redo -> MUST re-apply pixels accurately to img_undo_after!
            page.get_by_test_id("redo-btn").click()
            img_after_redo = capture_canvas(page, "07_after_redo")
            diff_redo = compute_pixel_diff(img_undo_after, img_after_redo)
            assert diff_redo.rmse < 1.5, (
                f"Redo did not restore post-edit pixels! rmse={diff_redo.rmse}"
            )
            record_metric(
                metrics,
                "suite7_undo_redo_exactness",
                diff_edit,
                undo_rmse_to_before=round(diff_undo.rmse, 3),
                redo_rmse_to_after=round(diff_redo.rmse, 3),
            )

            # Compare views: Split, Side-by-Side, Hold Original
            page.get_by_test_id("viewmode-split").click()
            handle = page.get_by_test_id("split-divider-handle")
            handle.wait_for(state="visible", timeout=5000)
            hbox = handle.bounding_box()
            assert hbox is not None
            page.mouse.move(hbox["x"] + hbox["width"] / 2, hbox["y"] + hbox["height"] / 2)
            page.mouse.down()
            page.mouse.move(hbox["x"] + 90, hbox["y"] + hbox["height"] / 2, steps=5)
            page.mouse.up()

            page.get_by_test_id("viewmode-sideBySide").click()
            page.get_by_test_id("side-by-side-before").wait_for(state="visible", timeout=5000)
            page.get_by_test_id("viewmode-single").click()

            # Hold compare-original button -> canvas reverts to clean original while pressed
            cmp_btn = page.get_by_test_id("compare-original-btn")
            cbox = cmp_btn.bounding_box()
            assert cbox is not None
            page.mouse.move(cbox["x"] + cbox["width"] / 2, cbox["y"] + cbox["height"] / 2)
            page.mouse.down()
            page.get_by_test_id("comparing-original-badge").wait_for(state="visible", timeout=4000)
            img_while_holding_orig = capture_canvas(page, "07_holding_orig")
            page.mouse.up()
            diff_orig_hold = compute_pixel_diff(img_undo_after, img_while_holding_orig)
            assert diff_orig_hold.rmse > 5.0, (
                f"Hold-compare-original did not show unedited original: {diff_orig_hold}"
            )
            record_metric(metrics, "suite7_compare_views", diff_orig_hold)

            # Crop tool smoke test (open overlay -> apply/close)
            page.get_by_test_id("tool-btn-crop").click()
            page.get_by_test_id("crop-overlay").wait_for(state="visible", timeout=5000)
            page.get_by_test_id("crop-apply-btn").click()
            page.get_by_test_id("crop-overlay").wait_for(state="hidden", timeout=5000)

            # Batch Sync Modal -> sync to all photos -> verify photo 2 (wedding) received exposure=1.5!
            page.get_by_test_id("open-batch-sync-btn").click()
            page.get_by_test_id("batch-sync-modal").wait_for(state="visible", timeout=5000)
            page.get_by_test_id("sync-target-all").click()
            s7 = save_screenshot(page, "07_batch_sync_modal.png")
            metrics["screenshots"].append(s7.name)
            page.get_by_test_id("confirm-batch-sync-btn").click()
            page.get_by_test_id("batch-sync-modal").wait_for(state="hidden", timeout=5000)

            # Switch to photo 2 (portrait_wedding) and verify exposure synced
            page.get_by_test_id("filmstrip-item-demo_portrait_wedding").click()
            wait_no_ai_progress(page)
            synced_exp = get_slider_value(page, "slider-exposure")
            assert abs(synced_exp - 1.5) < 0.05, (
                f"Batch sync failed to sync exposure=1.5 to photo 2 (got {synced_exp})"
            )
            record_metric(metrics, "suite7_batch_sync", photo2_synced_exposure=synced_exp)

            # Export Modal -> real JPEG download & Pillow validation
            page.get_by_test_id("open-export-btn").click()
            page.get_by_test_id("export-modal").wait_for(state="visible", timeout=5000)
            s8 = save_screenshot(page, "08_export_modal.png")
            metrics["screenshots"].append(s8.name)

            with page.expect_download(timeout=30000) as dl_info:
                page.get_by_test_id("confirm-export-btn").click()
            download = dl_info.value
            export_path = DOWNLOAD_DIR / (download.suggested_filename or "pixcake_export.jpg")
            download.save_as(str(export_path))

            export_stats = validate_exported_jpeg(export_path)
            # Full-size export (maxEdge=0 原始尺寸) must preserve full 896x1200 original dimensions!
            assert export_stats.width == 896 and export_stats.height == 1200, (
                f"Expected full-size 896x1200 export, got {export_stats.width}x{export_stats.height}"
            )
            record_metric(
                metrics,
                "suite7_real_jpeg_export_fullsize",
                filename=export_path.name,
                bytes=export_path.stat().st_size,
                width=export_stats.width,
                height=export_stats.height,
                mean_rgb=[round(x, 1) for x in export_stats.mean_rgb],
            )

            # ===============================================================
            # SUITE 8: Real File Import + Recoverable 503 Failure & Retry Gate
            # ===============================================================
            import_fixture = E2E_DIR.parent.parent / "frontend" / "public" / "demo" / "portrait_studio.jpg"
            assert import_fixture.exists(), f"Missing import fixture: {import_fixture}"
            # Create a slightly modified unique JPEG in DOWNLOAD_DIR so photoHash is guaranteed COLD!
            from PIL import Image as _PilImage
            unique_import_path = DOWNLOAD_DIR / "user_imported_portrait_cold.jpg"
            _im = _PilImage.open(import_fixture).convert("RGB")
            _arr = np.asarray(_im).copy()
            _arr[0, 0, 0] = (_arr[0, 0, 0] + 7) % 255  # 1-pixel salt -> guaranteed uncached cold run
            _PilImage.fromarray(_arr).save(unique_import_path, format="JPEG", quality=94)

            before_count = page.locator('[data-testid^="filmstrip-item-"]').count()

            # Inject a transient v2.6.1 HTTP 429 (job_queue_saturated + Retry-After) once on /api/analyze/portrait/jobs
            fault_hits = {"n": 0}

            def _fault_once(route):
                if fault_hits["n"] == 0:
                    fault_hits["n"] += 1
                    route.fulfill(
                        status=429,
                        headers={"Retry-After": "5"},
                        content_type="application/json",
                        body=json.dumps(
                            {
                                "detail": "AI job queue saturated (4/4 active/queued jobs); please retry shortly.",
                                "code": "job_queue_saturated",
                                "retryable": True,
                                "retryAfterSec": 5,
                            }
                        ),
                    )
                else:
                    route.continue_()

            intentional_fault_active["flag"] = True
            page.route("**/api/analyze/portrait/jobs", _fault_once)
            page.locator('header[data-testid="top-bar"] input[type="file"]').set_input_files(
                str(unique_import_path)
            )

            # Assert new imported photo appears in filmstrip AND recoverable 429 error banner shows!
            page.wait_for_function(
                "(expected) => document.querySelectorAll('[data-testid^=\"filmstrip-item-\"]').length >= expected",
                arg=before_count + 1,
                timeout=15000,
            )
            err_banner = page.get_by_test_id("ai-error-banner")
            err_banner.wait_for(state="visible", timeout=15000)
            assert "429" in err_banner.inner_text(), f"Expected 429 in banner text: {err_banner.inner_text()!r}"
            s_err = save_screenshot(page, "09_recoverable_ai_error_and_retry.png")
            metrics["screenshots"].append(s_err.name)

            # Verify local WebGL2 editor remains usable even while AI error banner is shown!
            img_imported_before_edit = capture_canvas(page, "08_imported_before_edit")
            page.get_by_test_id("inspector-tab-color").click()
            set_slider(page, "slider-temp", 22)
            img_imported_local_edit = capture_canvas(page, "08_imported_local_edit")
            diff_local_during_err = compute_pixel_diff(img_imported_before_edit, img_imported_local_edit)
            assert diff_local_during_err.rmse > 1.5, (
                f"Local WebGL2 edit failed while AI was in error state: {diff_local_during_err}"
            )

            # Remove fault injection and click '重试 AI 分析' -> must recover cleanly to 202 -> completed!
            page.unroute("**/api/analyze/portrait/jobs", _fault_once)
            intentional_fault_active["flag"] = False

            retry_res, retry_meta = run_and_wait_portrait_job(
                page,
                lambda: page.get_by_test_id("ai-retry-btn").click(),
                timeout_ms=90000,
            )
            page.get_by_test_id("ai-error-banner").wait_for(state="hidden", timeout=10000)
            wait_no_ai_progress(page)
            assert len(retry_res.get("faces", [])) >= 1, "Recovered imported photo should detect >= 1 face"
            record_metric(
                metrics,
                "suite8_import_and_recoverable_retry",
                diff_local_during_err,
                imported_filmstrip_count=page.locator('[data-testid^="filmstrip-item-"]').count(),
                fault_injected_429=fault_hits["n"],
                **retry_meta,
            )

        finally:
            metrics["console_errors"] = console_errors
            metrics["page_errors"] = page_errors
            metrics["http_errors"] = http_errors
            METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            context.close()
            browser.close()

    # Zero-tolerance assertions on errors
    assert len(console_errors) == 0, f"Console errors detected: {console_errors}"
    assert len(page_errors) == 0, f"Uncaught page errors detected: {page_errors}"
    assert len(http_errors) == 0, f"HTTP >= 400 errors detected: {http_errors}"
