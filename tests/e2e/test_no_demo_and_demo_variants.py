"""Focused E2E browser verification for both packaged NO-DEMO and DEMO-ENABLED variants.

Run with:
  PIXCAKE_URL=http://127.0.0.1:8000 PIXCAKE_EXPECT_DEMO=0 pytest -v -s tests/e2e/test_no_demo_and_demo_variants.py
  PIXCAKE_URL=http://127.0.0.1:8000 PIXCAKE_EXPECT_DEMO=1 pytest -v -s tests/e2e/test_no_demo_and_demo_variants.py
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("PIXCAKE_URL", "http://127.0.0.1:8000").rstrip("/")
EXPECT_DEMO = os.environ.get("PIXCAKE_EXPECT_DEMO", "0").strip() == "1"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCREENSHOT_DIR = Path(__file__).resolve().parent / "screenshots_variants"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def _http_status_and_ct(path: str) -> tuple[int, str]:
    url = f"{BASE_URL}{path}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, (resp.headers.get("Content-Type") or "")
    except urllib.error.HTTPError as exc:
        return exc.code, (exc.headers.get("Content-Type") or "")


def test_packaged_variant_http_and_browser_ux():
    # 1. HTTP static-asset 404 vs SPA 200 contract
    for spa_route in ("/", "/studio", "/workspace/trial"):
        st, ct = _http_status_and_ct(spa_route)
        assert st == 200 and "text/html" in ct, f"SPA route {spa_route} failed: {st} {ct}"

    for always_missing in ("/demo/does_not_exist.jpg", "/assets/nonexistent-chunk.js", "/missing.png"):
        st, ct = _http_status_and_ct(always_missing)
        assert st == 404, f"Missing static asset {always_missing} should return 404, got {st} ({ct})"
        assert "text/html" not in ct

    if not EXPECT_DEMO:
        for absent_demo in (
            "/demo/portrait_studio.jpg",
            "/demo/ref_film_nc.jpg",
            "/demo/bg_studio_grey.jpg",
        ):
            st, ct = _http_status_and_ct(absent_demo)
            assert st == 404, f"No-demo build MUST return 404 for {absent_demo}, got {st} ({ct})"
            assert "text/html" not in ct
    else:
        for present_demo in (
            "/demo/portrait_studio.jpg",
            "/demo/ref_film_nc.jpg",
            "/demo/bg_studio_grey.jpg",
        ):
            st, ct = _http_status_and_ct(present_demo)
            assert st == 200 and "image/" in ct, f"Demo build should serve {present_demo}, got {st} ({ct})"

    # 2. Real Chromium UX verification
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[tuple[int, str]] = []
    requested_urls: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("request", lambda req: requested_urls.append(req.url))
        page.on(
            "response",
            lambda resp: http_errors.append((resp.status, resp.url)) if resp.status >= 400 else None,
        )

        try:
            page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1200)

            if not EXPECT_DEMO:
                # Assert clean empty/import state with ZERO demo requests & ZERO auto AI submissions
                page.get_by_test_id("empty-workspace-import").wait_for(state="visible", timeout=8000)
                page.get_by_test_id("empty-import-btn").wait_for(state="visible", timeout=5000)
                assert page.locator('[data-testid^="filmstrip-item-"]').count() == 0
                demo_reqs = [u for u in requested_urls if "/demo/" in u]
                ai_reqs = [u for u in requested_urls if "/api/analyze/portrait" in u]
                assert len(demo_reqs) == 0, f"No-demo initial load requested /demo/*: {demo_reqs}"
                assert len(ai_reqs) == 0, f"No-demo initial load auto-submitted AI analysis: {ai_reqs}"

                page.screenshot(path=str(SCREENSHOT_DIR / "no_demo_01_empty_workspace.png"))

                # Import a real local photo via the empty-workspace file input -> verify full editing & panel visibility
                sample_jpg = REPO_ROOT / "frontend" / "public" / "demo" / "portrait_studio.jpg"
                assert sample_jpg.exists(), f"Local test fixture missing: {sample_jpg}"
                page.locator('[data-testid="empty-workspace-import"] input[type="file"]').set_input_files(
                    str(sample_jpg)
                )

                page.get_by_test_id("empty-workspace-import").wait_for(state="hidden", timeout=10000)
                assert page.locator('[data-testid^="filmstrip-item-"]').count() == 1

                # Wait for AI portrait analysis triggered by user import to settle
                page.wait_for_function(
                    "() => !document.querySelector('[data-testid=\"ai-progress-pill\"]')",
                    timeout=90000,
                )

                # Color panel: demo reference thumbnails hidden, no-demo hint visible
                page.get_by_test_id("inspector-tab-color").click()
                page.get_by_test_id("color-match-no-demo-hint").wait_for(state="visible", timeout=5000)
                assert page.locator('[data-testid="color-match-demo-refs"]').count() == 0
                page.screenshot(path=str(SCREENSHOT_DIR / "no_demo_02_imported_color_panel.png"))

                # Body/Bg panel: scenic demo background tab ('实景库') hidden; solid & custom available
                page.get_by_test_id("inspector-tab-bodyBg").click()
                body_text = page.get_by_test_id("right-inspector").inner_text()
                assert "实景库" not in body_text, "Scenic demo tab '实景库' should be hidden in no-demo build"
                assert "纯色底" in body_text and "自定义" in body_text
                page.screenshot(path=str(SCREENSHOT_DIR / "no_demo_03_body_bg_panel.png"))
            else:
                # Demo-enabled build: all 5 demo photos seeded, empty state hidden, demo refs & scenic bg visible
                assert page.locator('[data-testid="empty-workspace-import"]').count() == 0
                page.wait_for_function(
                    "() => document.querySelectorAll('[data-testid^=\"filmstrip-item-\"]').length === 5",
                    timeout=10000,
                )
                page.wait_for_function(
                    "() => !document.querySelector('[data-testid=\"ai-progress-pill\"]')",
                    timeout=90000,
                )

                page.get_by_test_id("inspector-tab-color").click()
                page.get_by_test_id("color-match-demo-refs").wait_for(state="visible", timeout=5000)
                assert page.locator('[data-testid^="color-match-ref-"]').count() == 3

                page.get_by_test_id("inspector-tab-bodyBg").click()
                body_text = page.get_by_test_id("right-inspector").inner_text()
                assert "实景库" in body_text, "Demo-enabled build should keep '实景库' tab visible"
                page.screenshot(path=str(SCREENSHOT_DIR / "demo_enabled_01_workspace.png"))

            assert len(console_errors) == 0, f"Console errors: {console_errors}"
            assert len(page_errors) == 0, f"Page errors: {page_errors}"
            assert len(http_errors) == 0, f"HTTP >=400 errors: {http_errors}"
        finally:
            context.close()
            browser.close()
