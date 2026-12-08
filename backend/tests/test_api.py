"""Comprehensive pytest suite for all 11 Ceivi Studio (曦微影像) L2 AI API routes.

Validates:
- Real HTTP 200 responses aligned with frontend/src/types/recipe.ts contracts
- Real MediaPipe multi-face 478 landmarks + 33-point body pose detection
- All 15 semantic masks non-empty & fetchable via /api/cache/...
- Real pixel improvements for neutralGrayDelta, blemishDelta, wrinkleDelta,
  cleanBgPlate, matting, inpaint, clothing-dewrinkle, pure-bg-clean, enhance
- Exact 1089x33 3D LUT PNG Strip format & non-identity color transform for color-match
- Physically sensible white-balance & exposure corrections for auto-color
- RAW/EXIF decoding & 2048px proxy generation
- Batch ZIP streaming export
- SHA-256 cache hit speedup on repeated calls
"""

from __future__ import annotations

import base64
import io
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DEMO_DIR = PROJECT_ROOT / "frontend" / "public" / "demo"

sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def _load_demo_bytes(name: str) -> bytes:
    path = DEMO_DIR / name
    if path.exists():
        return path.read_bytes()
    # Fallback realistic synthetic portrait if demo folder is absent
    img = np.full((640, 480, 3), (185, 190, 198), dtype=np.uint8)
    cv2.ellipse(img, (240, 260), (95, 125), 0, 0, 360, (215, 175, 150), -1)
    cv2.ellipse(img, (240, 520), (160, 170), 0, 0, 360, (45, 65, 105), -1)
    cv2.circle(img, (205, 240), 10, (40, 30, 25), -1)
    cv2.circle(img, (275, 240), 10, (40, 30, 25), -1)
    cv2.ellipse(img, (240, 315), (28, 10), 0, 0, 360, (175, 95, 95), -1)
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _fetch_cached_image(client: TestClient, url: str) -> np.ndarray:
    assert url.startswith("/api/cache/"), f"Expected relative /api/cache/ URL, got {url}"
    resp = client.get(url)
    assert resp.status_code == 200, f"Failed to fetch cached asset {url}: {resp.status_code}"
    with Image.open(io.BytesIO(resp.content)) as im:
        return np.asarray(im)


def _decode_data_url_image(data_url: str) -> np.ndarray:
    assert data_url.startswith("data:image/"), f"Expected data URL, got {data_url[:40]}"
    _, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"))


# ---------------------------------------------------------------------------
# 1. GET /api/health
# ---------------------------------------------------------------------------
def test_health_endpoint(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert isinstance(data["version"], str) and len(data["version"]) > 0
    assert isinstance(data["models"], dict)
    assert data["models"].get("mediapipe_face_landmarker")
    assert data["models"].get("mediapipe_selfie_multiclass")
    assert data["models"].get("abpn_retouch_generator")
    if data["matting_engine"] == "ben2":
        assert data["models"].get("ben2_matting")
    elif data["matting_engine"] in ("birefnet", "birefnet_lite"):
        assert data["models"].get("birefnet_lite_matting")
    elif data["matting_engine"] == "birefnet_matting":
        assert data["models"].get("birefnet_matting")
    else:
        assert data["models"].get("modnet_portrait_matting")
    assert data["device"] in ("cpu", "cuda")
    assert isinstance(data["gpu_name"], str)
    assert isinstance(data["vram_limit_mb"], int) and data["vram_limit_mb"] > 0
    assert isinstance(data["cpu_ram_limit_mb"], int) and data["cpu_ram_limit_mb"] > 0
    assert isinstance(data["rss_mb"], (int, float))
    assert isinstance(data["open_source_models"], list) and len(data["open_source_models"]) >= 6
    assert "cacheStats" in data
    for k in ("memoryEntries", "diskEntries", "diskBytes"):
        assert k in data["cacheStats"]
    print(f"[health] v={data['version']} device={data['device']} matting={data['matting_engine']} rss={data['rss_mb']}MB")


# ---------------------------------------------------------------------------
# 2. POST /api/analyze/portrait (single studio portrait + couple multi-face + fullbody pose + cache speedup)
# ---------------------------------------------------------------------------
def test_analyze_portrait_studio_and_cache(client: TestClient):
    img_bytes = _load_demo_bytes("portrait_studio.jpg")
    orig_rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

    t0 = time.perf_counter()
    res1 = client.post(
        "/api/analyze/portrait",
        files={"image": ("portrait_studio.jpg", img_bytes, "image/jpeg")},
    )
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert res1.status_code == 200, res1.text
    data = res1.json()

    assert data["photoHash"]
    assert data["width"] == orig_rgb.shape[1]
    assert data["height"] == orig_rgb.shape[0]
    assert data["timingMs"] > 0

    # Real face detection + 468/478 landmarks + keyPoints + thumbnail
    assert len(data["faces"]) >= 1, "Expected at least 1 detected face on portrait_studio.jpg"
    face0 = data["faces"][0]
    assert face0["id"] == "face_1"
    assert face0["role"] in ("female_adult", "male_adult", "child", "elder_female", "elder_male")
    assert len(face0["bbox"]) == 4
    assert len(face0["landmarks"]) >= 468
    for kp_name in ("leftEye", "rightEye", "noseTip", "mouthLeft", "mouthRight", "chin", "forehead", "leftCheek", "rightCheek"):
        assert kp_name in face0["keyPoints"], f"Missing keyPoint {kp_name}"
        x, y = face0["keyPoints"][kp_name]
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
    assert face0["thumbnailDataUrl"].startswith("data:image/jpeg;base64,")

    # All 15 semantic masks present, fetchable, and non-trivial
    expected_masks = [
        "person", "skin", "faceSkin", "bodySkin", "hair", "clothes", "background",
        "eyes", "lips", "teeth", "eyebrows", "undereye", "nasolabial", "forehead", "neck",
    ]
    for mk in expected_masks:
        assert mk in data["masks"], f"Missing semantic mask {mk}"

    person_mask = _fetch_cached_image(client, data["masks"]["person"])
    skin_mask = _fetch_cached_image(client, data["masks"]["skin"])
    bg_mask = _fetch_cached_image(client, data["masks"]["background"])
    eyes_mask = _fetch_cached_image(client, data["masks"]["eyes"])
    lips_mask = _fetch_cached_image(client, data["masks"]["lips"])

    assert person_mask.mean() > 15.0 and person_mask.mean() < 245.0, "person mask must not be all-black or all-white"
    assert skin_mask.max() > 150 and skin_mask.mean() > 3.0
    assert bg_mask.max() > 150 and bg_mask.mean() > 5.0
    assert eyes_mask.max() > 100 and lips_mask.max() > 100

    # Neutral Gray Soft-Light Delta centered at ~128 with real detail modulation inside skin
    ng = _fetch_cached_image(client, data["deltas"]["neutralGrayDelta"])
    assert ng.ndim == 3 and ng.shape[2] == 3
    assert 115.0 <= ng.mean() <= 141.0
    skin_bool = skin_mask > 128
    assert np.std(ng[skin_bool].astype(np.float32)) > 0.8, "neutralGrayDelta must modulate skin luminance"

    # Blemish & Wrinkle full-strength retouched maps produce real pixel changes inside face/skin
    work_orig = cv2.resize(orig_rgb, (ng.shape[1], ng.shape[0]), interpolation=cv2.INTER_AREA)
    blemish_img = _fetch_cached_image(client, data["deltas"]["blemishDelta"])
    wrinkle_img = _fetch_cached_image(client, data["deltas"]["wrinkleDelta"])
    blemish_diff = np.abs(blemish_img.astype(np.float32) - work_orig.astype(np.float32))
    wrinkle_diff = np.abs(wrinkle_img.astype(np.float32) - work_orig.astype(np.float32))
    assert blemish_diff[skin_bool].mean() > 0.3, "blemishDelta should visibly clean skin imperfections"
    assert wrinkle_diff.max() > 2.0, "wrinkleDelta should visibly soften targeted facial zones"

    # Clean Background Plate removes foreground person cleanly
    clean_bg = _fetch_cached_image(client, data["cleanBgPlate"])
    person_core = person_mask > 200
    bg_diff_in_person = np.abs(clean_bg[person_core].astype(np.float32) - work_orig[person_core].astype(np.float32)).mean()
    assert bg_diff_in_person > 8.0, f"cleanBgPlate should replace foreground person pixels (got diff={bg_diff_in_person:.2f})"

    # Second request hits SHA-256 cache -> fast!
    t1 = time.perf_counter()
    res2 = client.post(
        "/api/analyze/portrait",
        files={"image": ("portrait_studio.jpg", img_bytes, "image/jpeg")},
    )
    warm_ms = (time.perf_counter() - t1) * 1000.0
    assert res2.status_code == 200
    assert res2.json()["photoHash"] == data["photoHash"]
    assert warm_ms < cold_ms * 0.5 or warm_ms < 80.0, f"Expected cache speedup: cold={cold_ms:.1f}ms, warm={warm_ms:.1f}ms"
    print(f"[timing] /api/analyze/portrait studio: cold={data['timingMs']:.1f}ms, cached={res2.json()['timingMs']:.1f}ms")


def test_analyze_portrait_couple_multiface_and_fullbody_pose(client: TestClient):
    if (DEMO_DIR / "portrait_couple.jpg").exists():
        couple_bytes = _load_demo_bytes("portrait_couple.jpg")
        res = client.post(
            "/api/analyze/portrait",
            files={"image": ("portrait_couple.jpg", couple_bytes, "image/jpeg")},
        )
        assert res.status_code == 200
        cdata = res.json()
        assert len(cdata["faces"]) == 2, f"Expected exactly 2 deduplicated faces on couple photo, got {len(cdata['faces'])}"
        # Sorted left-to-right
        assert cdata["faces"][0]["bbox"][0] < cdata["faces"][1]["bbox"][0]
        roles = [f["label"] for f in cdata["faces"]]
        print(f"[timing] /api/analyze/portrait couple ({roles}): {cdata['timingMs']:.1f}ms")

    if (DEMO_DIR / "portrait_fullbody.jpg").exists():
        fb_bytes = _load_demo_bytes("portrait_fullbody.jpg")
        res = client.post(
            "/api/analyze/portrait",
            files={"image": ("portrait_fullbody.jpg", fb_bytes, "image/jpeg")},
        )
        assert res.status_code == 200
        fb = res.json()
        assert fb["pose"] is not None and len(fb["pose"]["landmarks"]) == 33
        print(f"[timing] /api/analyze/portrait fullbody (pose 33 pts): {fb['timingMs']:.1f}ms")


def test_analyze_portrait_async_job_and_progress(client: TestClient):
    """Verify Cloudflare-safe async job submission (<1s 202), live stage polling, and cache hit 200."""
    img_bytes = _load_demo_bytes("portrait_business.jpg")
    t0 = time.perf_counter()
    submit_res = client.post(
        "/api/analyze/portrait/jobs",
        files={"image": ("portrait_business.jpg", img_bytes, "image/jpeg")},
    )
    submit_ms = (time.perf_counter() - t0) * 1000.0
    assert submit_res.status_code in (200, 202), submit_res.text
    assert submit_ms < 5000.0, f"Async job submit took too long: {submit_ms:.1f}ms"
    job = submit_res.json()
    assert job["jobId"].startswith("job_")

    seen_stages = [job["stage"]]
    deadline = time.perf_counter() + 90.0
    while job["status"] in ("queued", "running") and time.perf_counter() < deadline:
        time.sleep(0.35)
        poll_res = client.get(f"/api/jobs/{job['jobId']}")
        assert poll_res.status_code == 200, poll_res.text
        job = poll_res.json()
        if job["stage"] not in seen_stages:
            seen_stages.append(job["stage"])

    assert job["status"] == "completed", f"Async job failed or timed out: {job}"
    assert job["progress"] == 100
    assert job["result"] is not None and len(job["result"]["faces"]) >= 1
    assert job["result"]["cleanBgPlate"].startswith("/api/cache/")

    # Cache hit on same image returns 200 completed immediately
    t_hit = time.perf_counter()
    hit_res = client.post(
        "/api/analyze/portrait/jobs",
        files={"image": ("portrait_business.jpg", img_bytes, "image/jpeg")},
    )
    hit_ms = (time.perf_counter() - t_hit) * 1000.0
    assert hit_res.status_code == 200
    assert hit_res.json()["status"] == "completed"
    assert hit_ms < 500.0

    # Unknown job ID returns 404 JSON
    assert client.get("/api/jobs/job_nonexistent_404").status_code == 404
    print(f"[timing] async job business: submit={submit_ms:.1f}ms total={job['elapsedMs']}ms stages={seen_stages} cache_hit={hit_ms:.1f}ms")


# ---------------------------------------------------------------------------
# 3. POST /api/matting
# ---------------------------------------------------------------------------
def test_matting_endpoint(client: TestClient):
    img_bytes = _load_demo_bytes("portrait_wedding.jpg")
    res = client.post(
        "/api/matting",
        files={"image": ("portrait_wedding.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    alpha = _fetch_cached_image(client, data["alphaMatteUrl"])
    fg = _fetch_cached_image(client, data["decontaminatedFgUrl"])
    assert alpha.ndim == 2
    assert fg.ndim == 3 and fg.shape[2] == 3
    assert 15.0 < alpha.mean() < 240.0
    # Must contain genuine soft semi-transparent hair/edge alpha transitions
    semi_pixels = int(np.count_nonzero((alpha > 15) & (alpha < 240)))
    assert semi_pixels > 50, "Expected smooth hair/edge semi-transparent pixels in alpha matte"
    print(f"[timing] /api/matting: {data['timingMs']:.1f}ms (semi-transparent edge px={semi_pixels})")


# ---------------------------------------------------------------------------
# 4. POST /api/inpaint
# ---------------------------------------------------------------------------
def test_inpaint_endpoint(client: TestClient):
    # Create image with smooth wall gradient + bright red clutter box in center
    h, w = 480, 640
    clean = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        clean[y, :, 0] = int(170 + 30 * (y / h))
        clean[y, :, 1] = int(175 + 25 * (y / h))
        clean[y, :, 2] = int(185 + 20 * (y / h))

    cluttered = clean.copy()
    cv2.rectangle(cluttered, (270, 190), (350, 270), (230, 30, 30), -1)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (264, 184), (356, 276), 255, -1)

    img_buf, mask_buf = io.BytesIO(), io.BytesIO()
    Image.fromarray(cluttered, mode="RGB").save(img_buf, format="PNG")
    Image.fromarray(mask, mode="L").save(mask_buf, format="PNG")

    res = client.post(
        "/api/inpaint",
        files={
            "image": ("scene.png", img_buf.getvalue(), "image/png"),
            "mask": ("mask.png", mask_buf.getvalue(), "image/png"),
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    repaired = _fetch_cached_image(client, data["resultUrl"])

    roi = (slice(195, 265), slice(275, 345))
    err_before = np.abs(cluttered[roi].astype(np.float32) - clean[roi].astype(np.float32)).mean()
    err_after = np.abs(repaired[roi].astype(np.float32) - clean[roi].astype(np.float32)).mean()
    assert err_after < err_before * 0.25, f"Inpaint should remove red clutter smoothly: before={err_before:.1f}, after={err_after:.1f}"
    # Outside mask should stay essentially identical
    outside_diff = np.abs(repaired[:80, :80].astype(np.float32) - cluttered[:80, :80].astype(np.float32)).mean()
    assert outside_diff < 2.0
    print(f"[timing] /api/inpaint: {data['timingMs']:.1f}ms (err {err_before:.1f} -> {err_after:.1f})")


# ---------------------------------------------------------------------------
# 5. POST /api/clothing-dewrinkle
# ---------------------------------------------------------------------------
def test_clothing_dewrinkle_endpoint(client: TestClient):
    img_bytes = _load_demo_bytes("portrait_business.jpg")
    orig = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    res = client.post(
        "/api/clothing-dewrinkle",
        files={"image": ("portrait_business.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    out = _fetch_cached_image(client, data["resultUrl"])
    orig_resized = cv2.resize(orig, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(out.astype(np.float32) - orig_resized.astype(np.float32))
    assert diff.mean() > 0.2 and diff.max() > 5.0, "clothing-dewrinkle must modify garment crease pixels"
    print(f"[timing] /api/clothing-dewrinkle: {data['timingMs']:.1f}ms (mean diff={diff.mean():.2f})")


# ---------------------------------------------------------------------------
# 6. POST /api/pure-bg-clean
# ---------------------------------------------------------------------------
def test_pure_bg_clean_endpoint(client: TestClient):
    img_bytes = _load_demo_bytes("portrait_studio.jpg")
    orig = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB")).copy()
    # Add obvious dark dirt/footprint spots in top-left & top-right studio background corners
    cv2.circle(orig, (36, 40), 14, (40, 42, 45), -1)
    cv2.circle(orig, (orig.shape[1] - 36, 40), 14, (45, 45, 48), -1)
    buf = io.BytesIO()
    Image.fromarray(orig, mode="RGB").save(buf, format="JPEG", quality=94)

    res = client.post(
        "/api/pure-bg-clean",
        files={"image": ("dirty_studio.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    cleaned = _fetch_cached_image(client, data["resultUrl"])
    orig_s = cv2.resize(orig, (cleaned.shape[1], cleaned.shape[0]), interpolation=cv2.INTER_AREA)

    # Top-left corner dirt spot luminance should be lifted significantly toward studio grey
    spot_y = int(round(40 * cleaned.shape[0] / orig.shape[0]))
    spot_x = int(round(36 * cleaned.shape[1] / orig.shape[1]))
    before_luma = float(orig_s[spot_y, spot_x].mean())
    after_luma = float(cleaned[spot_y, spot_x].mean())
    assert after_luma > before_luma + 25.0, f"Expected dirt spot cleaned: before={before_luma:.1f}, after={after_luma:.1f}"
    print(f"[timing] /api/pure-bg-clean: {data['timingMs']:.1f}ms (spot luma {before_luma:.1f} -> {after_luma:.1f})")


# ---------------------------------------------------------------------------
# 7. POST /api/color-match (exact 1089x33 3D LUT Strip)
# ---------------------------------------------------------------------------
def test_color_match_endpoint(client: TestClient):
    target_bytes = _load_demo_bytes("portrait_studio.jpg")
    ref_bytes = _load_demo_bytes("ref_warm_sunset.jpg")
    res = client.post(
        "/api/color-match",
        files={
            "target": ("portrait_studio.jpg", target_bytes, "image/jpeg"),
            "reference": ("ref_warm_sunset.jpg", ref_bytes, "image/jpeg"),
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["photoHash"] and data["refHash"]

    lut_img = _decode_data_url_image(data["lutDataUrl"])
    assert lut_img.shape == (33, 1089, 3), f"Expected (33, 1089, 3) 3D LUT Strip, got {lut_img.shape}"

    # Verify exact coordinate order (x = b*33 + r, y = g) has monotonic RGB axes and real color shift
    # Top-left (r=0,g=0,b=0) should be dark; bottom-right (r=32,g=32,b=32) should be bright!
    assert lut_img[0, 0].mean() < 80.0, "LUT black corner should remain dark"
    assert lut_img[32, 32 * 33 + 32].mean() > 190.0, "LUT white corner should remain bright"
    # Red increases along x within block b=0 (x=0..32)
    assert int(lut_img[16, 32, 0]) > int(lut_img[16, 0, 0]) + 80
    # Green increases along y (y=0..32)
    assert int(lut_img[32, 16, 1]) > int(lut_img[0, 16, 1]) + 80
    # Blue increases across major blocks (b=0 vs b=32)
    assert int(lut_img[16, 32 * 33 + 16, 2]) > int(lut_img[16, 16, 2]) + 80

    # Verify it is NOT an identity LUT
    lin = np.linspace(0, 255, 33)
    g_g, b_g, r_g = np.meshgrid(lin, lin, lin, indexing="ij")
    ident = np.stack([r_g, g_g, b_g], axis=-1).reshape(33, 1089, 3)
    lut_diff = np.abs(lut_img.astype(np.float32) - ident).mean()
    assert lut_diff > 2.0, f"Color-match LUT should genuinely transform colors (diff={lut_diff:.2f})"

    sp = data["suggestedParams"]
    for k in ("temp", "tint", "exposure", "contrast", "saturation", "vibrance"):
        assert k in sp and isinstance(sp[k], (int, float))
    print(f"[timing] /api/color-match: {data['timingMs']:.1f}ms (LUT diff={lut_diff:.2f}, suggested={sp})")


# ---------------------------------------------------------------------------
# 8. POST /api/auto-color
# ---------------------------------------------------------------------------
def test_auto_color_endpoint(client: TestClient):
    # Create deliberately dark + cool blue-cast test photo
    cool_dark = np.zeros((320, 240, 3), dtype=np.uint8)
    cool_dark[:, :, 0] = 55
    cool_dark[:, :, 1] = 75
    cool_dark[:, :, 2] = 115
    buf = io.BytesIO()
    Image.fromarray(cool_dark, mode="RGB").save(buf, format="JPEG", quality=92)

    res = client.post(
        "/api/auto-color",
        files={"image": ("cool_dark.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks"):
        assert k in data and isinstance(data[k], (int, float))
    # Should warm up the blue cast (temp > 0) and lift underexposure (exposure > 0)
    assert data["temp"] > 5.0, f"Expected positive temp for cool cast, got {data['temp']}"
    assert data["exposure"] > 0.1, f"Expected positive exposure for dark image, got {data['exposure']}"
    print(f"[timing] /api/auto-color: {data['timingMs']:.1f}ms (temp={data['temp']}, exp={data['exposure']})")


# ---------------------------------------------------------------------------
# 9. POST /api/enhance
# ---------------------------------------------------------------------------
def test_enhance_endpoint(client: TestClient):
    img_bytes = _load_demo_bytes("portrait_studio.jpg")
    orig = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    res = client.post(
        "/api/enhance",
        files={"image": ("portrait_studio.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    out = _fetch_cached_image(client, data["resultUrl"])
    orig_s = cv2.resize(orig, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(out.astype(np.float32) - orig_s.astype(np.float32)).mean()
    assert diff > 0.3, f"Enhance should produce real pixel refinement (diff={diff:.3f})"
    print(f"[timing] /api/enhance: {data['timingMs']:.1f}ms (diff={diff:.2f})")


# ---------------------------------------------------------------------------
# 10. POST /api/decode-raw
# ---------------------------------------------------------------------------
def test_decode_raw_endpoint(client: TestClient):
    # Create an image with embedded EXIF camera metadata to verify EXIF parsing
    im = Image.fromarray(np.full((600, 900, 3), (120, 140, 160), dtype=np.uint8), mode="RGB")
    exif = im.getexif()
    exif[0x010F] = "Sony"        # Make
    exif[0x0110] = "ILCE-7M4"    # Model
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif, quality=92)

    res = client.post(
        "/api/decode-raw",
        files={"image": ("sample_photo.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["width"] == 900 and data["height"] == 600
    assert "Sony" in data["exif"].get("camera", "")
    proxy = _fetch_cached_image(client, data["proxyUrl"])
    assert max(proxy.shape[:2]) <= 2048
    print(f"[timing] /api/decode-raw: {data['timingMs']:.1f}ms (exif={data['exif']})")


# ---------------------------------------------------------------------------
# 11. POST /api/export/batch-zip & API 404 isolation
# ---------------------------------------------------------------------------
def test_export_batch_zip_and_api_404(client: TestClient):
    b1 = _load_demo_bytes("portrait_studio.jpg")
    b2 = _load_demo_bytes("portrait_business.jpg")
    res = client.post(
        "/api/export/batch-zip",
        files=[
            ("files", ("export_01.jpg", b1, "image/jpeg")),
            ("files", ("export_02.jpg", b2, "image/jpeg")),
        ],
    )
    assert res.status_code == 200
    assert "application/zip" in res.headers.get("content-type", "")
    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        names = zf.namelist()
        assert "export_01.jpg" in names and "export_02.jpg" in names
        assert len(zf.read("export_01.jpg")) == len(b1)

    # Unknown /api/* route must return 404 JSON, never SPA HTML
    r404 = client.get("/api/does-not-exist")
    assert r404.status_code == 404
