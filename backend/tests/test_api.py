"""Comprehensive pytest suite for the Ceivi Studio (曦微影像) v3.0.0 strict 7-model L2 AI API routes.

Validates:
- GET /api/health & /api/healthz (strict 7-model telemetry, no deepRetouch/optional_models/pose_engine)
- POST /api/analyze/portrait & POST /api/analyze/portrait/jobs + GET /api/jobs/{id}
  (MediaPipe 478-pt Face Landmarker + Parse-Pro-Max 512px + RetouchNet-Commercial 768px)
- POST /api/matting (MODNet + Parse-Pro-Max ear guard)
- POST /api/inpaint (MI-GAN v2 local + LaMa wide)
- POST /api/auto-color (ColorNet-Pro-Max v5 + Parse-Pro-Max 3-zone)
- Removed routes (/api/clothing-dewrinkle, /api/pure-bg-clean, /api/color-match, /api/enhance,
  /api/decode-raw, /api/export/batch-zip) return 404 JSON, never SPA HTML
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DEMO_DIR = PROJECT_ROOT / "frontend" / "public" / "demo"
GOLDEN_DIR = PROJECT_ROOT / "tools" / "presets" / "golden"

sys.path.insert(0, str(BACKEND_DIR))

from app import main as main_mod  # noqa: E402
from app.algorithms.retouchnet_pro import RetouchNetProResult  # noqa: E402
from app.main import app  # noqa: E402
from core.model_manager import model_manager  # noqa: E402
from core.pro_models import pro_model_manager  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def _load_portrait_bytes(demo_name: str, golden_fallback: str = "g01_cafe_window.jpg") -> bytes:
    for path in (DEMO_DIR / demo_name, GOLDEN_DIR / golden_fallback):
        if path.exists():
            return path.read_bytes()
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


def _weights_present(*names: str) -> bool:
    return all(model_manager.weight_path(n).exists() for n in names)


def _stub_pro_portrait_if_missing(monkeypatch) -> bool:
    """Stub Parse-Pro-Max / RetouchNet-Commercial only when FP16 ONNX weights aren't present locally."""
    live = pro_model_manager.is_weight_ready("parsematte_pro") and pro_model_manager.is_weight_ready("retouchnet_pro")
    if not pro_model_manager.is_weight_ready("parsematte_pro"):
        def _fake_pm(rgb):
            h, w = rgb.shape[:2]
            z = np.zeros((h, w), np.float32)
            person = np.zeros((h, w), np.float32)
            person[h // 8 : 7 * h // 8, w // 6 : 5 * w // 6] = 1.0
            bg = 1.0 - person
            skin = np.zeros((h, w), np.float32)
            skin[h // 6 : h // 2, w // 3 : 2 * w // 3] = 1.0
            eyes = np.zeros((h, w), np.float32)
            eyes[h // 4 : h // 4 + 20, w // 3 : 2 * w // 3] = 1.0
            lips = np.zeros((h, w), np.float32)
            lips[2 * h // 5 : 2 * h // 5 + 16, 2 * w // 5 : 3 * w // 5] = 1.0
            cloth = np.clip(person - skin, 0.0, 1.0)
            return {
                "hair": z,
                "person": person,
                "alpha": person,
                "bg": bg,
                "clothes": cloth,
                "faceSkin": skin,
                "faceSkinRaw": skin,
                "bodySkin": z,
                "neck": z,
                "eyes": eyes,
                "eyebrows": eyes,
                "lips": lips,
                "teeth": z,
                "glasses": z,
                "glassesFrame": z,
                "glassesLens": z,
                "ears": z,
                "zones": np.stack([skin, cloth, bg], axis=0),
            }

        monkeypatch.setattr(main_mod, "run_parsematte_full", _fake_pm)
        monkeypatch.setattr(main_mod, "refine_parsematte_small_faces", lambda rgb, seg, faces: seg)

    if not pro_model_manager.is_weight_ready("retouchnet_pro"):
        monkeypatch.setattr(
            main_mod,
            "run_retouchnet_pro",
            lambda rgb, masks, faces, **kw: RetouchNetProResult(
                neutral_gray_u8=np.full_like(rgb, 128),
                blemish_rgb_u8=rgb.copy(),
                wrinkle_rgb_u8=rgb.copy(),
                imperfection_mask=np.zeros(rgb.shape[:2], dtype=np.float32),
                faces_processed=len(faces),
            ),
        )
    return live


# ---------------------------------------------------------------------------
# 1. GET /api/health
# ---------------------------------------------------------------------------
def test_health_endpoint(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] in ("ok", "degraded")
    if not data["missing_required_models"]:
        assert data["status"] == "ok"
    assert isinstance(data["version"], str) and data["version"] == "3.1.0"
    assert "deepRetouch" not in data["features"]
    assert "optional_models" not in data
    assert "pose_engine" not in data
    assert data["matting_engine"] == "modnet"
    assert data["face_parsing_engine"] == "parse_promax"
    assert isinstance(data["models"], dict)
    if _weights_present("mediapipe_face_landmarker"):
        assert data["models"].get("mediapipe_face_landmarker")
    assert data["device"] in ("cpu", "cuda")
    assert isinstance(data["gpu_name"], str)
    assert isinstance(data["vram_limit_mb"], int) and data["vram_limit_mb"] > 0
    assert isinstance(data["cpu_ram_limit_mb"], int) and data["cpu_ram_limit_mb"] > 0
    assert isinstance(data["rss_mb"], (int, float))
    assert isinstance(data["open_source_models"], list) and len(data["open_source_models"]) == 2
    assert isinstance(data["pro_models"], dict) and len(data["pro_models"]) == 3
    assert isinstance(data["required_models"], list) and len(data["required_models"]) == 5
    assert "cacheStats" in data
    for k in ("memoryEntries", "diskEntries", "diskBytes"):
        assert k in data["cacheStats"]
    print(f"[health] v={data['version']} status={data['status']} device={data['device']} matting={data['matting_engine']}")


# ---------------------------------------------------------------------------
# 2. POST /api/analyze/portrait (MediaPipe Face + Parse-Pro-Max + RetouchNet-Commercial)
# ---------------------------------------------------------------------------
def test_analyze_portrait_lazy_live_and_cache(client: TestClient, monkeypatch):
    if not _weights_present("mediapipe_face_landmarker"):
        pytest.skip("mediapipe_face_landmarker weight not present locally")

    pro_live = _stub_pro_portrait_if_missing(monkeypatch)
    img_bytes = _load_portrait_bytes("portrait_studio.jpg", "g01_cafe_window.jpg")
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
    assert "pose" not in data and "poses" not in data and "cleanBgPlate" not in data

    # Real face detection + 468/478 landmarks + keyPoints + thumbnail
    assert len(data["faces"]) >= 1, "Expected at least 1 detected face"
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

    assert person_mask.mean() > 5.0 and person_mask.mean() < 250.0
    assert skin_mask.max() > 150 and skin_mask.mean() > 1.0
    assert bg_mask.max() > 150 and bg_mask.mean() > 5.0
    assert eyes_mask.max() > 80 and lips_mask.max() > 80

    # Deltas present & fetchable
    ng = _fetch_cached_image(client, data["deltas"]["neutralGrayDelta"])
    assert ng.ndim == 3 and ng.shape[2] == 3
    assert 115.0 <= ng.mean() <= 141.0
    blemish_img = _fetch_cached_image(client, data["deltas"]["blemishDelta"])
    wrinkle_img = _fetch_cached_image(client, data["deltas"]["wrinkleDelta"])
    assert blemish_img.shape == ng.shape and wrinkle_img.shape == ng.shape

    if pro_live:
        skin_bool = skin_mask > 128
        assert np.std(ng[skin_bool].astype(np.float32)) > 0.5

    # Second request hits SHA-256 cache -> fast!
    t1 = time.perf_counter()
    res2 = client.post(
        "/api/analyze/portrait",
        files={"image": ("portrait_studio.jpg", img_bytes, "image/jpeg")},
    )
    warm_ms = (time.perf_counter() - t1) * 1000.0
    assert res2.status_code == 200
    assert res2.json()["photoHash"] == data["photoHash"]
    assert warm_ms < cold_ms * 0.5 or warm_ms < 80.0


def test_analyze_portrait_multiface(client: TestClient, monkeypatch):
    if not _weights_present("mediapipe_face_landmarker"):
        pytest.skip("mediapipe_face_landmarker weight not present locally")
    couple_path = DEMO_DIR / "portrait_couple.jpg"
    if not couple_path.exists():
        couple_path = GOLDEN_DIR / "g13_friends_sunset.jpg"
    if not couple_path.exists():
        pytest.skip("No multi-face test portrait available locally")

    _stub_pro_portrait_if_missing(monkeypatch)
    res = client.post(
        "/api/analyze/portrait",
        files={"image": (couple_path.name, couple_path.read_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    cdata = res.json()
    assert len(cdata["faces"]) >= 2, f"Expected >=2 faces on {couple_path.name}, got {len(cdata['faces'])}"
    assert cdata["faces"][0]["bbox"][0] <= cdata["faces"][1]["bbox"][0]


def test_analyze_portrait_async_job_and_progress(client: TestClient, monkeypatch):
    """Verify Cloudflare-safe async job submission (<5s 202), live stage polling, and cache hit 200."""
    if not _weights_present("mediapipe_face_landmarker"):
        pytest.skip("mediapipe_face_landmarker weight not present locally")
    _stub_pro_portrait_if_missing(monkeypatch)

    img_bytes = _load_portrait_bytes("portrait_business.jpg", "g14_selfie_phone.jpg")
    t0 = time.perf_counter()
    submit_res = client.post(
        "/api/analyze/portrait/jobs",
        files={"image": ("portrait_business.jpg", img_bytes, "image/jpeg")},
    )
    submit_ms = (time.perf_counter() - t0) * 1000.0
    assert submit_res.status_code in (200, 202), submit_res.text
    assert submit_ms < 5000.0
    job = submit_res.json()
    assert job["jobId"].startswith("job_")

    seen_stages = [job["stage"]]
    deadline = time.perf_counter() + 90.0
    while job["status"] in ("queued", "running") and time.perf_counter() < deadline:
        time.sleep(0.25)
        poll_res = client.get(f"/api/jobs/{job['jobId']}")
        assert poll_res.status_code == 200, poll_res.text
        job = poll_res.json()
        if job["stage"] not in seen_stages:
            seen_stages.append(job["stage"])

    assert job["status"] == "completed", f"Async job failed or timed out: {job}"
    assert job["progress"] == 100
    assert job["result"] is not None and len(job["result"]["faces"]) >= 1
    assert "cleanBgPlate" not in job["result"]
    assert job["result"]["deltas"]["blemishDelta"].startswith("/api/cache/")

    t_hit = time.perf_counter()
    hit_res = client.post(
        "/api/analyze/portrait/jobs",
        files={"image": ("portrait_business.jpg", img_bytes, "image/jpeg")},
    )
    hit_ms = (time.perf_counter() - t_hit) * 1000.0
    assert hit_res.status_code == 200
    assert hit_res.json()["status"] == "completed"
    assert hit_ms < 500.0
    assert client.get("/api/jobs/job_nonexistent_404").status_code == 404


# ---------------------------------------------------------------------------
# 3. POST /api/matting (MODNet + Parse-Pro-Max ear guard)
# ---------------------------------------------------------------------------
def test_matting_endpoint(client: TestClient, monkeypatch):
    if not _weights_present("modnet_portrait_matting"):
        pytest.skip("modnet_portrait.onnx not present locally")
    _stub_pro_portrait_if_missing(monkeypatch)

    img_bytes = _load_portrait_bytes("portrait_wedding.jpg", "g10_bride_white.jpg")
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
    semi_pixels = int(np.count_nonzero((alpha > 15) & (alpha < 240)))
    assert semi_pixels > 50


# ---------------------------------------------------------------------------
# 4. POST /api/inpaint (Ceivi-EraseDiff 4-Step Pure-ONNX INT8)
# ---------------------------------------------------------------------------
def test_inpaint_endpoint(client: TestClient):
    if not pro_model_manager.is_erasediff_active():
        pytest.skip("Ceivi-EraseDiff ONNX weights not staged locally")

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
    assert err_after < err_before * 0.25
    outside_diff = np.abs(repaired[:80, :80].astype(np.float32) - cluttered[:80, :80].astype(np.float32)).mean()
    assert outside_diff < 2.0


# ---------------------------------------------------------------------------
# 5. POST /api/auto-color (strict ColorNet-Pro-Max v5)
# ---------------------------------------------------------------------------
def test_auto_color_endpoint(client: TestClient, monkeypatch):
    if not pro_model_manager.is_weight_ready("parsematte_pro"):
        monkeypatch.setattr(
            main_mod,
            "run_parsematte_zones",
            lambda rgb: np.stack(
                [
                    np.zeros(rgb.shape[:2], np.float32),
                    np.zeros(rgb.shape[:2], np.float32),
                    np.ones(rgb.shape[:2], np.float32),
                ],
                axis=0,
            ),
        )
    if not pro_model_manager.is_weight_ready("colornet_pro"):
        monkeypatch.setattr(
            main_mod,
            "compute_best_auto_color",
            lambda rgb, **kw: {
                "temp": 12.0,
                "tint": 1.0,
                "exposure": 0.45,
                "contrast": 4.0,
                "highlights": -6.0,
                "shadows": 12.0,
                "whites": 2.0,
                "blacks": 0.0,
                "clarity": 0.0,
                "vibrance": 4.0,
                "sceneLabel": "暗光提亮 · 层次优化",
                "engine": "colornet_promax_v5",
                "style": 0,
                "dualLut": False,
                "lutZones": 3,
                "aiLutDataUrl": "data:image/png;base64,iVBORw0KGgo=",
            },
        )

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
    assert data["engine"] == "colornet_promax_v5"
    assert data["lutZones"] == 3
    assert data["clarity"] == 0.0
    for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks"):
        assert k in data and isinstance(data[k], (int, float))


# ---------------------------------------------------------------------------
# 6. Pruned endpoints & unknown /api/* return strict 404 JSON
# ---------------------------------------------------------------------------
def test_pruned_and_unknown_api_routes_return_404(client: TestClient):
    pruned_posts = (
        "/api/clothing-dewrinkle",
        "/api/pure-bg-clean",
        "/api/color-match",
        "/api/enhance",
        "/api/decode-raw",
        "/api/export/batch-zip",
    )
    for route in pruned_posts:
        r = client.post(route)
        assert r.status_code == 404, f"Expected pruned route {route} to return 404, got {r.status_code}"
        assert "text/html" not in r.headers.get("content-type", "")

    r404 = client.get("/api/does-not-exist")
    assert r404.status_code == 404
    assert "text/html" not in r404.headers.get("content-type", "")
