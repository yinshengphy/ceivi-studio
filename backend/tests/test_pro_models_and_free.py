"""Unit & integration tests for self-trained Pro ONNX models and /free login-free guest trial."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.algorithms.color_ai import (
    analyze_scene_profile,
    dual_lut3d_to_strip_png_data_url,
    lut3d_to_strip_png_data_url,
    lut3d_to_strip_rgb,
    rank_builtin_presets,
)
from app.algorithms.parsematte_pro import postprocess_alpha_and_glasses_np
from app.algorithms.retouchnet_pro import encode_neutral_gray_u8
from app.cache_store import cache_store
from app.free_trial import FREE_GUEST_COOKIE, free_trial_guard
from app.main import app
from core.db import db
from core.model_manager import StrictModelUnavailableError, model_manager
from core.pro_models import PRO_MODEL_SPECS, pro_model_manager

REAL_PRO_WEIGHTS_DIR = Path("/tmp/ceivi_pro_weights")
REAL_PORTRAIT_PHOTO = Path(
    "/home/antigravity/upload/cb8fc486-1d5a-4ed0-8d63-2022f93fd1b7/a845a094e7eb46046fd956d6a03cc537.jpg"
)


def _make_sample_jpeg(w: int = 256, h: int = 320, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (210, 175, 155), dtype=np.uint8)
    # Draw synthetic portrait silhouette (head + torso)
    cv2.ellipse(img, (w // 2, h // 3), (w // 5, h // 6), 0, 0, 360, (225, 182, 160), -1)
    cv2.ellipse(img, (w // 2, int(h * 0.78)), (w // 3, h // 4), 0, 0, 360, (55, 70, 95), -1)
    noise = rng.integers(-6, 7, size=img.shape)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _reset_pro_manager() -> None:
    pro_model_manager.shutdown()
    pro_model_manager._verified_sha256.clear()
    pro_model_manager._errors.clear()


# ---------------------------------------------------------------------------
# 1. Pure Unit Tests for Pro Model Math & Postprocessing
# ---------------------------------------------------------------------------


def test_colornet_lut3d_strip_layout_and_png_encoding():
    size = 33
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Identity LUT of shape (3, b, g, r)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    lut = np.stack([rr, gg, bb], axis=0)  # (3, 33, 33, 33)

    strip = lut3d_to_strip_rgb(lut)
    assert strip.shape == (33, 1089, 3)
    assert strip.dtype == np.uint8

    # Check exact pixel coordinate x = b*33 + r, y = g
    for r_i, g_i, b_i in [(0, 0, 0), (32, 0, 0), (0, 32, 0), (0, 0, 32), (16, 8, 24)]:
        px = strip[g_i, b_i * 33 + r_i]
        expected = np.round(np.array([r_i, g_i, b_i], dtype=np.float32) / 32.0 * 255.0).astype(np.uint8)
        np.testing.assert_array_equal(px, expected)

    data_url = lut3d_to_strip_png_data_url(lut)
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    decoded = np.array(Image.open(io.BytesIO(raw)))
    assert decoded.shape == (33, 1089, 3)
    np.testing.assert_array_equal(decoded, strip)


def test_parsematte_postprocess_interior_opacity_and_glasses():
    h, w = 128, 128
    rgb01 = np.full((h, w, 3), 0.72, dtype=np.float32)
    # Dark opaque eyeglass rim vs transparent skin-colored lens region
    rgb01[47:51, 46:82] = 0.06
    probs = np.zeros((11, h, w), dtype=np.float32)
    # Background everywhere, foreground faceSkin in center 60x60 box
    probs[0] = 1.0
    probs[0, 34:94, 34:94] = 0.0
    probs[1, 34:94, 34:94] = 1.0

    # Simulate a dark-interior hole in raw alpha inside the eroded core
    alpha_raw = np.zeros((h, w), dtype=np.float32)
    alpha_raw[34:94, 34:94] = 1.0
    alpha_raw[58:70, 58:70] = 0.2

    # Simulate glasses union over rim + transparent lens below rim
    glasses = np.zeros((2, h, w), dtype=np.float32)
    glasses[0, 47:51, 46:82] = 0.95  # rim
    glasses[1, 51:66, 48:80] = 0.90  # lens

    alpha_safe, m_frame, m_lens, skin_w = postprocess_alpha_and_glasses_np(
        rgb01, probs, glasses, alpha_raw, erode_px=7
    )
    # Interior opacity fill must repair the dark hole to 1.0 while keeping outside bg = 0.0
    assert float(alpha_safe[64, 64]) == pytest.approx(1.0, abs=1e-4)
    assert float(alpha_safe[10, 10]) == pytest.approx(0.0, abs=1e-4)
    # Frame pixels attenuate faceSkin to ~0, deep transparent lens pixels attenuate to ~0.5
    assert float(skin_w[49, 64]) < 0.1
    assert 0.4 <= float(skin_w[62, 64]) <= 0.65
    assert float(m_frame[49, 64]) > 0.8
    assert float(m_lens[62, 64]) > 0.8


def test_retouchnet_neutral_gray_piecewise_encoding():
    arr = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    enc = encode_neutral_gray_u8(arr)
    assert enc.dtype == np.uint8
    assert int(enc[0]) == 0
    assert int(enc[2]) == 128  # EXACT 0.5 -> 128 neutral gray (zero DC tint shift!)
    assert int(enc[4]) == 255
    assert int(enc[1]) == 64
    assert 191 <= int(enc[3]) <= 192


# ---------------------------------------------------------------------------
# 2. Pro Model Registry: Auto Mode, SHA-256 Verification, Rollback Flag
# ---------------------------------------------------------------------------


def test_pro_models_auto_mode_missing_and_tampered_weights(tmp_path, monkeypatch):
    _reset_pro_manager()
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")

    try:
        assert not pro_model_manager.is_active("colornet_pro")
        assert not pro_model_manager.is_active("parsematte_pro")
        assert not pro_model_manager.is_active("retouchnet_pro")

        # Write a >10KB corrupted weight file with the expected filename
        bad_file = tmp_path / PRO_MODEL_SPECS["colornet_pro"]["default_filename"]
        bad_file.write_bytes(b"corrupted-onnx-payload" * 1024)

        # In auto mode, SHA-256 mismatch safely disables the model without crashing
        assert not pro_model_manager.is_active("colornet_pro")
        status = pro_model_manager.status_report()
        assert status["colornet_pro"]["active"] is False
        assert status["colornet_pro"]["error"] and "SHA-256 mismatch" in status["colornet_pro"]["error"]

        # In forced mode (CEIVI_USE_PRO_MODELS=1), tampered weights fail closed
        monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "1")
        with pytest.raises(StrictModelUnavailableError):
            pro_model_manager.require_session("colornet_pro")
    finally:
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 3. End-to-End Test Using Real Downloaded FP16 ONNX Weights (when present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_PRO_WEIGHTS_DIR / "parsematte_tiny_512.fp16.onnx").exists()
    or not (REAL_PRO_WEIGHTS_DIR / "retouchnet_pro_512.fp16.onnx").exists()
    or not (REAL_PRO_WEIGHTS_DIR / "colornet_pro_lut_4ch.fp16.onnx").exists(),
    reason="Real trained Pro FP16 ONNX weights not staged in /tmp/ceivi_pro_weights",
)
def test_real_pro_onnx_end_to_end_pipeline(tmp_path, monkeypatch):
    _reset_pro_manager()
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(REAL_PRO_WEIGHTS_DIR))
    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    monkeypatch.setattr(cache_store, "cache_dir", tmp_path / "cache")
    cache_store.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_store._memory.clear()

    photo_bytes = (
        REAL_PORTRAIT_PHOTO.read_bytes() if REAL_PORTRAIT_PHOTO.exists() else _make_sample_jpeg(512, 640)
    )

    try:
        # 1. Verify all 3 Pro models pass SHA-256 and activate automatically
        assert pro_model_manager.is_active("colornet_pro", style=0)
        assert pro_model_manager.is_active("parsematte_pro")
        assert pro_model_manager.is_active("retouchnet_pro")

        # 2. Verify legacy model residency suppression when Pro models are active
        assert not model_manager.is_resident("easyportrait_face_parsing")
        assert not model_manager.is_resident("mediapipe_selfie_multiclass")
        assert not model_manager.is_resident("modnet_portrait_matting")
        assert not model_manager.is_resident("abpn_retouch_generator")
        assert not model_manager.is_resident("abpn_local_detection")
        assert not model_manager.is_resident("abpn_local_inpainting")
        assert model_manager.is_resident("mediapipe_face_landmarker")
        # migan_inpaint is resident on CUDA (resident_on_cuda=True) and on-demand on CPU
        assert model_manager.is_resident("migan_inpaint") == (model_manager.device_info.device == "cuda")

        # 3. Verify instant rollback via CEIVI_USE_PRO_MODELS=0
        monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "0")
        assert not pro_model_manager.is_active("colornet_pro")
        assert not pro_model_manager.is_active("parsematte_pro")
        assert not pro_model_manager.is_active("retouchnet_pro")
        monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")

        with TestClient(app) as client:
            # 4. /api/health reports Pro features & active_engines while preserving legacy contract
            h = client.get("/api/health")
            assert h.status_code == 200
            hd = h.json()
            assert hd["status"] in ("ok", "degraded")
            assert len(hd["open_source_models"]) == 13
            assert hd["pro_models"]["colornet_pro"]["loaded"] is True
            assert hd["pro_models"]["parsematte_pro"]["loaded"] is True
            assert hd["pro_models"]["retouchnet_pro"]["loaded"] is True
            # Superseded legacy models must NOT appear in missing_required_models when Pro is active
            for superseded in (
                "easyportrait_face_parsing",
                "mediapipe_selfie_multiclass",
                "modnet_portrait_matting",
                "abpn_retouch_generator",
                "abpn_local_detection",
                "abpn_local_inpainting",
            ):
                assert superseded not in hd["missing_required_models"]
            assert hd["features"]["proColor"] is True
            assert hd["features"]["proParseMatte"] is True
            assert hd["features"]["proRetouch"] is True
            assert hd["active_engines"]["color"] == "colornet_pro"
            assert hd["active_engines"]["parsing"] == "parsematte_pro"
            assert hd["active_engines"]["matting"] == "parsematte_pro"
            assert hd["active_engines"]["retouch"] == "retouchnet_pro"

            # 5. /api/auto-color with ColorNet-Pro styles 0 & 1 produces sliders + 1089x33 PNG LUT strip
            r0 = client.post(
                "/api/auto-color",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
                data={"style": "0"},
            )
            assert r0.status_code == 200, r0.text
            d0 = r0.json()
            assert d0["engine"] == "colornet_pro"
            assert d0["style"] == 0
            assert isinstance(d0["aiLutDataUrl"], str) and d0["aiLutDataUrl"].startswith("data:image/png;base64,")
            lut_img = Image.open(io.BytesIO(base64.b64decode(d0["aiLutDataUrl"].split(",", 1)[1])))
            assert lut_img.size == (1089, 33)

            if (REAL_PRO_WEIGHTS_DIR / "colornet_pro_lut_s1_4ch.fp16.onnx").exists():
                r1 = client.post(
                    "/api/auto-color",
                    files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
                    data={"style": "1"},
                )
                assert r1.status_code == 200
                d1 = r1.json()
                assert d1["engine"] == "colornet_pro"
                assert d1["style"] == 1
                assert d1["aiLutDataUrl"] != d0["aiLutDataUrl"]

            # 6. /api/analyze/portrait runs ParseMatte-Pro + RetouchNet-Pro and preserves exact 15 masks
            rp = client.post(
                "/api/analyze/portrait",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rp.status_code == 200, rp.text
            dp = rp.json()
            assert len(dp["masks"]) == 15
            for key in (
                "person",
                "skin",
                "faceSkin",
                "bodySkin",
                "hair",
                "clothes",
                "background",
                "eyes",
                "lips",
                "teeth",
                "eyebrows",
                "undereye",
                "nasolabial",
                "forehead",
                "neck",
            ):
                assert key in dp["masks"]
            assert dp["deltas"]["neutralGrayDelta"].startswith("/api/cache/")
            assert dp["deltas"]["blemishDelta"].startswith("/api/cache/")
            assert dp["deltas"]["wrinkleDelta"].startswith("/api/cache/")

            # Fetch generated neutralGrayDelta and verify corner background pixel stays neutral (~128)
            ng_res = client.get(dp["deltas"]["neutralGrayDelta"])
            assert ng_res.status_code == 200
            ng_arr = np.array(Image.open(io.BytesIO(ng_res.content)))
            assert ng_arr.ndim in (2, 3)
            corner = ng_arr[0, 0]
            assert np.all(np.abs(np.asarray(corner, dtype=np.int32) - 128) <= 2)

            # 7. /api/matting runs through ParseMatte-Pro directly
            rm = client.post(
                "/api/matting",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rm.status_code == 200, rm.text
            dm = rm.json()
            assert dm["alphaMatteUrl"].startswith("/api/cache/")
            assert dm["decontaminatedFgUrl"].startswith("/api/cache/")
            alpha_res = client.get(dm["alphaMatteUrl"])
            assert alpha_res.status_code == 200
    finally:
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 4. /free Login-Free Single-Photo Trial Auth, Isolation & Unlimited Quota
# ---------------------------------------------------------------------------


def _setup_account_mode_env(tmp_path, monkeypatch) -> None:
    db_file = tmp_path / "data" / "ceivi.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CEIVI_AUTH_MODE", "account")
    monkeypatch.setenv("CEIVI_SESSION_SECRET", "unit-test-secret-for-free-trial-0123456789")
    monkeypatch.setenv("CEIVI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CEIVI_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_ENABLED", "1")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_DAILY_LIMIT", "0")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_RATE_PER_MIN", "30")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_MAX_UPLOAD_MB", "20")
    monkeypatch.setattr(cache_store, "cache_dir", tmp_path / "cache")
    cache_store.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_store._memory.clear()
    free_trial_guard.reset()
    db.close()
    db.configure(f"sqlite:///{db_file}")


def test_free_trial_guest_flow_isolation_and_unlimited_quota(tmp_path, monkeypatch):
    _reset_pro_manager()
    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "0")
    _setup_account_mode_env(tmp_path, monkeypatch)

    try:
        client_a = TestClient(app)
        client_b = TestClient(app)
        ip_headers = {"CF-Connecting-IP": "203.0.113.42"}

        # 1. Public status endpoint reports unlimited free trial
        st = client_a.get("/api/free/status", headers=ip_headers)
        assert st.status_code == 200
        sd = st.json()
        assert sd["enabled"] is True
        assert sd["unlimited"] is True

        # 2. Mint two independent guest sessions from the EXACT SAME IP (NAT / shared Wi-Fi)
        s_a = client_a.post("/api/free/session", headers=ip_headers)
        assert s_a.status_code == 200
        assert FREE_GUEST_COOKIE in s_a.cookies
        da = s_a.json()
        assert da["unlimited"] is True
        assert da["dailyLimit"] == 0
        assert da["remaining"] is None

        s_b = client_b.post("/api/free/session", headers=ip_headers)
        assert s_b.status_code == 200
        db_meta = s_b.json()
        assert db_meta["ipTag"] == da["ipTag"]
        assert db_meta["guestId"] != da["guestId"]

        # 3. Guest is STRICTLY blocked (401) from account / project / admin endpoints
        for forbidden_path in ("/api/projects", "/api/auth/me", "/api/admin/users"):
            resp = client_a.get(forbidden_path, headers=ip_headers)
            assert resp.status_code == 401, f"Guest must be blocked from {forbidden_path}, got {resp.status_code}"

        # 4. Guest A can run auto-color & portrait analysis (sync + async job) and fetch OWN cache
        img_bytes = _make_sample_jpeg(240, 300, seed=11)
        ac = client_a.post(
            "/api/auto-color",
            files={"image": ("test.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert ac.status_code == 200, ac.text
        assert "exposure" in ac.json()

        pa = client_a.post(
            "/api/analyze/portrait",
            files={"image": ("test.jpg", img_bytes, "image/jpeg")},
            data={"deep_retouch": "true"},  # Must be ignored for guests
            headers=ip_headers,
        )
        assert pa.status_code == 200, pa.text
        pad = pa.json()
        assert len(pad["masks"]) == 15
        # Guest deep_retouch must NOT be applied
        assert pad.get("deepRetouch") is None
        assert "deepRetouchDelta" not in pad["deltas"]

        own_mask_url = pad["masks"]["person"]
        assert f"g_{da['ipTag']}_{da['guestId']}_" in own_mask_url
        assert client_a.get(own_mask_url, headers=ip_headers).status_code == 200

        # 5. Guest B (same IP, different guestId) CANNOT read Guest A's cache artifacts -> 403!
        cross_guest = client_b.get(own_mask_url, headers=ip_headers)
        assert cross_guest.status_code == 403

        # 6. Guest A CANNOT read an account user's cache namespace -> 403!
        u_dir = cache_store.cache_dir / "u_victimuser_portrait_abc"
        u_dir.mkdir(parents=True, exist_ok=True)
        (u_dir / "mask_person.png").write_bytes(b"secret")
        assert client_a.get("/api/cache/u_victimuser_portrait_abc/mask_person.png", headers=ip_headers).status_code == 403

        # 7. Async job submission & job ownership isolation between Guest A and Guest B
        img_bytes_2 = _make_sample_jpeg(220, 280, seed=22)
        job_res = client_a.post(
            "/api/analyze/portrait/jobs",
            files={"image": ("test2.jpg", img_bytes_2, "image/jpeg")},
            headers=ip_headers,
        )
        assert job_res.status_code in (200, 202)
        job_id = job_res.json()["jobId"]
        assert client_a.get(f"/api/jobs/{job_id}", headers=ip_headers).status_code == 200
        assert client_b.get(f"/api/jobs/{job_id}", headers=ip_headers).status_code == 404

        # 8. Unlimited daily quota allows repeated photos without daily 429
        for idx in range(5):
            r = client_a.post(
                "/api/auto-color",
                files={"image": (f"p{idx}.jpg", _make_sample_jpeg(160, 200, seed=100 + idx), "image/jpeg")},
                headers=ip_headers,
            )
            assert r.status_code == 200

        # 9. Tampered guest cookie is rejected with 401
        bad_client = TestClient(app)
        bad_client.cookies.set(FREE_GUEST_COOKIE, "fake.tampered.token")
        assert bad_client.post(
            "/api/auto-color",
            files={"image": ("t.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        ).status_code == 401

        # 10. Burst rate limit guard & oversize upload guard still protect GPU
        monkeypatch.setenv("CEIVI_FREE_TRIAL_MAX_UPLOAD_MB", "2")
        big_payload = b"\xff\xd8" + b"\x00" * (2 * 1024 * 1024 + 64)
        oversize = client_a.post(
            "/api/auto-color",
            files={"image": ("huge.jpg", big_payload, "image/jpeg")},
            headers=ip_headers,
        )
        assert oversize.status_code == 413

        monkeypatch.setenv("CEIVI_FREE_TRIAL_MAX_UPLOAD_MB", "20")
        free_trial_guard.reset()
        monkeypatch.setenv("CEIVI_FREE_TRIAL_RATE_PER_MIN", "2")
        assert client_a.post(
            "/api/auto-color",
            files={"image": ("r1.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        ).status_code == 200
        assert client_a.post(
            "/api/auto-color",
            files={"image": ("r2.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        ).status_code == 200
        burst_blocked = client_a.post(
            "/api/auto-color",
            files={"image": ("r3.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert burst_blocked.status_code == 429

        # 11. Master kill switch CEIVI_FREE_TRIAL_ENABLED=0 disables /free cleanly
        monkeypatch.setenv("CEIVI_FREE_TRIAL_ENABLED", "0")
        assert client_a.post("/api/free/session", headers=ip_headers).status_code == 404
        assert client_a.post(
            "/api/auto-color",
            files={"image": ("off.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        ).status_code == 401
    finally:
        free_trial_guard.reset()
        db.close()
        _reset_pro_manager()


def test_dual_lut3d_encoding_and_scene_preset_ranking():
    # 1. Dual 1089x66 FG/BG 3D LUT strip encoding (forward-compatible with ColorNet-Pro-Max)
    size = 33
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    lut_fg = np.stack([np.clip(rr + 0.1, 0, 1), gg, bb], axis=0)
    lut_bg = np.stack([rr, gg, np.clip(bb + 0.1, 0, 1)], axis=0)

    dual_url = dual_lut3d_to_strip_png_data_url(lut_fg, lut_bg)
    assert dual_url.startswith("data:image/png;base64,")
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(dual_url.split(",", 1)[1]))))
    assert decoded.shape == (66, 1089, 3)
    np.testing.assert_array_equal(decoded[:33], lut3d_to_strip_rgb(lut_fg))
    np.testing.assert_array_equal(decoded[33:], lut3d_to_strip_rgb(lut_bg))

    # 2. Scene profile + built-in ranking differentiates forest vs night-neon and excludes overlapping portrait-* presets
    forest = np.full((128, 128, 3), (46, 118, 54), dtype=np.uint8)
    forest_prof = analyze_scene_profile(forest)
    assert forest_prof["greenFoliage"] > 0.5
    forest_ids = [r["id"] for r in rank_builtin_presets(forest_prof, top_k=2)]
    assert len(forest_ids) == 2
    assert all(not pid.startswith("portrait-") for pid in forest_ids)
    assert any(pid in forest_ids for pid in ("mood-darkforest", "film-fuji400h"))

    night = np.full((128, 128, 3), (18, 24, 52), dtype=np.uint8)
    night[10:28, 10:36] = (230, 45, 195)  # neon sign accent
    night_prof = analyze_scene_profile(night)
    assert night_prof["isLowLight"] is True
    night_ids = [r["id"] for r in rank_builtin_presets(night_prof, top_k=2)]
    assert len(night_ids) == 2
    assert all(not pid.startswith("portrait-") for pid in night_ids)
    assert any(pid in night_ids for pid in ("film-cinestill800t", "mood-bluehour"))

    # 3. Bright-skin highlight/vibrance/contrast guardrail protects sunlit portraits without throttling dark photos
    from app.algorithms.color_ai import _guard_colornet_pro_sliders

    bright_face = np.full((128, 128, 3), (235, 225, 180), dtype=np.uint8)
    bright_face[24:104, 24:104] = (212, 174, 158)  # bright soft-lit skin (L* ~ 74, IQR ~ 0)
    raw_bright = {
        "exposure": 0.85,
        "contrast": -11.5,
        "highlights": -42.0,
        "whites": -18.0,
        "vibrance": -12.0,
    }
    guarded = _guard_colornet_pro_sliders(dict(raw_bright), bright_face, None, dual_lut=False)
    assert guarded["exposure"] < 0.35
    assert guarded["highlights"] >= -28.0
    assert guarded["whites"] >= -10.0
    assert guarded["vibrance"] >= -3.5
    assert guarded["contrast"] >= -4.0

    dark_face = np.full((128, 128, 3), (38, 42, 48), dtype=np.uint8)
    dark_face[24:104, 24:104] = (115, 86, 74)  # genuinely dark skin (L* ~ 40)
    raw_dark = {"exposure": 0.75, "contrast": 5.0, "highlights": -10.0, "whites": 8.0, "vibrance": 4.0}
    guarded_dark = _guard_colornet_pro_sliders(dict(raw_dark), dark_face, None, dual_lut=False)
    assert guarded_dark["exposure"] == 0.75


def test_recommend_presets_endpoint_guest_and_rule_or_pro(tmp_path, monkeypatch):
    _reset_pro_manager()
    _setup_account_mode_env(tmp_path, monkeypatch)
    if (REAL_PRO_WEIGHTS_DIR / "colornet_pro_lut_4ch.fp16.onnx").exists():
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(REAL_PRO_WEIGHTS_DIR))
        monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")
    else:
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(tmp_path / "no_weights"))

    try:
        client = TestClient(app)
        ip_headers = {"CF-Connecting-IP": "198.51.100.88"}
        assert client.post("/api/free/session", headers=ip_headers).status_code == 200

        img_bytes = _make_sample_jpeg(256, 320, seed=42)
        resp = client.post(
            "/api/recommend-presets",
            files={"image": ("portrait.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["sceneSummary"]
        assert len(data["customPresets"]) >= 2
        assert len(data["builtinRecommendations"]) == 2
        assert all(not r["id"].startswith("portrait-") for r in data["builtinRecommendations"])
        first = data["customPresets"][0]
        assert first["badge"] == "最佳"
        assert "exposure" in first["color"]
        # Pure AI color grading: no hidden destructive smooth or whiten injected before PASS4
        assert first["beauty"] == {}
        if data["engine"] == "colornet_pro":
            assert first["aiLutDataUrl"].startswith("data:image/png;base64,")
            lut_img = Image.open(io.BytesIO(base64.b64decode(first["aiLutDataUrl"].split(",", 1)[1])))
            assert lut_img.size in ((1089, 33), (1089, 66))

        # Second call hits cache cleanly
        resp2 = client.post(
            "/api/recommend-presets",
            files={"image": ("portrait.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert resp2.status_code == 200
        assert resp2.json()["photoHash"] == data["photoHash"]
    finally:
        free_trial_guard.reset()
        db.close()
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 5. Pro-Max (P1 Multi-Style Dual LUT + P2 Parse-Small-512 + P3 RetouchNet-768)
# ---------------------------------------------------------------------------

REAL_PROMAX_WEIGHTS_DIR = Path("/tmp/ceivi_promax_weights")


def test_promax_cuda_mem_pattern_and_native_glasses_postprocess(monkeypatch):
    from app.algorithms.parsematte_pro import postprocess_parse_promax_np
    from core.device import create_ort_session_options

    monkeypatch.delenv("CEIVI_ORT_MEM_PATTERN", raising=False)
    opts_default = create_ort_session_options(is_cuda=True)
    assert opts_default.enable_mem_pattern is False

    monkeypatch.setenv("CEIVI_ORT_MEM_PATTERN", "1")
    opts_enabled = create_ort_session_options(is_cuda=True)
    assert opts_enabled.enable_mem_pattern is True

    # Native 2-channel [frame, lens] glasses postprocess (Phase P2 Parse-Pro-Max, no alpha head)
    h, w = 96, 96
    rgb01 = np.full((h, w, 3), 0.70, dtype=np.float32)
    probs = np.zeros((11, h, w), dtype=np.float32)
    probs[0] = 1.0
    probs[0, 20:76, 20:76] = 0.0
    probs[1, 20:76, 20:76] = 1.0  # faceSkin

    glasses = np.zeros((2, h, w), dtype=np.float32)
    glasses[0, 35:39, 30:66] = 1.0  # native frame -> 0% smooth
    glasses[1, 39:52, 32:64] = 1.0  # native lens -> 50% smooth

    person_safe, m_frame, m_lens, skin_w = postprocess_parse_promax_np(rgb01, probs, glasses, erode_px=5)
    assert float(person_safe[48, 48]) == pytest.approx(1.0, abs=1e-3)
    assert float(person_safe[5, 5]) == pytest.approx(0.0, abs=1e-3)
    assert float(m_frame[37, 48]) == pytest.approx(1.0, abs=1e-4)
    assert float(m_lens[45, 48]) == pytest.approx(1.0, abs=1e-4)
    assert float(skin_w[37, 48]) < 0.05  # frame completely protected
    assert float(skin_w[45, 48]) == pytest.approx(0.5, abs=0.05)  # lens 50% damped
    assert float(skin_w[62, 48]) == pytest.approx(1.0, abs=0.05)  # bare cheek 100% editable


@pytest.mark.skipif(
    not (REAL_PROMAX_WEIGHTS_DIR / "colornet_promax_multistyle_4ch.fp16.onnx").exists()
    or not (REAL_PROMAX_WEIGHTS_DIR / "parse_promax_small_512.fp16.onnx").exists()
    or not (REAL_PROMAX_WEIGHTS_DIR / "retouchnet_promax_768.fp16.onnx").exists(),
    reason="Real trained Pro-Max FP16 ONNX weights not staged in /tmp/ceivi_promax_weights",
)
def test_real_promax_onnx_end_to_end_pipeline(tmp_path, monkeypatch):
    from core.pro_models import default_color_style

    _reset_pro_manager()
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(REAL_PROMAX_WEIGHTS_DIR))
    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    monkeypatch.delenv("CEIVI_PRO_COLOR_STYLE", raising=False)
    monkeypatch.setattr(cache_store, "cache_dir", tmp_path / "cache")
    cache_store.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_store._memory.clear()

    photo_bytes = (
        REAL_PORTRAIT_PHOTO.read_bytes() if REAL_PORTRAIT_PHOTO.exists() else _make_sample_jpeg(1280, 1600)
    )

    try:
        # 1. Verify all 3 Pro-Max weights pass SHA-256 and activate automatically
        assert pro_model_manager.is_colornet_multistyle_active() is True
        assert default_color_style() == 3
        assert pro_model_manager.available_color_styles() == [3, 4, 0]
        assert pro_model_manager.is_active("colornet_pro", style=3)
        assert pro_model_manager.is_active("colornet_pro", style=4)
        assert pro_model_manager.is_active("colornet_pro", style=0)
        assert pro_model_manager.is_active("parsematte_pro")
        assert pro_model_manager.is_active("retouchnet_pro")
        # Parse-Pro-Max has NO alpha head -> matting MUST delegate to dedicated 1024px engine
        assert pro_model_manager.is_matting_active() is False

        with TestClient(app) as client:
            # 2. /api/health reports Pro-Max engines & metadata accurately
            h = client.get("/api/health")
            assert h.status_code == 200
            hd = h.json()
            assert hd["active_engines"]["color"] == "colornet_promax"
            assert hd["active_engines"]["parsing"] == "parse_promax"
            assert hd["active_engines"]["retouch"] == "retouchnet_promax"
            assert hd["active_engines"]["matting"] == model_manager.device_info.matting_engine
            assert hd["pro_models"]["colornet_pro"]["multistyle"] is True
            assert hd["pro_models"]["colornet_pro"]["dualLut"] is True
            assert hd["pro_models"]["colornet_pro"]["defaultStyle"] == 3
            assert hd["pro_models"]["colornet_pro"]["availableStyles"] == [3, 4, 0]
            assert hd["pro_models"]["parsematte_pro"]["hasAlpha"] is False
            assert hd["pro_models"]["parsematte_pro"]["mattingActive"] is False
            assert hd["pro_models"]["parsematte_pro"]["nativeGlasses2ch"] is True
            assert hd["pro_models"]["retouchnet_pro"]["inputSize"] == 768

            # 3. /api/auto-color defaults to Style 3 (AI 清透) and serves 3, 4, 0 via ONE shared session
            r3 = client.post(
                "/api/auto-color",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert r3.status_code == 200, r3.text
            d3 = r3.json()
            assert d3["engine"] == "colornet_promax"
            assert d3["style"] == 3
            assert d3["dualLut"] is True
            lut3 = Image.open(io.BytesIO(base64.b64decode(d3["aiLutDataUrl"].split(",", 1)[1])))
            assert lut3.size == (1089, 66)

            r4 = client.post(
                "/api/auto-color",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
                data={"style": "4"},
            )
            assert r4.status_code == 200, r4.text
            d4 = r4.json()
            assert d4["engine"] == "colornet_promax"
            assert d4["style"] == 4
            assert d4["dualLut"] is True
            assert d4["aiLutDataUrl"] != d3["aiLutDataUrl"]

            # Confirm strictly ONE shared ColorNet-Pro-Max session was loaded
            colornet_keys = [k for k in pro_model_manager._sessions if k.startswith("colornet_pro")]
            assert colornet_keys == ["colornet_pro:multistyle"]

            # 4. /api/recommend-presets returns all 3 Pro-Max dual-LUT looks (AI 清透 / AI 胶片 / AI 通透)
            rr = client.post(
                "/api/recommend-presets",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rr.status_code == 200, rr.text
            dr = rr.json()
            assert dr["engine"] == "colornet_promax"
            assert len(dr["customPresets"]) == 3
            assert {p["style"] for p in dr["customPresets"]} == {3, 4, 0}
            assert {p["name"] for p in dr["customPresets"]} == {"AI 清透", "AI 胶片", "AI 通透"}
            for p in dr["customPresets"]:
                assert p["dualLut"] is True
                assert p["beauty"] == {}
                lut_im = Image.open(io.BytesIO(base64.b64decode(p["aiLutDataUrl"].split(",", 1)[1])))
                assert lut_im.size == (1089, 66)

            # 5. /api/analyze/portrait runs Parse-Pro-Max 512px + RetouchNet-Pro-Max 768px (with high-res crop)
            rp = client.post(
                "/api/analyze/portrait",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rp.status_code == 200, rp.text
            dp = rp.json()
            assert len(dp["masks"]) == 15
            assert dp["deltas"]["neutralGrayDelta"].startswith("/api/cache/")
            assert dp["deltas"]["blemishDelta"].startswith("/api/cache/")
            assert dp["deltas"]["wrinkleDelta"].startswith("/api/cache/")
            ng_res = client.get(dp["deltas"]["neutralGrayDelta"])
            assert ng_res.status_code == 200
            ng_arr = np.array(Image.open(io.BytesIO(ng_res.content)))
            assert np.all(np.abs(np.asarray(ng_arr[0, 0], dtype=np.int32) - 128) <= 2)
    finally:
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 6. Commercial v4 (ColorNet-Pro-Max v4 5-Style 3-Zone + RetouchNet-Commercial 768px)
# ---------------------------------------------------------------------------

REAL_PROMAX_V4_WEIGHTS_DIR = Path("/tmp/ceivi_promax_v4_weights")


def test_tri_lut3d_encoding_and_parsematte_zones_contract():
    from app.algorithms.color_ai import tri_lut3d_to_strip_png_data_url

    size = 33
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    lut_skin = np.stack([np.clip(rr + 0.12, 0, 1), gg, bb], axis=0)
    lut_cloth = np.stack([rr, np.clip(gg + 0.12, 0, 1), bb], axis=0)
    lut_bg = np.stack([rr, gg, np.clip(bb + 0.12, 0, 1)], axis=0)

    tri_url = tri_lut3d_to_strip_png_data_url(lut_skin, lut_cloth, lut_bg)
    assert tri_url.startswith("data:image/png;base64,")
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(tri_url.split(",", 1)[1]))))
    assert decoded.shape == (99, 1089, 3)
    np.testing.assert_array_equal(decoded[:33], lut3d_to_strip_rgb(lut_skin))
    np.testing.assert_array_equal(decoded[33:66], lut3d_to_strip_rgb(lut_cloth))
    np.testing.assert_array_equal(decoded[66:], lut3d_to_strip_rgb(lut_bg))

    # ColorNet v4 highlight/white-clothing headroom guard: protects bright scenes without harming filmic vibrance/clarity or dark photos
    from app.algorithms.color_ai import _guard_colornet_v4_highlights

    white_sweater = np.full((128, 128, 3), (235, 232, 226), dtype=np.uint8)
    white_sweater[16:64, 36:92] = (218, 184, 168)  # bright sunlit face + white clothing
    raw_v4 = {
        "temp": -30.0,
        "tint": -18.0,
        "exposure": 0.55,
        "contrast": 16.0,
        "highlights": 5.0,
        "shadows": -12.0,
        "whites": 29.5,
        "blacks": 20.0,
        "vibrance": -12.0,
        "clarity": 5.2,
    }
    guarded_hi = _guard_colornet_v4_highlights(dict(raw_v4), white_sweater, None)
    assert guarded_hi["exposure"] <= 0.30
    assert guarded_hi["whites"] <= 4.0
    assert guarded_hi["highlights"] <= 0.0
    # Filmic learned vibrance, clarity, temp, tint, contrast, shadows remain untouched!
    assert guarded_hi["vibrance"] == -12.0
    assert guarded_hi["clarity"] == 5.2
    assert guarded_hi["temp"] == -30.0
    assert guarded_hi["contrast"] == 16.0

    dark_scene = np.full((128, 128, 3), (42, 46, 54), dtype=np.uint8)
    dark_scene[24:88, 32:96] = (108, 82, 70)
    raw_dark = {
        "exposure": 0.72,
        "highlights": 4.0,
        "whites": 26.0,
        "vibrance": -9.0,
        "clarity": 4.5,
    }
    guarded_lo = _guard_colornet_v4_highlights(dict(raw_dark), dark_scene, None)
    assert guarded_lo["exposure"] == 0.72
    assert guarded_lo["whites"] == 26.0
    assert guarded_lo["highlights"] == 4.0


@pytest.mark.skipif(
    not (REAL_PROMAX_V4_WEIGHTS_DIR / "colornet_promax_v4_multistyle_3zone.fp16.onnx").exists()
    or not (REAL_PROMAX_V4_WEIGHTS_DIR / "parse_promax_small_512.fp16.onnx").exists()
    or not (REAL_PROMAX_V4_WEIGHTS_DIR / "retouchnet_commercial_768.fp16.onnx").exists(),
    reason="Real trained v4/commercial FP16 ONNX weights not staged in /tmp/ceivi_promax_v4_weights",
)
def test_real_promax_v4_and_commercial_end_to_end_pipeline(tmp_path, monkeypatch):
    from app.algorithms.color_ai import compute_auto_color_pro
    from app.algorithms.parsematte_pro import run_parsematte_zones
    from core.pro_models import default_color_style

    _reset_pro_manager()
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(REAL_PROMAX_V4_WEIGHTS_DIR))
    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    monkeypatch.delenv("CEIVI_PRO_COLOR_STYLE", raising=False)
    monkeypatch.setattr(cache_store, "cache_dir", tmp_path / "cache")
    cache_store.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_store._memory.clear()

    photo_bytes = (
        REAL_PORTRAIT_PHOTO.read_bytes() if REAL_PORTRAIT_PHOTO.exists() else _make_sample_jpeg(1024, 1280)
    )

    try:
        # 1. Verify all 3 v4/commercial weights pass SHA-256 and activate automatically
        assert pro_model_manager.is_colornet_multistyle_active() is True
        assert default_color_style() == 0
        assert pro_model_manager.available_color_styles() == [0, 1, 2, 3, 4]
        assert pro_model_manager.colornet_lut_zones() == 3
        assert pro_model_manager.active_variant_engine_name("colornet_pro") == "colornet_promax_v4"
        assert pro_model_manager.active_variant_engine_name("parsematte_pro") == "parse_promax"
        assert pro_model_manager.active_variant_engine_name("retouchnet_pro") == "retouchnet_commercial"
        assert pro_model_manager.is_matting_active() is False

        # 2. Verify Parse-Pro-Max 3-zone [skin, cloth, bg] partition of unity + ColorNet v4 with zones_mask
        rgb_np = np.array(Image.open(io.BytesIO(photo_bytes)).convert("RGB"))
        zones = run_parsematte_zones(rgb_np)
        assert zones.shape == (3, rgb_np.shape[0], rgb_np.shape[1])
        np.testing.assert_allclose(zones.sum(axis=0), 1.0, atol=1e-4)
        res_z = compute_auto_color_pro(rgb_np, zones_mask=zones, style=0)
        assert res_z["engine"] == "colornet_promax_v4"
        assert res_z["lutZones"] == 3
        assert res_z["dualLut"] is False
        lut_z = Image.open(io.BytesIO(base64.b64decode(res_z["aiLutDataUrl"].split(",", 1)[1])))
        assert lut_z.size == (1089, 99)

        with TestClient(app) as client:
            # 3. /api/health reports v4 + commercial engines & metadata
            h = client.get("/api/health")
            assert h.status_code == 200
            hd = h.json()
            assert hd["active_engines"]["color"] == "colornet_promax_v4"
            assert hd["active_engines"]["parsing"] == "parse_promax"
            assert hd["active_engines"]["retouch"] == "retouchnet_commercial"
            assert hd["pro_models"]["colornet_pro"]["multistyle"] is True
            assert hd["pro_models"]["colornet_pro"]["lutZones"] == 3
            assert hd["pro_models"]["colornet_pro"]["defaultStyle"] == 0
            assert hd["pro_models"]["colornet_pro"]["availableStyles"] == [0, 1, 2, 3, 4]
            assert hd["pro_models"]["retouchnet_pro"]["inputSize"] == 768
            assert hd["pro_models"]["retouchnet_pro"]["outputMode"] == "clean_delta"

            # 4. /api/auto-color defaults to Style 0 (AI 清透 3-zone) and serves all 5 styles via ONE session
            r0 = client.post(
                "/api/auto-color",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert r0.status_code == 200, r0.text
            d0 = r0.json()
            assert d0["engine"] == "colornet_promax_v4"
            assert d0["style"] == 0
            assert d0["lutZones"] == 3
            assert d0["dualLut"] is False
            lut0 = Image.open(io.BytesIO(base64.b64decode(d0["aiLutDataUrl"].split(",", 1)[1])))
            assert lut0.size == (1089, 99)

            r1 = client.post(
                "/api/auto-color",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
                data={"style": "1"},
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["engine"] == "colornet_promax_v4"
            assert d1["style"] == 1
            assert d1["lutZones"] == 3
            assert d1["aiLutDataUrl"] != d0["aiLutDataUrl"]

            colornet_keys = [k for k in pro_model_manager._sessions if k.startswith("colornet_pro")]
            assert colornet_keys == ["colornet_pro:multistyle"]

            # 5. /api/recommend-presets returns all 5 ColorNet-Pro-Max v4 3-zone styles in ONE forward pass
            rr = client.post(
                "/api/recommend-presets",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rr.status_code == 200, rr.text
            dr = rr.json()
            assert dr["engine"] == "colornet_promax_v4"
            assert len(dr["customPresets"]) == 5
            assert {p["style"] for p in dr["customPresets"]} == {0, 1, 2, 3, 4}
            assert {p["name"] for p in dr["customPresets"]} == {
                "AI 清透",
                "AI 富士负片",
                "AI 奶油胶片",
                "AI 日系空气",
                "AI 影棚质感",
            }
            for p in dr["customPresets"]:
                assert p["lutZones"] == 3
                assert p["dualLut"] is False
                assert p["beauty"] == {}
                lut_im = Image.open(io.BytesIO(base64.b64decode(p["aiLutDataUrl"].split(",", 1)[1])))
                assert lut_im.size == (1089, 99)

            # 6. /api/analyze/portrait runs Parse-Pro-Max 512px + RetouchNet-Commercial 768px (2-output)
            rp = client.post(
                "/api/analyze/portrait",
                files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")},
            )
            assert rp.status_code == 200, rp.text
            dp = rp.json()
            assert len(dp["masks"]) == 15
            assert dp["deltas"]["neutralGrayDelta"].startswith("/api/cache/")
            assert dp["deltas"]["blemishDelta"].startswith("/api/cache/")
            assert dp["deltas"]["wrinkleDelta"].startswith("/api/cache/")

            # Background corners MUST remain bit-exact neutral (128) on neutralGrayDelta
            ng_res = client.get(dp["deltas"]["neutralGrayDelta"])
            assert ng_res.status_code == 200
            ng_arr = np.array(Image.open(io.BytesIO(ng_res.content)))
            assert np.all(np.abs(np.asarray(ng_arr[0, 0], dtype=np.int32) - 128) <= 2)
    finally:
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 7. ColorNet-Pro-Max v5 (3-Layer Distilled 256px Student + Optional 384px Teacher)
# ---------------------------------------------------------------------------
REAL_PROMAX_V5_WEIGHTS_DIR = Path("/home/antigravity/ceivi-training/v5_research/a100_archive")


def test_colornet_v5_registry_dynamic_feeds_and_unified_zones():
    from app.algorithms.color_ai import _build_colornet_feeds, _build_colornet_style_result
    from app.algorithms.parsematte_pro import run_parsematte_zones
    from core.pro_models import PRO_MODEL_SPECS, _COLORNET_MULTISTYLE_FILENAMES

    spec = PRO_MODEL_SPECS["colornet_pro"]
    assert spec["default_filename"] == "colornet_promax_v5_multistyle_3zone.fp16.onnx"
    assert _COLORNET_MULTISTYLE_FILENAMES[0] == "colornet_promax_v5_multistyle_3zone.fp16.onnx"
    assert _COLORNET_MULTISTYLE_FILENAMES[1] == "teacher1_base384_multistyle_3zone.fp16.onnx"
    assert spec["variants"]["colornet_promax_v5_multistyle_3zone.fp16.onnx"]["engine_name"] == "colornet_promax_v5"
    assert spec["variants"]["teacher1_base384_multistyle_3zone.fp16.onnx"]["input_size"] == 384

    # Dynamic resolution feed builder works for both 256px student and 384px teacher
    class _FakeIn:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _FakeSess:
        def __init__(self, sz):
            self._ins = [
                _FakeIn("image", [1, 3, sz, sz]),
                _FakeIn("zones", [1, 3, sz, sz]),
                _FakeIn("has_mask", [1, 1]),
            ]

        def get_inputs(self):
            return self._ins

    rgb = np.full((480, 640, 3), 140, dtype=np.uint8)
    zones = np.zeros((3, 64, 64), dtype=np.float32)
    zones[0, 10:40, 10:40] = 1.0
    zones[2] = 1.0 - zones[0]

    for sz in (256, 384):
        small, feeds = _build_colornet_feeds(_FakeSess(sz), rgb, None, zones_mask=zones)
        assert small.shape == (sz, sz, 3)
        assert feeds["image"].shape == (1, 3, sz, sz)
        assert feeds["zones"].shape == (1, 3, sz, sz)
        assert float(feeds["has_mask"][0, 0]) == 1.0

    # V5 & v4 3-zone ONNX models output [clarity, vibrance] at indices [8, 9]:
    # V5 locks clarity (idx 8) to 0.0 while preserving native calibrated vibrance (idx 9, e.g. -19.3 for Fuji CC)
    raw_sl = np.array([-6.0, 2.0, 0.25, -4.0, -8.0, 3.0, 6.0, 2.0, 4.0, -19.3], dtype=np.float32)
    id_lut = np.zeros((3, 33, 33, 33), dtype=np.float32)
    rule = {"sceneLabel": "人像光线均衡", "clarity": 5.0, "vibrance": 0.0}
    bright_rgb = np.full((256, 256, 3), 235, dtype=np.uint8)
    v5_s1 = _build_colornet_style_result(
        raw_sl,
        small_rgb=bright_rgb,
        person_mask=None,
        rule_params=rule,
        style_id=1,
        lut_fg=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
        engine_name="colornet_promax_v5",
    )
    assert v5_s1["engine"] == "colornet_promax_v5"
    assert v5_s1["clarity"] == 0.0
    assert v5_s1["vibrance"] == -19.3
    assert v5_s1["whites"] == 6.0
    assert v5_s1["lutZones"] == 3

    # V4 3-zone also reads clarity at idx 8 and vibrance at idx 9 (not swapped!)
    v4_res = _build_colornet_style_result(
        np.array([-10.0, 1.0, 0.10, -2.0, -4.0, 0.0, 2.0, 4.0, 2.0, -7.8], dtype=np.float32),
        small_rgb=np.full((256, 256, 3), 120, dtype=np.uint8),
        person_mask=None,
        rule_params=rule,
        style_id=0,
        lut_fg=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
        engine_name="colornet_promax_v4",
    )
    assert v4_res["clarity"] == 2.0
    assert v4_res["vibrance"] == -7.8

    # V5 Slot 4 (`AI 影棚质感`) receives highlight-safe sculptural studio separation vs Slot 0
    v5_s0 = _build_colornet_style_result(
        np.array([-16.4, 5.2, 0.19, -5.6, -5.0, -2.1, -1.7, 7.4, 0.0, 0.9], dtype=np.float32),
        small_rgb=bright_rgb,
        person_mask=None,
        rule_params=rule,
        style_id=0,
        lut_fg=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
        engine_name="colornet_promax_v5",
    )
    v5_s4 = _build_colornet_style_result(
        np.array([-16.4, 4.7, 0.19, -8.5, -1.7, -1.7, -1.0, 6.8, 0.0, -2.1], dtype=np.float32),
        small_rgb=bright_rgb,
        person_mask=None,
        rule_params=rule,
        style_id=4,
        lut_fg=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
        engine_name="colornet_promax_v5",
    )
    assert v5_s4["clarity"] == 0.0
    assert v5_s4["whites"] <= -3.0
    assert v5_s4["contrast"] >= v5_s0["contrast"] + 10.0
    assert v5_s4["shadows"] <= v5_s0["shadows"] - 10.0
    assert v5_s4["blacks"] <= v5_s0["blacks"] - 10.0
    assert v5_s4["vibrance"] < v5_s0["vibrance"]

    # Unified run_parsematte_zones puts lips/eyes into skin zone (not cloth!)
    fake_parsed = {
        "bg": np.zeros((16, 16), dtype=np.float32),
        "person": np.ones((16, 16), dtype=np.float32),
        "alpha": np.ones((16, 16), dtype=np.float32),
        "faceSkinRaw": np.zeros((16, 16), dtype=np.float32),
        "faceSkin": np.zeros((16, 16), dtype=np.float32),
        "bodySkin": np.zeros((16, 16), dtype=np.float32),
        "neck": np.zeros((16, 16), dtype=np.float32),
        "eyes": np.zeros((16, 16), dtype=np.float32),
        "eyebrows": np.zeros((16, 16), dtype=np.float32),
        "lips": np.zeros((16, 16), dtype=np.float32),
        "teeth": np.zeros((16, 16), dtype=np.float32),
    }
    fake_parsed["lips"][4:8, 4:8] = 1.0
    fake_parsed["eyes"][1:3, 2:6] = 1.0
    fake_parsed["bg"][12:, :] = 1.0
    fake_parsed["person"][12:, :] = 0.0
    from app.algorithms import parsematte_pro as pm_mod

    orig_full = pm_mod.run_parsematte_full
    try:
        pm_mod.run_parsematte_full = lambda rgb_in, session=None: fake_parsed
        z3 = run_parsematte_zones(np.zeros((16, 16, 3), dtype=np.uint8))
        assert z3.shape == (3, 16, 16)
        assert float(z3[0, 5, 5]) > 0.99 and float(z3[1, 5, 5]) < 0.01  # lips in skin, NOT cloth
        assert float(z3[0, 2, 3]) > 0.99 and float(z3[1, 2, 3]) < 0.01  # eyes in skin, NOT cloth
        assert float(z3[2, 14, 0]) > 0.99  # bg
    finally:
        pm_mod.run_parsematte_full = orig_full


def test_retouchnet_body_neutral_gray_no_arm_banding():
    """Body neutral-gray helper must not bleed dark hair or white dress into a sunlit arm."""
    from app.algorithms.retouchnet_pro import _compute_body_neutral_gray, encode_neutral_gray_u8

    h, w = 256, 256
    luma = np.full((h, w), 0.08, dtype=np.float32)  # dark hair on left
    luma[:, 160:] = 0.94  # bright white dress on right
    skin_valid = np.zeros((h, w), dtype=np.float32)
    # Cylindrical sunlit arm from x=80..160 (shaded left 0.45 -> sunlit right 0.92)
    arm_grad = np.linspace(0.45, 0.92, 80, dtype=np.float32)[None, :]
    luma[32:224, 80:160] = arm_grad
    skin_valid[32:224, 80:160] = 1.0

    g_body = _compute_body_neutral_gray(luma, skin_valid)
    u8_arm = encode_neutral_gray_u8(g_body)[32:224, 80:160]

    # Must stay tightly bounded (no 62..194 black/white split) and halo-free at hair/dress borders
    assert int(u8_arm.min()) >= 112
    assert int(u8_arm.max()) <= 144
    assert abs(float(np.mean(u8_arm[:, :3])) - 128.0) <= 3.0
    assert abs(float(np.mean(u8_arm[:, -3:])) - 128.0) <= 3.0


@pytest.mark.skipif(
    not (REAL_PROMAX_V5_WEIGHTS_DIR / "colornet_promax_v5_multistyle_3zone.fp16.onnx").exists(),
    reason="Real trained v5 FP16 ONNX weight not staged locally",
)
def test_real_promax_v5_end_to_end_pipeline(tmp_path, monkeypatch):
    """End-to-end API verification with real 70MB ColorNet-Pro-Max v5 5-in-1 3-zone FP16 ONNX."""
    import app.main as main_mod
    from core.pro_models import pro_model_manager

    stage_dir = tmp_path / "pro_v5"
    stage_dir.mkdir()
    (stage_dir / "colornet_promax_v5_multistyle_3zone.fp16.onnx").symlink_to(
        REAL_PROMAX_V5_WEIGHTS_DIR / "colornet_promax_v5_multistyle_3zone.fp16.onnx"
    )

    monkeypatch.setenv("CEIVI_USE_PRO_MODELS", "auto")
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(stage_dir))
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    _reset_pro_manager()

    try:
        assert pro_model_manager.is_active("colornet_pro", style=0)
        assert pro_model_manager.active_variant_engine_name("colornet_pro") == "colornet_promax_v5"
        assert pro_model_manager.colornet_lut_zones() == 3

        photo_bytes = _make_sample_jpeg(320, 400, seed=7)
        with TestClient(main_mod.app) as client:
            h = client.get("/api/health").json()
            assert h["active_engines"]["color"] == "colornet_promax_v5"
            assert h["pro_models"]["colornet_pro"]["lutZones"] == 3
            assert h["pro_models"]["colornet_pro"]["availableStyles"] == [0, 1, 2, 3, 4]

            r0 = client.post("/api/auto-color", files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")})
            assert r0.status_code == 200, r0.text
            d0 = r0.json()
            assert d0["engine"] == "colornet_promax_v5"
            assert d0["lutZones"] == 3
            assert d0["clarity"] == 0.0
            lut0 = Image.open(io.BytesIO(base64.b64decode(d0["aiLutDataUrl"].split(",", 1)[1])))
            assert lut0.size == (1089, 99)

            rr = client.post("/api/recommend-presets", files={"image": ("portrait.jpg", photo_bytes, "image/jpeg")})
            assert rr.status_code == 200, rr.text
            dr = rr.json()
            assert dr["engine"] == "colornet_promax_v5"
            assert len(dr["customPresets"]) == 5
            assert {p["style"] for p in dr["customPresets"]} == {0, 1, 2, 3, 4}
            for p in dr["customPresets"]:
                assert p["engine"] == "colornet_promax_v5"
                assert p["lutZones"] == 3
                assert p["color"]["clarity"] == 0.0
                assert "Pro-Max v5" in p["subtitle"]
    finally:
        _reset_pro_manager()



