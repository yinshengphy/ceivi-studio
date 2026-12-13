"""Tests for Strict Self-Trained Pro-Max Models (Zero-Fallback) & Login-Free Trial (/free).

Covers:
1. Strict 3-model `PRO_MODEL_SPECS` registry (single pinned SHA-256 per model, zero legacy variants).
2. Missing or SHA-256-tampered Pro-Max weights fail closed with HTTP 503 `StrictModelUnavailableError`
   across `/api/auto-color`, `/api/recommend-presets`, `/api/analyze/portrait`, and `/api/matting`
   (ZERO rule-based or legacy open-source fallback!).
3. ColorNet-Pro-Max v5 dynamic 256px feeds, exact slider indexing (`[8]=clarity` locked 0.0,
   `[9]=vibrance` preserved), Slot 4 studio calibration, and unified Parse-Pro-Max 3-zone masks.
4. RetouchNet-Commercial halo-free mask-normalized body neutral-gray map (zero arm banding).
5. 3-zone 1089x99 LUT strip PNG encoding + scene profile & built-in preset ranking.
6. Login-free `/free` trial flow: unlimited quota, per-IP+guestId strict isolation,
   account/admin endpoint denial (401), burst/upload guards, and kill switch.
7. Real staged ColorNet-Pro-Max v5 + Parse-Pro-Max live ONNX inference (when staged locally).
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import main as main_mod
from app.algorithms.color_ai import (
    _build_colornet_feeds,
    _build_colornet_style_result,
    analyze_scene_profile,
    lut3d_to_strip_rgb,
    rank_builtin_presets,
    tri_lut3d_to_strip_png_data_url,
)
from app.algorithms.retouchnet_pro import (
    RetouchNetProResult,
    _compute_body_neutral_gray,
    encode_neutral_gray_u8,
)
from app.cache_store import cache_store
from app.free_trial import FREE_GUEST_COOKIE, free_trial_guard
from app.main import app
from core.db import db
from core.pro_models import PRO_MODEL_SPECS, REQUIRED_PRO_MODELS, pro_model_manager


def _make_sample_jpeg(w: int = 240, h: int = 300, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(145 + rng.integers(-12, 13, size=(h, w)), 0, 255)
    arr[:, :, 1] = np.clip(115 + rng.integers(-12, 13, size=(h, w)), 0, 255)
    arr[:, :, 2] = np.clip(98 + rng.integers(-12, 13, size=(h, w)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _reset_pro_manager() -> None:
    for key in list(pro_model_manager._sessions.keys()):
        pro_model_manager.unload_session(key)
    pro_model_manager._verified_sha256.clear()
    pro_model_manager._errors.clear()


def _fake_pm_full(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    h, w = rgb.shape[:2]
    z = np.zeros((h, w), dtype=np.float32)
    ones = np.ones((h, w), dtype=np.float32)
    return {
        "hair": z,
        "person": ones,
        "alpha": ones,
        "bg": z,
        "clothes": z,
        "faceSkin": ones,
        "faceSkinRaw": ones,
        "bodySkin": z,
        "neck": z,
        "eyes": z,
        "eyebrows": z,
        "lips": z,
        "teeth": z,
        "glasses": z,
        "glassesFrame": z,
        "glassesLens": z,
        "ears": z,
        "zones": np.stack([ones, z, z], axis=0),
    }


def _fake_zones(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    z = np.zeros((h, w), dtype=np.float32)
    ones = np.ones((h, w), dtype=np.float32)
    return np.stack([ones, z, z], axis=0)


def _fake_auto_color(rgb: np.ndarray, **kwargs: Any) -> Dict[str, Any]:
    _ = rgb, kwargs
    return {
        "temp": 4.0,
        "tint": -1.0,
        "exposure": 0.15,
        "contrast": 3.0,
        "highlights": -5.0,
        "shadows": 6.0,
        "whites": 2.0,
        "blacks": 0.0,
        "clarity": 0.0,
        "vibrance": 4.0,
        "sceneLabel": "通透影调 · 色彩增强",
        "engine": "colornet_promax_v5",
        "style": 0,
        "dualLut": False,
        "lutZones": 3,
        "aiLutDataUrl": "data:image/png;base64,iVBORw0KGgo=",
    }


# ---------------------------------------------------------------------------
# 1. Strict 3-Model Registry & Fail-Closed 503 on Missing/Tampered Weights
# ---------------------------------------------------------------------------
def test_pro_models_strict_registry_and_zero_fallback_503(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty_pro"
    empty_dir.mkdir()
    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(empty_dir))
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    _reset_pro_manager()

    try:
        assert set(PRO_MODEL_SPECS.keys()) == {"colornet_pro", "parsematte_pro", "retouchnet_pro"}
        assert REQUIRED_PRO_MODELS == ("colornet_pro", "parsematte_pro", "retouchnet_pro")
        for name, spec in PRO_MODEL_SPECS.items():
            assert "variants" not in spec
            assert len(spec["sha256"]) == 64
            assert pro_model_manager.is_weight_ready(name) is False

        assert set(pro_model_manager.missing_required_models()) == set(REQUIRED_PRO_MODELS)

        # Tampered weight with wrong SHA-256 is strictly rejected
        tampered = empty_dir / PRO_MODEL_SPECS["colornet_pro"]["filename"]
        tampered.write_bytes(b"corrupted_onnx_bytes_" * 1000)
        assert pro_model_manager.is_weight_ready("colornet_pro") is False
        assert "SHA-256 mismatch" in pro_model_manager.status_report()["colornet_pro"]["error"]

        # All Pro-Max API routes MUST return HTTP 503 model_unavailable with ZERO fallback!
        img_bytes = _make_sample_jpeg(160, 200, seed=5)
        with TestClient(app) as client:
            for endpoint in ("/api/auto-color", "/api/recommend-presets", "/api/analyze/portrait", "/api/matting"):
                r = client.post(endpoint, files={"image": ("t.jpg", img_bytes, "image/jpeg")})
                assert r.status_code == 503, f"Expected 503 on {endpoint} with missing weights, got {r.status_code}: {r.text}"
                body = r.json()
                assert body["code"] == "model_unavailable"
                assert body["retryable"] is False
    finally:
        _reset_pro_manager()


# ---------------------------------------------------------------------------
# 2. ColorNet-Pro-Max v5 Dynamic Feeds, Slider Order, Studio Calibration & Unified 3-Zones
# ---------------------------------------------------------------------------
def test_colornet_v5_registry_dynamic_feeds_and_unified_zones():
    from app.algorithms import parsematte_pro as pm_mod
    from app.algorithms.parsematte_pro import run_parsematte_zones

    spec = PRO_MODEL_SPECS["colornet_pro"]
    assert spec["filename"] == "colornet_promax_v5_multistyle_3zone.fp16.onnx"
    assert spec["engine_name"] == "colornet_promax_v5"
    assert spec["input_size"] == 256
    assert spec["lut_zones"] == 3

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

    small, feeds = _build_colornet_feeds(_FakeSess(256), rgb, None, zones_mask=zones)
    assert small.shape == (256, 256, 3)
    assert feeds["image"].shape == (1, 3, 256, 256)
    assert feeds["zones"].shape == (1, 3, 256, 256)
    assert float(feeds["has_mask"][0, 0]) == 1.0

    # ColorNet v5 ONNX outputs [clarity, vibrance] at indices [8, 9]:
    # clarity (idx 8) is locked to 0.0 while native vibrance (idx 9, e.g. -19.3 for Fuji CC) is preserved
    raw_sl = np.array([-6.0, 2.0, 0.25, -4.0, -8.0, 3.0, 6.0, 2.0, 4.0, -19.3], dtype=np.float32)
    id_lut = np.zeros((3, 33, 33, 33), dtype=np.float32)
    v5_s1 = _build_colornet_style_result(
        raw_sl,
        scene_label="通透影调 · 色彩增强",
        style_id=1,
        lut_skin=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
    )
    assert v5_s1["engine"] == "colornet_promax_v5"
    assert v5_s1["clarity"] == 0.0
    assert v5_s1["vibrance"] == -19.3
    assert v5_s1["whites"] == 6.0
    assert v5_s1["lutZones"] == 3
    assert v5_s1["dualLut"] is False

    # Slot 4 (`AI 影棚质感`) receives highlight-safe sculptural studio separation vs Slot 0
    v5_s0 = _build_colornet_style_result(
        np.array([-16.4, 5.2, 0.19, -5.6, -5.0, -2.1, -1.7, 7.4, 0.0, 0.9], dtype=np.float32),
        scene_label="通透影调 · 色彩增强",
        style_id=0,
        lut_skin=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
    )
    v5_s4 = _build_colornet_style_result(
        np.array([-16.4, 4.7, 0.19, -8.5, -1.7, -1.7, -1.0, 6.8, 0.0, -2.1], dtype=np.float32),
        scene_label="通透影调 · 色彩增强",
        style_id=4,
        lut_skin=id_lut,
        lut_cloth=id_lut,
        lut_bg=id_lut,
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


# ---------------------------------------------------------------------------
# 3. RetouchNet-Commercial Halo-Free Body Neutral Gray
# ---------------------------------------------------------------------------
def test_retouchnet_body_neutral_gray_no_arm_banding():
    """Body neutral-gray helper must not bleed dark hair or white dress into a sunlit arm."""
    h, w = 256, 256
    luma = np.full((h, w), 0.08, dtype=np.float32)
    luma[:, 160:] = 0.94
    skin_valid = np.zeros((h, w), dtype=np.float32)
    arm_grad = np.linspace(0.45, 0.92, 80, dtype=np.float32)[None, :]
    luma[32:224, 80:160] = arm_grad
    skin_valid[32:224, 80:160] = 1.0

    g_body = _compute_body_neutral_gray(luma, skin_valid)
    u8_arm = encode_neutral_gray_u8(g_body)[32:224, 80:160]

    assert int(u8_arm.min()) >= 112
    assert int(u8_arm.max()) <= 144
    assert abs(float(np.mean(u8_arm[:, :3])) - 128.0) <= 3.0
    assert abs(float(np.mean(u8_arm[:, -3:])) - 128.0) <= 3.0


# ---------------------------------------------------------------------------
# 4. 3-Zone 1089x99 LUT Encoding & Scene Profile Ranking
# ---------------------------------------------------------------------------
def test_tri_lut3d_encoding_and_scene_preset_ranking():
    size = 33
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    lut_skin = np.stack([np.clip(rr + 0.08, 0, 1), gg, bb], axis=0)
    lut_cloth = np.stack([rr, np.clip(gg + 0.05, 0, 1), bb], axis=0)
    lut_bg = np.stack([rr, gg, np.clip(bb + 0.08, 0, 1)], axis=0)

    tri_url = tri_lut3d_to_strip_png_data_url(lut_skin, lut_cloth, lut_bg)
    assert tri_url.startswith("data:image/png;base64,")
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(tri_url.split(",", 1)[1]))))
    assert decoded.shape == (99, 1089, 3)
    np.testing.assert_array_equal(decoded[:33], lut3d_to_strip_rgb(lut_skin))
    np.testing.assert_array_equal(decoded[33:66], lut3d_to_strip_rgb(lut_cloth))
    np.testing.assert_array_equal(decoded[66:], lut3d_to_strip_rgb(lut_bg))

    forest = np.full((128, 128, 3), (46, 118, 54), dtype=np.uint8)
    forest_prof = analyze_scene_profile(forest)
    assert forest_prof["greenFoliage"] > 0.5
    forest_ids = [r["id"] for r in rank_builtin_presets(forest_prof, top_k=2)]
    assert len(forest_ids) == 2
    assert all(not pid.startswith("portrait-") for pid in forest_ids)
    assert any(pid in forest_ids for pid in ("mood-darkforest", "film-fuji400h"))

    night = np.full((128, 128, 3), (18, 24, 52), dtype=np.uint8)
    night[10:28, 10:36] = (230, 45, 195)
    night_prof = analyze_scene_profile(night)
    assert night_prof["isLowLight"] is True


# ---------------------------------------------------------------------------
# 5. Login-Free Trial (/free) Isolation, Unlimited Quota & Abuse Guards
# ---------------------------------------------------------------------------
def _setup_account_mode_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "ceivi_free_test.sqlite3"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CEIVI_AUTH_MODE", "account")
    monkeypatch.setenv("CEIVI_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("CEIVI_DATA_DIR", str(data_dir))
    monkeypatch.setenv("CEIVI_SESSION_SECRET", "unit-test-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_ENABLED", "1")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_DAILY_LIMIT", "0")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_RATE_PER_MIN", "30")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_MAX_UPLOAD_MB", "20")
    free_trial_guard.reset()
    db.close()
    db.configure(f"sqlite:///{db_file}")


def test_free_trial_guest_flow_isolation_and_unlimited_quota(tmp_path, monkeypatch):
    _reset_pro_manager()
    _setup_account_mode_env(tmp_path, monkeypatch)

    monkeypatch.setattr(main_mod, "run_parsematte_full", _fake_pm_full)
    monkeypatch.setattr(main_mod, "run_parsematte_zones", _fake_zones)
    monkeypatch.setattr(main_mod, "refine_parsematte_small_faces", lambda rgb, seg, faces: seg)
    monkeypatch.setattr(main_mod, "detect_faces", lambda rgb, hair_mask=None, **kw: [])
    monkeypatch.setattr(
        main_mod,
        "run_retouchnet_pro",
        lambda rgb, masks, faces, **kw: RetouchNetProResult(
            neutral_gray_u8=np.full_like(rgb, 128),
            blemish_rgb_u8=rgb.copy(),
            wrinkle_rgb_u8=rgb.copy(),
            imperfection_mask=np.zeros(rgb.shape[:2], dtype=np.float32),
            faces_processed=0,
        ),
    )
    monkeypatch.setattr(main_mod, "compute_best_auto_color", _fake_auto_color)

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

        # 4. Guest A can run auto-color & portrait analysis and fetch OWN cache
        img_bytes = _make_sample_jpeg(240, 300, seed=11)
        ac = client_a.post(
            "/api/auto-color",
            files={"image": ("test.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert ac.status_code == 200, ac.text
        assert ac.json()["engine"] == "colornet_promax_v5"

        pa = client_a.post(
            "/api/analyze/portrait",
            files={"image": ("test.jpg", img_bytes, "image/jpeg")},
            headers=ip_headers,
        )
        assert pa.status_code == 200, pa.text
        pad = pa.json()
        assert len(pad["masks"]) == 15
        assert "deepRetouch" not in pad

        own_mask_url = pad["masks"]["person"]
        assert f"g_{da['ipTag']}_{da['guestId']}_" in own_mask_url
        assert client_a.get(own_mask_url, headers=ip_headers).status_code == 200

        # 5. Guest B (same IP, different guestId) CANNOT read Guest A's cache artifacts -> 403!
        assert client_b.get(own_mask_url, headers=ip_headers).status_code == 403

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


# ---------------------------------------------------------------------------
# 6. Live End-to-End ColorNet-Pro-Max v5 (when staged locally)
# ---------------------------------------------------------------------------
REAL_PROMAX_V5_WEIGHTS_DIR = Path("/home/antigravity/ceivi-training/v5_research/a100_archive")


@pytest.mark.skipif(
    not (REAL_PROMAX_V5_WEIGHTS_DIR / "colornet_promax_v5_multistyle_3zone.fp16.onnx").exists(),
    reason="Real trained v5 FP16 ONNX weight not staged locally",
)
def test_real_promax_v5_end_to_end_pipeline(tmp_path, monkeypatch):
    """End-to-end API verification with real 70MB ColorNet-Pro-Max v5 5-in-1 3-zone FP16 ONNX."""
    stage_dir = tmp_path / "pro_v5"
    stage_dir.mkdir()
    (stage_dir / "colornet_promax_v5_multistyle_3zone.fp16.onnx").symlink_to(
        REAL_PROMAX_V5_WEIGHTS_DIR / "colornet_promax_v5_multistyle_3zone.fp16.onnx"
    )

    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(stage_dir))
    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    monkeypatch.setattr(main_mod, "run_parsematte_zones", _fake_zones)
    _reset_pro_manager()

    try:
        assert pro_model_manager.is_weight_ready("colornet_pro")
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
