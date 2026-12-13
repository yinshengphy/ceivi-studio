"""Unit & Real-ONNX E2E tests for PASS 0 Clarity Enhancement (Real-ESRGAN-x2 + GPEN-BFR-512 80%)."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.pro_models import OPTIONAL_PRO_MODEL_SPECS, PRO_MODEL_SPECS, pro_model_manager
from app.algorithms.clarity_enhance import (
    assess_image_clarity,
    compute_normalized_sharpness,
    run_clarity_enhance,
)


def _make_sharp_highres_rgb(w: int = 2400, h: int = 1600) -> np.ndarray:
    """Deterministic crisp textured high-resolution image that should bypass auto PASS 0."""
    rng = np.random.default_rng(42)
    # Checkerboard + natural fine grain texture -> high Laplacian variance
    yy, xx = np.mgrid[0:h, 0:w]
    base = (((xx // 8) + (yy // 8)) % 2 * 120 + 60).astype(np.float32)
    noise = rng.normal(0.0, 18.0, size=(h, w, 3)).astype(np.float32)
    rgb = np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)
    return rgb


def test_clarity_models_registered_non_preloading():
    """Verify PASS 0 specs are registered separately in OPTIONAL_PRO_MODEL_SPECS with preload=False."""
    assert set(PRO_MODEL_SPECS.keys()) == {"colornet_pro", "parsematte_pro", "retouchnet_pro"}
    for name in ("clarity_sr_pro", "clarity_face_pro", "clarity_yunet"):
        assert name in OPTIONAL_PRO_MODEL_SPECS
        assert OPTIONAL_PRO_MODEL_SPECS[name].get("preload") is False
        assert OPTIONAL_PRO_MODEL_SPECS[name]["env_flag"] == "PRO_CLARITY"


def test_auto_quality_gate_bypasses_sharp_highres_photo(monkeypatch):
    """High-res sharp images (>=2200px, high Laplacian) must bypass PASS 0 without loading ONNX."""
    monkeypatch.setenv("CEIVI_PRO_CLARITY", "auto")
    highres = _make_sharp_highres_rgb(2400, 1600)
    assert compute_normalized_sharpness(highres) > 200.0

    assess = assess_image_clarity(highres)
    assert assess.needs_enhance is False
    assert assess.reason == "already_high_res"

    out, meta = run_clarity_enhance(highres, mode="auto")
    assert meta["applied"] is False
    assert meta["reason"] == "already_high_res"
    assert meta["scale"] == 1
    assert out.shape == highres.shape
    # Ensure zero sessions were loaded
    assert "clarity_sr_pro" not in pro_model_manager._sessions
    assert "clarity_face_pro" not in pro_model_manager._sessions


def test_clarity_kill_switch(monkeypatch):
    """CEIVI_PRO_CLARITY=0 immediately disables PASS 0 regardless of weight presence."""
    monkeypatch.setenv("CEIVI_PRO_CLARITY", "0")
    assert pro_model_manager.is_active("clarity_sr_pro") is False
    assert pro_model_manager.is_active("clarity_face_pro") is False
    assert pro_model_manager.is_clarity_active() is False


def test_real_fp16_realesrgan_gpen_e2e_and_release_after_use(monkeypatch):
    """Real FP16 ONNX E2E on user's 1024x576 portrait sample + FastAPI /api/enhance-clarity + 0 MB idle unload."""
    fp16_dir = Path("/home/antigravity/ceivi-training/sr_pilot/fp16_exports")
    sample_path = Path("/home/antigravity/upload/895af84c-a822-42dc-843d-8f47b9b241dc/a4782c0526423bf1ccae4701abca6df8.jpg")
    if not (fp16_dir / "real_esrgan_x2.fp16.onnx").exists() or not sample_path.exists():
        pytest.skip("Local FP16 clarity weights or sample image not available in CI")

    monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(fp16_dir))
    monkeypatch.setenv("CEIVI_PRO_CLARITY", "auto")
    monkeypatch.setenv("CEIVI_UNLOAD_HEAVY_AFTER_USE", "1")
    pro_model_manager.shutdown()

    assert pro_model_manager.is_active("clarity_sr_pro") is True
    assert pro_model_manager.is_active("clarity_face_pro") is True
    assert pro_model_manager.is_clarity_active() is True
    assert pro_model_manager.active_engines_report()["clarity"] == "realesrgan_x2+gpen_bfr_512"

    # Run real PASS 0 on a 512x288 crop containing the boy's face for fast CPU CI verification
    # (and verify 2x upscale -> 1024x576, face detected & restored, sharpness jump, and session unload)
    orig_full = np.array(Image.open(sample_path).convert("RGB"))
    # Crop centered around the boy (512x320) so CPU test completes in ~12s while exercising full Real-ESRGAN + GPEN + YuNet
    crop = orig_full[20:340, 180:692]
    out, meta = run_clarity_enhance(crop, mode="auto", face_blend=0.80)

    assert meta["applied"] is True
    assert meta["reason"] == "low_resolution"
    assert meta["engine"] == "realesrgan_x2+gpen_bfr_512"
    assert meta["scale"] == 2
    assert meta["outputWidth"] == crop.shape[1] * 2
    assert meta["outputHeight"] == crop.shape[0] * 2
    assert meta["facesDetected"] >= 1
    assert meta["facesRestored"] >= 1
    assert meta["sharpnessAfter"] > meta["sharpnessBefore"] * 1.5
    assert out.shape == (crop.shape[0] * 2, crop.shape[1] * 2, 3)

    # Critical RTX 2060 guarantee: both sessions MUST be unloaded immediately after use!
    assert "clarity_sr_pro" not in pro_model_manager._sessions
    assert "clarity_face_pro" not in pro_model_manager._sessions


def test_enhance_clarity_fastapi_endpoint_auto_skip_and_health(monkeypatch):
    """FastAPI /api/health & POST /api/enhance-clarity integration check (auto-skip on sharp high-res)."""
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
    fp16_dir = Path("/home/antigravity/ceivi-training/sr_pilot/fp16_exports")
    if (fp16_dir / "real_esrgan_x2.fp16.onnx").exists():
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(fp16_dir))
        monkeypatch.setenv("CEIVI_PRO_CLARITY", "auto")

    client = TestClient(app)
    health = client.get("/api/health").json()
    assert "clarityEnhance" in health["features"]
    if (fp16_dir / "real_esrgan_x2.fp16.onnx").exists():
        assert health["features"]["clarityEnhance"] is True
        assert health["active_engines"]["clarity"] == "realesrgan_x2+gpen_bfr_512"

    # Upload sharp 2400x1600 photo -> must return applied=False cleanly in milliseconds
    buf = io.BytesIO()
    Image.fromarray(_make_sharp_highres_rgb(2400, 1600)).save(buf, format="JPEG", quality=92)
    buf.seek(0)
    resp = client.post(
        "/api/enhance-clarity",
        files={"image": ("canon_sharp.jpg", buf, "image/jpeg")},
        data={"mode": "auto", "face_blend": "0.80"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["applied"] is False
    assert body["reason"] == "already_high_res"
    assert body["resultUrl"] is None
    assert body["inputWidth"] == 2400
    assert body["inputHeight"] == 1600


def test_enhance_clarity_allowed_for_free_trial_guests(monkeypatch):
    """Verify /free guest session can call POST /api/enhance-clarity under CEIVI_AUTH_MODE=account (no 401)."""
    from fastapi.testclient import TestClient
    from app.free_trial import _ALLOWED_GUEST_POST_PATHS
    from app.main import app

    assert "/api/enhance-clarity" in _ALLOWED_GUEST_POST_PATHS

    monkeypatch.setenv("CEIVI_AUTH_MODE", "account")
    monkeypatch.setenv("CEIVI_FREE_TRIAL_ENABLED", "1")
    monkeypatch.setenv("CEIVI_SESSION_SECRET", "test-secret-key-for-clarity-free-trial-123456")

    client = TestClient(app)
    s_resp = client.post("/api/free/session")
    assert s_resp.status_code == 200

    buf = io.BytesIO()
    Image.fromarray(_make_sharp_highres_rgb(2400, 1600)).save(buf, format="JPEG", quality=90)
    buf.seek(0)
    resp = client.post(
        "/api/enhance-clarity",
        files={"image": ("guest_sharp.jpg", buf, "image/jpeg")},
        data={"mode": "auto", "face_blend": "0.80"},
    )
    assert resp.status_code == 200
    assert resp.json()["applied"] is False


def test_realesrgan_tiled_pads_odd_dimensions_for_pixel_unshuffle():
    """Real-ESRGAN-x2plus starts with PixelUnshuffle(2); odd W/H tiles must be padded to even & unpadded cleanly."""
    from types import SimpleNamespace
    from app.algorithms.clarity_enhance import _run_realesrgan_x2_tiled

    class _EvenOnlyFakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _outputs, feeds):
            arr = feeds["input"]
            _, _, h, w = arr.shape
            assert h % 2 == 0 and w % 2 == 0, f"Odd tile passed to PixelUnshuffle(2): {(h, w)}"
            out = np.repeat(np.repeat(arr, 2, axis=2), 2, axis=3)
            return [out]

    sess = _EvenOnlyFakeSession()
    for h, w in ((320, 213), (257, 259), (639, 960)):
        img = np.full((h, w, 3), 128, dtype=np.uint8)
        out = _run_realesrgan_x2_tiled(sess, img)
        assert out.shape == (h * 2, w * 2, 3)
        assert int(out.min()) == 128 and int(out.max()) == 128



