"""Strict Zero-Fallback 7-Model Stack Verification Tests.

Validates:
1. Exact 4-model open-source manifest (`weights_manifest.json`) + exact 3-model self-trained Pro-Max
   registry (`PRO_MODEL_SPECS`) with ALL 10+ legacy/backup open-source and legacy Pro variants removed.
2. Live Picsart MI-GAN Pipeline v2 local neural inpainting (when weight present locally).
3. /api/health v3.0.0 telemetry (7 required models, no deepRetouch/optional_models/pose_engine) and
   /api/analyze/portrait 15-mask contract.
4. Strict zero-fallback policy: missing/failed open-source OR Pro-Max model returns HTTP 503
   `model_unavailable` (never falls back to rule-based or backup models).
5. cuDNN conv algo search configuration and Capacitor/localhost CORS allowlist.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import main as main_mod
from app.algorithms.inpaint import _try_migan_inpaint, run_seamless_inpaint
from app.algorithms.retouchnet_pro import RetouchNetProResult
from app.config import MODEL_SPECS
from app.main import APP_VERSION, app
from core.device import (
    DEVICE_INFO,
    DeviceInfo,
    get_ort_providers_and_options,
    required_model_names_for_device,
)
from core.model_manager import WEIGHTS_MANIFEST_PATH, StrictModelUnavailableError, model_manager
from core.pro_models import PRO_MODEL_SPECS, REQUIRED_PRO_MODELS, pro_model_manager

client = TestClient(app)


def _load_sample_portrait() -> np.ndarray:
    """Load a local portrait image if available, else synthesize a realistic portrait silhouette."""
    project_root = BACKEND_ROOT.parent
    for candidate in (
        project_root / "frontend" / "dist" / "demo" / "portrait_business.jpg",
        project_root / "frontend" / "public" / "demo" / "portrait_business.jpg",
        project_root / "tools" / "presets" / "golden" / "g01_cafe_window.jpg",
    ):
        if candidate.exists():
            bgr = cv2.imread(str(candidate))
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    rgb = np.full((640, 480, 3), 215, dtype=np.uint8)
    cv2.ellipse(rgb, (240, 210), (75, 98), 0, 0, 360, (215, 175, 150), -1)
    cv2.ellipse(rgb, (240, 455), (125, 165), 0, 0, 360, (55, 75, 125), -1)
    cv2.circle(rgb, (210, 195), 9, (38, 28, 22), -1)
    cv2.circle(rgb, (270, 195), 9, (38, 28, 22), -1)
    cv2.ellipse(rgb, (240, 255), (24, 9), 0, 0, 360, (175, 78, 78), -1)
    return rgb


def test_v30_strict_7_model_manifest_and_zero_legacy_models():
    """Exactly 4 open-source models + 3 Pro-Max models are registered; all legacy/backup models are gone."""
    manifest = json.loads(WEIGHTS_MANIFEST_PATH.read_text(encoding="utf-8"))
    models = manifest["models"]

    removed_models = {
        "yolox_person_det",
        "rtmw_wholebody_pose",
        "mediapipe_pose_landmarker",
        "mediapipe_selfie_multiclass",
        "easyportrait_face_parsing",
        "ben2_matting",
        "birefnet_matting",
        "birefnet_lite_matting",
        "abpn_retouch_generator",
        "abpn_local_detection",
        "abpn_local_inpainting",
        "retouchformer",
    }
    assert removed_models.isdisjoint(set(MODEL_SPECS.keys()))
    assert removed_models.isdisjoint(set(models.keys()))
    assert removed_models.isdisjoint(set(required_model_names_for_device(DEVICE_INFO)))

    expected_os_models = {
        "mediapipe_face_landmarker",
        "modnet_portrait_matting",
        "migan_inpaint",
        "lama_inpaint",
    }
    assert set(MODEL_SPECS.keys()) == expected_os_models
    assert set(models.keys()) == expected_os_models
    assert set(required_model_names_for_device(DEVICE_INFO)) == expected_os_models

    expected_pro_models = {"colornet_pro", "parsematte_pro", "retouchnet_pro"}
    assert set(PRO_MODEL_SPECS.keys()) == expected_pro_models
    assert set(REQUIRED_PRO_MODELS) == expected_pro_models
    for pname, pspec in PRO_MODEL_SPECS.items():
        assert "variants" not in pspec, f"Backup variants must be deleted from {pname}"
        assert len(pspec["sha256"]) == 64

    for name, spec in MODEL_SPECS.items():
        assert spec["license"] in ("MIT", "Apache-2.0"), f"Unexpected license for {name}: {spec['license']}"
        entry = models[name]
        assert len(entry["sha256"]) == 64
        assert entry["sizeBytes"] > 10_000
        assert entry["filename"] == spec["filename"]
        assert entry["license"] in ("MIT", "Apache-2.0")

        wpath = model_manager.weight_path(name)
        if wpath.exists():
            assert model_manager.verify_weight_integrity(name, wpath), f"SHA-256 mismatch on {wpath}"


def test_v28_migan_inpaint_live():
    """MI-GAN Pipeline v2 fills masked region cleanly while preserving outside pixels verbatim."""
    if not model_manager.weight_path("migan_inpaint").exists():
        pytest.skip("migan_pipeline_v2.onnx not present locally")

    rgb = cv2.resize(_load_sample_portrait(), (384, 384))
    hole_bin = np.zeros((384, 384), dtype=np.uint8)
    hole_bin[160:220, 160:220] = 255

    pred = _try_migan_inpaint(rgb, hole_bin)
    assert pred is not None
    assert pred.shape == rgb.shape
    assert pred.dtype == np.uint8
    diff_out = float(np.mean(np.abs(pred[:80, :80].astype(np.float32) - rgb[:80, :80].astype(np.float32))))
    assert diff_out == 0.0

    out = run_seamless_inpaint(rgb, hole_bin.astype(np.float32) / 255.0)
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8


def test_v30_health_and_lazy_portrait_api_contract(monkeypatch):
    """/api/health reports strict 7-model telemetry (no deepRetouch/optional_models) and /api/analyze/portrait returns 15 masks."""
    h_resp = client.get("/api/health")
    assert h_resp.status_code == 200
    h_data = h_resp.json()
    assert h_data["version"] == APP_VERSION == "3.0.0"
    assert h_data["strict_no_fallback"] is True
    assert h_data["matting_engine"] == "modnet"
    assert h_data["face_parsing_engine"] == "parse_promax"
    assert "pose_engine" not in h_data
    assert "optional_models" not in h_data
    assert "deepRetouch" not in h_data["features"]
    assert h_data["inpaint_engine"] == "auto"
    assert isinstance(h_data["required_models"], list) and len(h_data["required_models"]) == 7
    assert isinstance(h_data["open_source_models"], list) and len(h_data["open_source_models"]) == 4
    assert isinstance(h_data["pro_models"], dict) and len(h_data["pro_models"]) == 3

    if not model_manager.weight_path("mediapipe_face_landmarker").exists():
        pytest.skip("mediapipe_face_landmarker weight not present locally")

    # Stub Parse-Pro-Max and RetouchNet-Commercial only when weights aren't staged locally
    if not pro_model_manager.is_weight_ready("parsematte_pro"):
        def _fake_pm(rgb):
            h, w = rgb.shape[:2]
            z = np.zeros((h, w), np.float32)
            ones = np.ones((h, w), np.float32)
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

    rgb = cv2.resize(_load_sample_portrait(), (480, 640))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok

    resp = client.post(
        "/api/analyze/portrait",
        files={"image": ("portrait_v30_test.jpg", enc.tobytes(), "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "pose" not in data and "poses" not in data and "cleanBgPlate" not in data
    assert "deepRetouch" not in data
    assert len(data["masks"]) == 15
    for k in ("person", "skin", "faceSkin", "eyes", "eyebrows", "lips", "teeth"):
        assert k in data["masks"]
    for dk in ("neutralGrayDelta", "blemishDelta", "wrinkleDelta"):
        assert data["deltas"][dk].startswith("/api/cache/")


def test_v30_strict_zero_fallback_policy():
    """Verify strict CUDA enforcement and HTTP 503 model_unavailable for missing open-source OR Pro-Max models."""
    from core.device import detect_device

    # 1. Explicit CEIVI_DEVICE=cuda without CUDAExecutionProvider MUST fail loudly (zero CPU fallback)
    with mock.patch.dict(os.environ, {"CEIVI_DEVICE": "cuda"}), mock.patch(
        "core.device._detect_ort_providers", return_value=("CPUExecutionProvider",)
    ):
        with pytest.raises(RuntimeError, match="Silent fallback to CPU is disabled"):
            detect_device()

    rgb = cv2.resize(_load_sample_portrait(), (256, 256))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok

    # 2. Missing MODNet in /api/matting MUST return HTTP 503 (zero backup matting fallback)
    dummy_seg = {"person": np.ones((256, 256), np.float32), "ears": np.zeros((256, 256), np.float32)}
    with mock.patch.object(main_mod, "run_parsematte_full", return_value=dummy_seg), mock.patch.object(
        model_manager,
        "require_model",
        side_effect=StrictModelUnavailableError("modnet_portrait_matting", "simulated missing weight"),
    ):
        r = client.post(
            "/api/matting",
            files={"image": ("strict_fail_matting.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r.status_code == 503
        body = r.json()
        assert body["code"] == "model_unavailable"
        assert body["model"] == "modnet_portrait_matting"
        assert body["retryable"] is False

    # 3. Missing ColorNet-Pro-Max v5 in /api/auto-color MUST return HTTP 503 (zero rule fallback!)
    dummy_zones = np.stack(
        [np.zeros((256, 256), np.float32), np.zeros((256, 256), np.float32), np.ones((256, 256), np.float32)],
        axis=0,
    )
    with mock.patch.object(main_mod, "run_parsematte_zones", return_value=dummy_zones), mock.patch.object(
        pro_model_manager,
        "require_session",
        side_effect=StrictModelUnavailableError("colornet_pro", "simulated missing v5 weight"),
    ):
        r2 = client.post(
            "/api/auto-color",
            files={"image": ("strict_fail_color.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r2.status_code == 503
        body2 = r2.json()
        assert body2["code"] == "model_unavailable"
        assert body2["model"] == "colornet_pro"
        assert body2["retryable"] is False


def test_cudnn_conv_algo_search_config_and_cuda_provider():
    """Verify CUDA provider config respects fixed_shape + CEIVI_CUDNN_CONV_ALGO_SEARCH."""
    fake_cuda = DeviceInfo(
        device="cuda",
        requested_device="cuda",
        gpu_name="Test RTX",
        vram_total_mb=6144,
        vram_limit_mb=3000,
        cpu_ram_limit_mb=2400,
        matting_engine="modnet",
        face_parsing_engine="parse_promax",
        inpaint_engine="auto",
        strict_no_fallback=True,
        unload_heavy_after_use=False,
        fp16_capable=True,
        ort_available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        active_ort_provider="CUDAExecutionProvider",
    )
    with mock.patch.dict(os.environ, {"CEIVI_CUDNN_CONV_ALGO_SEARCH": "HEURISTIC"}):
        providers = get_ort_providers_and_options(fake_cuda, model_vram_limit_mb=1200, fixed_shape=True)
    assert providers[0][0] == "CUDAExecutionProvider"
    opts = providers[0][1]
    assert opts["cudnn_conv_algo_search"] == "HEURISTIC"
    assert opts["gpu_mem_limit"] == 1200 * 1024 * 1024


def test_cors_allows_capacitor_and_localhost_origins():
    """Ensure CORS preflight allows Capacitor mobile WebViews and local dev hosts."""
    for origin in ("capacitor://localhost", "https://localhost", "http://localhost:5173"):
        resp = client.options(
            "/api/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
