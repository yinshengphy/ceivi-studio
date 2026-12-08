"""v3.0.0 Open-Source Model Stack Verification Tests.

Validates:
1. Commercial-safe manifest integrity (MIT / Apache-2.0) and pinned SHA-256 for all 13 models
   (12 required/hardware-selectable + optional RetouchFormer), with pose models removed.
2. Live EasyPortrait FPN-ResNet50 512x512 face parsing (skin, eyes, eyebrows, lips, teeth).
3. Live Picsart MI-GAN Pipeline v2 local neural inpainting (when weight present locally).
4. Matting engine routing & strict no-fallback hardware-best selection matrix.
5. End-to-end /api/health v3.0.0 telemetry & lazy /api/analyze/portrait response (15 masks, no pose/cleanBgPlate).
"""

from __future__ import annotations

import json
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
from app.algorithms.face_parsing import run_easyportrait_face_parsing
from app.algorithms.inpaint import _try_migan_inpaint, run_seamless_inpaint
from app.config import MODEL_SPECS
from app.main import APP_VERSION, app
from core.device import DEVICE_INFO, required_model_names_for_device
from core.model_manager import WEIGHTS_MANIFEST_PATH, model_manager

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


def test_v30_manifest_and_commercial_safe_licenses():
    """Every model in MODEL_SPECS must be pinned in weights_manifest.json under MIT or Apache-2.0,
    and removed pose models must be completely absent."""
    manifest = json.loads(WEIGHTS_MANIFEST_PATH.read_text(encoding="utf-8"))
    models = manifest["models"]

    removed_pose = {"yolox_person_det", "rtmw_wholebody_pose", "mediapipe_pose_landmarker"}
    assert removed_pose.isdisjoint(set(MODEL_SPECS.keys()))
    assert removed_pose.isdisjoint(set(models.keys()))
    assert removed_pose.isdisjoint(set(required_model_names_for_device(DEVICE_INFO)))

    expected_models = {
        "ben2_matting",
        "birefnet_matting",
        "birefnet_lite_matting",
        "modnet_portrait_matting",
        "easyportrait_face_parsing",
        "migan_inpaint",
        "lama_inpaint",
        "abpn_retouch_generator",
        "abpn_local_detection",
        "abpn_local_inpainting",
        "retouchformer",
    }
    assert expected_models.issubset(set(MODEL_SPECS.keys()))
    assert expected_models.issubset(set(models.keys()))

    # Optional RetouchFormer pins both FP32 and FP16 variants with url: null
    rf_entry = models["retouchformer"]
    assert rf_entry["optional"] is True and rf_entry["url"] is None
    assert len(rf_entry["variants"]["fp32"]["sha256"]) == 64
    assert len(rf_entry["variants"]["fp16"]["sha256"]) == 64

    for name, spec in MODEL_SPECS.items():
        assert spec["license"] in ("MIT", "Apache-2.0"), f"Unexpected license for {name}: {spec['license']}"
        assert name in models, f"Missing {name} in weights_manifest.json"
        entry = models[name]
        assert len(entry["sha256"]) == 64
        assert entry["sizeBytes"] > 10_000
        assert entry["filename"] == spec["filename"]
        assert entry["license"] in ("MIT", "Apache-2.0")

        # Verify SHA-256 on disk for any downloaded weight
        wpath = model_manager.weight_path(name)
        if wpath.exists():
            assert model_manager.verify_weight_integrity(name, wpath), f"SHA-256 mismatch on {wpath}"


def test_v28_easyportrait_512_face_parsing_live():
    """EasyPortrait FPN-ResNet50 512x512 parses pixel-exact skin, eyes, brows, lips, and teeth."""
    wpath = model_manager.weight_path("easyportrait_face_parsing")
    if not wpath.exists():
        pytest.skip("easyportrait_fpn_r50_512.onnx not present locally")

    rgb = _load_sample_portrait()
    h, w = rgb.shape[:2]
    parsed = run_easyportrait_face_parsing(rgb, faces=[])
    assert parsed is not None
    for key in ("skin", "eyebrows", "eyes", "lips", "teeth"):
        assert key in parsed
        m = parsed[key]
        assert m.shape == (h, w)
        assert m.dtype == np.float32
        assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0
    # Real portrait should have strong skin probability
    assert float(parsed["skin"].max()) > 0.7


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
    # Pixels well outside the hole must be untouched
    diff_out = float(np.mean(np.abs(pred[:80, :80].astype(np.float32) - rgb[:80, :80].astype(np.float32))))
    assert diff_out == 0.0

    # End-to-end seamless inpaint path
    out = run_seamless_inpaint(rgb, hole_bin.astype(np.float32) / 255.0)
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8


def test_v30_health_and_lazy_portrait_api_contract(monkeypatch):
    """/api/health exposes v3.0.0 engines + features.deepRetouch and /api/analyze/portrait returns 15 masks (no pose/cleanBgPlate)."""
    h_resp = client.get("/api/health")
    assert h_resp.status_code == 200
    h_data = h_resp.json()
    assert h_data["version"] == APP_VERSION == "3.0.0"
    assert h_data["strict_no_fallback"] is True
    assert h_data["matting_engine"] in ("ben2", "birefnet_matting", "birefnet_lite", "modnet")
    assert h_data["face_parsing_engine"] == "easyportrait"
    assert "pose_engine" not in h_data
    assert h_data["inpaint_engine"] in ("auto", "migan", "lama")
    assert isinstance(h_data["features"]["deepRetouch"], bool)
    assert isinstance(h_data["required_models"], list) and len(h_data["required_models"]) == 9

    for base_model in ("mediapipe_face_landmarker", "mediapipe_selfie_multiclass", "easyportrait_face_parsing"):
        if not model_manager.weight_path(base_model).exists():
            pytest.skip(f"{base_model} weight not present locally")

    # Stub only ABPN deltas when pre-exported ABPN ONNX weights aren't present locally,
    # keeping MediaPipe Face + SelfieMulticlass + EasyPortrait 512px 100% live!
    abpn_present = all(
        model_manager.weight_path(m).exists()
        for m in ("abpn_retouch_generator", "abpn_local_detection", "abpn_local_inpainting")
    )
    if not abpn_present:
        monkeypatch.setattr(main_mod, "generate_neutral_gray_delta", lambda rgb, masks, faces: np.full_like(rgb, 128))
        monkeypatch.setattr(main_mod, "generate_blemish_delta", lambda rgb, masks, faces, neutral_gray_u8=None: rgb.copy())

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
    assert len(data["masks"]) == 15
    for k in ("person", "skin", "faceSkin", "eyes", "eyebrows", "lips", "teeth"):
        assert k in data["masks"]
    for dk in ("neutralGrayDelta", "blemishDelta", "wrinkleDelta"):
        assert data["deltas"][dk].startswith("/api/cache/")


def test_v29_strict_no_fallback_hardware_best_policy():
    """Verify strict hardware-best selection matrix and zero silent fallback on missing/failed models."""
    import os
    from core.device import _resolve_matting_engine, detect_device
    from core.model_manager import StrictModelUnavailableError

    # 1. Hardware-best matting selection matrix
    with mock.patch.dict(os.environ, {"CEIVI_MATTING_ENGINE": "auto"}):
        assert _resolve_matting_engine(use_cuda=True, vram_limit_mb=4500, cpu_ram_limit_mb=2400) == "birefnet_matting"
        assert _resolve_matting_engine(use_cuda=True, vram_limit_mb=1500, cpu_ram_limit_mb=2400) == "ben2"
        assert _resolve_matting_engine(use_cuda=False, vram_limit_mb=0, cpu_ram_limit_mb=4096) == "birefnet_lite"
        assert _resolve_matting_engine(use_cuda=False, vram_limit_mb=0, cpu_ram_limit_mb=2400) == "modnet"

    # 2. Explicit CEIVI_DEVICE=cuda without CUDAExecutionProvider MUST fail loudly (zero CPU fallback)
    with mock.patch.dict(os.environ, {"CEIVI_DEVICE": "cuda"}), mock.patch(
        "core.device._detect_ort_providers", return_value=("CPUExecutionProvider",)
    ):
        with pytest.raises(RuntimeError, match="Silent fallback to CPU is disabled"):
            detect_device()

    # 3. Missing required model MUST return HTTP 503 model_unavailable (zero CV/weaker-model fallback)
    rgb = cv2.resize(_load_sample_portrait(), (256, 256))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok

    with mock.patch.object(
        model_manager,
        "require_model",
        side_effect=StrictModelUnavailableError("birefnet_matting", "simulated missing weight"),
    ):
        r = client.post(
            "/api/matting",
            files={"image": ("strict_fail.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r.status_code == 503
        body = r.json()
        assert body["code"] == "model_unavailable"
        assert body["model"] == "birefnet_matting"
        assert body["retryable"] is False
