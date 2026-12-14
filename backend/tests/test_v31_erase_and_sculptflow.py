"""Comprehensive Unit & Real-ONNX Tests for Ceivi Studio v3.1.0:
  1. Pure-NumPy LCM Scheduler (bit-exact schedule & deterministic step for Ceivi-EraseDiff)
  2. P0 Erase Pipeline: per-cluster connected-component splitting + zero-drift single-pass compositing
  3. Ceivi-ClutterSeg M protagonist/companion/held-prop protection rules + real ONNX smoke test
  4. Ceivi-SculptFlow-Pro (FaceSculpt-Pro child_threshold=0.40 + BodySculpt-Pro) + real ONNX smoke test
  5. RTX 2060 6GB INT8 UNet `disabled_optimizers=["ConstantFolding"]` & FastAPI `/api/erase/detect` + `/api/inpaint`
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.algorithms.clutterseg import classify_protagonist_and_clutter, run_clutterseg_detect
from app.algorithms.inpaint import (
    PureNumpyLCMScheduler,
    build_effective_alpha,
    cluster_mask_components,
    run_seamless_inpaint,
)
from app.algorithms.sculptflow import (
    CHILD_PROB_THRESHOLD,
    decode_face_attrs,
    run_bodysculpt_pro,
    run_facesculpt_pro,
)
from app.main import app
from core.pro_models import OPTIONAL_PRO_MODEL_SPECS, pro_model_manager


def test_pure_numpy_lcm_scheduler_exact_4step():
    sched = PureNumpyLCMScheduler()
    ts = sched.set_timesteps(4)
    assert ts.tolist() == [999, 759, 519, 279]

    rng = np.random.default_rng(42)
    lat = rng.standard_normal(size=(1, 4, 8, 8), dtype=np.float32)
    for i in range(len(ts)):
        eps = np.zeros_like(lat)
        lat = sched.step(eps, i, lat, rng)
    assert lat.shape == (1, 4, 8, 8)
    assert lat.dtype == np.float32
    assert np.isfinite(lat).all()


def test_p0_cluster_splitting_and_zero_drift_compositing(monkeypatch):
    # Two spatially distant passerby masks (left edge and right edge of a 1200x800 image)
    h, w = 800, 1200
    rgb = np.random.default_rng(7).integers(20, 230, size=(h, w, 3), dtype=np.uint8)
    mask_f = np.zeros((h, w), dtype=np.float32)
    mask_f[300:460, 40:140] = 1.0
    mask_f[280:450, 1020:1140] = 1.0

    clusters = cluster_mask_components((mask_f > 0.5).astype(np.uint8) * 255)
    assert len(clusters) == 2, f"Expected 2 separate clusters, got {len(clusters)}"

    # Stub _run_erasediff_roi to return bright green so any leak outside effective alpha is immediately obvious
    roi_calls = []

    def _fake_erasediff_roi(roi_rgb, roi_hole, *, steps=4, seed=42):
        roi_calls.append((roi_rgb.shape[:2], steps))
        return np.full_like(roi_rgb, (0, 255, 0))

    monkeypatch.setattr("app.algorithms.inpaint._run_erasediff_roi", _fake_erasediff_roi)
    out = run_seamless_inpaint(rgb, mask_f, steps=4)

    assert len(roi_calls) == 2
    assert all(st == 4 for _, st in roi_calls)
    # Center 400x400 region (protagonist area) must be BIT-EXACT 0 changed pixels!
    center_diff = np.abs(out[200:600, 400:800].astype(np.int32) - rgb[200:600, 400:800].astype(np.int32))
    assert int(center_diff.max()) == 0

    # Verify effective alpha zero floor
    hole = np.zeros((128, 128), dtype=np.uint8)
    hole[50:78, 50:78] = 255
    alpha = build_effective_alpha(hole, feather_r=6)
    assert float(alpha[0, 0]) == 0.0
    assert float(alpha[64, 64]) == pytest.approx(1.0, abs=1e-5)


def test_clutterseg_protagonist_companion_and_held_prop_protection():
    w, h = 1000, 1500
    dets = [
        # Center primary protagonist
        {"cls": 0, "name": "person", "conf": 0.94, "box": [320, 220, 740, 1460], "box_area_ratio": 0.347, "area_ratio": 0.25},
        # Held umbrella overlapping protagonist -> MUST be protected!
        {"cls": 25, "name": "umbrella", "conf": 0.88, "box": [380, 120, 820, 520], "box_area_ratio": 0.117, "area_ratio": 0.08},
        # Far-left small passerby -> MUST be recommendedRemove!
        {"cls": 0, "name": "person", "conf": 0.82, "box": [10, 620, 160, 1080], "box_area_ratio": 0.046, "area_ratio": 0.03},
        # Detached litter bottle -> MUST be recommendedRemove!
        {"cls": 39, "name": "bottle", "conf": 0.65, "box": [860, 1300, 910, 1410], "box_area_ratio": 0.0036, "area_ratio": 0.002},
    ]
    out = classify_protagonist_and_clutter(dets, w, h)
    by_name_cat = {(d["name"], d["category"]): d for d in out}
    assert ("person", "protagonist") in by_name_cat
    assert by_name_cat[("person", "protagonist")]["protected"] is True
    assert by_name_cat[("person", "protagonist")]["recommendedRemove"] is False

    assert ("umbrella", "protected_prop") in by_name_cat
    assert by_name_cat[("umbrella", "protected_prop")]["protected"] is True
    assert by_name_cat[("umbrella", "protected_prop")]["recommendedRemove"] is False

    assert ("person", "passerby") in by_name_cat
    assert by_name_cat[("person", "passerby")]["recommendedRemove"] is True

    assert ("bottle", "clutter") in by_name_cat
    assert by_name_cat[("bottle", "clutter")]["recommendedRemove"] is True


def test_clutterseg_v32_focus_plane_and_held_book_protection():
    """Verify D16A0001 failure modes: blurred passerby behind protagonist -> passerby, held book -> protected_prop."""
    w, h = 682, 1024
    dets = [
        {
            "cls": 0,
            "name": "person",
            "conf": 0.94,
            "box": [342, 304, 674, 1022],
            "box_area_ratio": 0.341,
            "area_ratio": 0.24,
            "lap90": 66.0,
        },
        {
            "cls": 73,
            "name": "book",
            "conf": 0.43,
            "box": [345, 559, 483, 678],
            "box_area_ratio": 0.023,
            "area_ratio": 0.02,
            "lap90": 124.0,
        },
        {
            "cls": 0,
            "name": "person",
            "conf": 0.79,
            "box": [254, 641, 390, 1024],
            "box_area_ratio": 0.075,
            "area_ratio": 0.06,
            "lap90": 24.0,
        },
    ]
    out = classify_protagonist_and_clutter(dets, w, h)
    by_name_cat = {(d["name"], d["category"]): d for d in out}
    assert ("person", "protagonist") in by_name_cat
    assert ("book", "protected_prop") in by_name_cat
    assert by_name_cat[("book", "protected_prop")]["protected"] is True
    assert by_name_cat[("book", "protected_prop")]["recommendedRemove"] is False
    assert ("person", "passerby") in by_name_cat
    assert by_name_cat[("person", "passerby")]["recommendedRemove"] is True


def test_inpaint_square_roi_in_bounds_no_edge_reflection():
    from app.algorithms.inpaint import crop_roi_proportional

    rx1, ry1, rx2, ry2 = crop_roi_proportional(1024, 682, 0, 750, 220, 1024)
    assert 0 <= rx1 < rx2 <= 682
    assert 0 <= ry1 < ry2 <= 1024
    assert (rx2 - rx1) == (ry2 - ry1), f"Expected square ROI, got {rx2 - rx1}x{ry2 - ry1}"


def test_facesculpt_child_threshold_040_strict_restraint():
    assert CHILD_PROB_THRESHOLD == pytest.approx(0.40)

    # Child probability ~0.44 (above 0.40 threshold, below naive 0.50!) -> MUST clamp all autoWeights to 0.0!
    raw_child = np.zeros(16, dtype=np.float32)
    raw_child[0:5] = [1.0, 0.8, 0.2, -1.0, -2.0]  # softmax[0] ≈ 0.44 > 0.40
    raw_child[5] = 2.0  # female
    raw_child[12:16] = [0.35, 0.20, 0.18, 0.05]
    dec_child = decode_face_attrs(raw_child)
    assert dec_child["childProb"] >= 0.40
    assert dec_child["isChild"] is True
    assert dec_child["autoWeights"] == {"slimFace": 0.0, "cheekbone": 0.0, "bigEyes": 0.0}

    # Adult female -> preserves personalized autoWeights
    raw_adult = np.zeros(16, dtype=np.float32)
    raw_adult[0:5] = [-3.0, -1.0, 3.0, 0.0, -3.0]
    raw_adult[5] = 2.5
    raw_adult[12:16] = [0.28, 0.15, 0.12, 0.05]
    dec_adult = decode_face_attrs(raw_adult)
    assert dec_adult["isChild"] is False
    assert dec_adult["autoWeights"]["slimFace"] == pytest.approx(0.28, abs=1e-3)


def test_erasediff_int8_spec_disables_constant_folding():
    spec = OPTIONAL_PRO_MODEL_SPECS["erasediff_unet"]
    assert spec["filename"] == "ceivi_erasediff_unet.int8.onnx"
    assert "ConstantFolding" in spec["disabled_optimizers"]
    assert spec["enable_cpu_mem_arena"] is False
    assert len(spec["sha256"]) == 64
    # Heavy erase models stay lazy unless CEIVI_RESIDENT_ALL=1 (safe for shared-GPU 3000MB pods)
    assert spec["preload"] is False
    assert OPTIONAL_PRO_MODEL_SPECS["erasediff_vae"]["preload"] is False
    assert OPTIONAL_PRO_MODEL_SPECS["erasediff_vae"]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert OPTIONAL_PRO_MODEL_SPECS["erasediff_vae"]["enable_cpu_mem_arena"] is False
    assert OPTIONAL_PRO_MODEL_SPECS["clutterseg_pro"]["preload"] is False


def test_erasediff_roi_drops_local_session_refs_before_unload(monkeypatch):
    """Ensure local sess_vae / sess_unet refs are dropped BEFORE unload_session() so C++ ORT frees VRAM/RAM immediately."""
    import contextlib
    import weakref

    from app.algorithms.inpaint import _run_erasediff_roi

    class _FakeSession:
        def __init__(self, kind: str):
            self.kind = kind

        def run(self, _outs, feeds):
            if self.kind == "vae":
                if bool(feeds["is_encode"]):
                    return [np.zeros((1, 4, 64, 64), dtype=np.float32)]
                return [np.zeros((1, 3, 512, 512), dtype=np.float32)]
            return [np.zeros((1, 4, 64, 64), dtype=np.float32)]

    live_sessions: dict[str, _FakeSession] = {}
    weak_refs: dict[str, weakref.ref] = {}
    unload_alive_states: list[tuple[str, bool]] = []

    def _require(name: str):
        if name not in live_sessions:
            inst = _FakeSession("vae" if "vae" in name else "unet")
            live_sessions[name] = inst
            weak_refs[name] = weakref.ref(inst)
        return live_sessions[name]

    def _unload(name: str):
        inst = live_sessions.pop(name, None)
        del inst
        ref = weak_refs.get(name)
        unload_alive_states.append((name, ref is not None and ref() is not None))
        return True

    monkeypatch.setattr(pro_model_manager, "is_resident_all_cuda", lambda: False)
    monkeypatch.setattr(pro_model_manager, "require_session", _require)
    monkeypatch.setattr(pro_model_manager, "unload_session", _unload)
    monkeypatch.setattr(pro_model_manager, "prepare_cuda_headroom", lambda **kwargs: [])
    monkeypatch.setattr(pro_model_manager, "lock_for", lambda name: contextlib.nullcontext())

    roi_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    roi_hole = np.zeros((128, 128), dtype=np.uint8)
    roi_hole[40:80, 40:80] = 255

    out = _run_erasediff_roi(roi_rgb, roi_hole, steps=2, seed=42)
    assert out.shape == (128, 128, 3)
    # Every unload_session() must see the session already garbage-collected (alive == False)!
    assert unload_alive_states == [
        ("erasediff_vae", False),
        ("erasediff_unet", False),
        ("erasediff_vae", False),
    ]


def test_free_trial_allows_erase_detect():
    from app.free_trial import _ALLOWED_GUEST_POST_PATHS

    assert "/api/erase/detect" in _ALLOWED_GUEST_POST_PATHS
    assert "/api/inpaint" in _ALLOWED_GUEST_POST_PATHS


def test_live_clutterseg_and_sculptflow_onnx_if_staged(monkeypatch):
    """Real CPU ONNX smoke test when locally trained weights are present in ceivi-training."""
    clutter_dir = Path("/home/antigravity/ceivi-training/erase_pro_v1/pulled")
    sculpt_dir = Path("/home/antigravity/ceivi-training/sculptflow_v1/pulled")
    canon_img = Path("/home/antigravity/upload/730e2cac-4762-4553-8442-4ef06d9739ef/D16A0721.JPG")

    if (clutter_dir / "ceivi_clutterseg_m.fp16.onnx").exists() and canon_img.exists():
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(clutter_dir))
        pro_model_manager.shutdown()
        rgb = np.array(Image.open(canon_img).convert("RGB"))
        rgb = cv2.resize(rgb, (640, 960), interpolation=cv2.INTER_AREA)
        res = run_clutterseg_detect(rgb)
        assert res["engine"] == "ceivi_clutterseg_m"
        assert res["summary"]["total"] >= 2
        # Verify protagonist + umbrella protection on D16A0721!
        cats = [c["category"] for c in res["candidates"]]
        assert "protagonist" in cats
        assert "passerby" in cats

        # Test FastAPI /api/erase/detect endpoint
        monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
        buf.seek(0)
        tc = TestClient(app)
        resp = tc.post("/api/erase/detect", files={"image": ("d16.jpg", buf, "image/jpeg")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["passersby"] >= 1

    if (sculpt_dir / "bodysculpt_promax_512.fp16.onnx").exists():
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(sculpt_dir))
        pro_model_manager.shutdown()
        rgb = np.full((384, 256, 3), 160, dtype=np.uint8)
        person = np.zeros((384, 256), dtype=np.float32)
        person[40:360, 70:186] = 1.0
        pm = {
            "person": person,
            "bodySkin": person * 0.3,
            "clothes": person * 0.6,
            "hair": np.zeros_like(person),
            "neck": np.zeros_like(person),
            "faceSkin": person * 0.2,
            "glassesFrame": np.zeros_like(person),
            "eyes": np.zeros_like(person),
            "eyebrows": np.zeros_like(person),
            "bg": 1.0 - person,
        }
        body_out = run_bodysculpt_pro(rgb, pm, faces=[])
        assert body_out is not None
        payload, reveal_u8 = body_out
        assert payload["gridSize"] == 64
        raw = base64.b64decode(payload["flowsI8B64"])
        assert len(raw) == 6 * 64 * 64
        assert reveal_u8.shape == (384, 256)
        assert 0.0 <= payload["legParams"]["yPelvis"] < payload["legParams"]["yAnkle"] <= 1.0

        # FaceSculpt-Pro live check
        fake_lm = [[0.5 + 0.1 * np.cos(i), 0.3 + 0.12 * np.sin(i)] for i in range(478)]
        faces = [{"id": "face_1", "bbox": [0.38, 0.16, 0.24, 0.28], "landmarks": fake_lm}]
        f_out = run_facesculpt_pro(rgb, faces, pm)
        assert f_out is not None and len(f_out) == 1
        assert len(base64.b64decode(f_out[0]["flowsI8B64"])) == 6 * 48 * 48
        pro_model_manager.shutdown()
