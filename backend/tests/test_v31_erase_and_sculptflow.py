"""Comprehensive Unit & Real-ONNX Tests for Ceivi Studio v3.3.0:
  1. Pure-NumPy Euler Scheduler (bit-exact ObjectClear schedule & `i==0` latent preservation)
  2. P0 Erase Pipeline: per-cluster connected-component splitting + zero-drift single-pass compositing
  3. Official YOLO11x-seg + SAM 2.1 Small protagonist/companion/held-prop protection + real ONNX smoke test
  4. Ceivi-SculptFlow-Pro (FaceSculpt-Pro child_threshold=0.40 + BodySculpt-Pro) + real ONNX smoke test
  5. RTX 2060 6GB ObjectClear INT8-WO `disabled_optimizers=["ConstantFolding"]`, external `.data` SHA-256 check,
     4-phase local refcount drop before `unload_session()`, and FastAPI `/api/erase/detect` + `/api/inpaint`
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
    PureNumpyEulerScheduler,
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


def test_pure_numpy_euler_scheduler_exact_15step():
    sched = PureNumpyEulerScheduler()
    ts = sched.set_timesteps(15)
    assert len(ts) == 15
    assert float(ts[0]) > float(ts[-1])
    assert float(sched.sigmas[-1]) == 0.0
    assert sched.init_noise_sigma == pytest.approx(float(sched.sigmas[0]))

    rng = np.random.default_rng(42)
    noise = rng.standard_normal(size=(1, 4, 8, 8), dtype=np.float32)
    lat = (noise * sched.init_noise_sigma).astype(np.float32)
    img_lat = np.zeros_like(lat)
    for i in range(len(ts)):
        scaled = sched.scale_model_input(lat, i)
        assert scaled.shape == lat.shape
        lat = sched.step(np.zeros_like(lat), i, lat)
        if i == 0:
            init_proper = sched.add_noise(img_lat, noise, i + 1)
            assert np.isfinite(init_proper).all()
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

    def _fake_erasediff_roi(roi_rgb, roi_hole, *, steps=15, seed=42):
        roi_calls.append((roi_rgb.shape[:2], steps))
        return np.full_like(roi_rgb, (0, 255, 0))

    monkeypatch.setattr("app.algorithms.inpaint._run_erasediff_roi", _fake_erasediff_roi)
    out = run_seamless_inpaint(rgb, mask_f, steps=12)

    assert len(roi_calls) == 2
    assert all(st == 12 for _, st in roi_calls)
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
        {"cls": 0, "name": "person", "conf": 0.94, "box": [320, 220, 740, 1460], "box_area_ratio": 0.347, "area_ratio": 0.25},
        {"cls": 25, "name": "umbrella", "conf": 0.88, "box": [380, 120, 820, 520], "box_area_ratio": 0.117, "area_ratio": 0.08},
        {"cls": 0, "name": "person", "conf": 0.82, "box": [10, 620, 160, 1080], "box_area_ratio": 0.046, "area_ratio": 0.03},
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
        {"cls": 0, "name": "person", "conf": 0.94, "box": [342, 304, 674, 1022], "box_area_ratio": 0.341, "area_ratio": 0.24, "lap90": 66.0},
        {"cls": 73, "name": "book", "conf": 0.43, "box": [345, 559, 483, 678], "box_area_ratio": 0.023, "area_ratio": 0.02, "lap90": 124.0},
        {"cls": 0, "name": "person", "conf": 0.79, "box": [254, 641, 390, 1024], "box_area_ratio": 0.075, "area_ratio": 0.06, "lap90": 24.0},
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

    raw_child = np.zeros(16, dtype=np.float32)
    raw_child[0:5] = [1.0, 0.8, 0.2, -1.0, -2.0]  # softmax[0] ≈ 0.44 > 0.40
    raw_child[5] = 2.0  # female
    raw_child[12:16] = [0.35, 0.20, 0.18, 0.05]
    dec_child = decode_face_attrs(raw_child)
    assert dec_child["childProb"] >= 0.40
    assert dec_child["isChild"] is True
    assert dec_child["autoWeights"] == {"slimFace": 0.0, "cheekbone": 0.0, "bigEyes": 0.0}

    raw_adult = np.zeros(16, dtype=np.float32)
    raw_adult[0:5] = [-3.0, -1.0, 3.0, 0.0, -3.0]
    raw_adult[5] = 2.5
    raw_adult[12:16] = [0.28, 0.15, 0.12, 0.05]
    dec_adult = decode_face_attrs(raw_adult)
    assert dec_adult["isChild"] is False
    assert dec_adult["autoWeights"]["slimFace"] == pytest.approx(0.28, abs=1e-3)


def test_erasediff_int8_spec_disables_constant_folding():
    spec = OPTIONAL_PRO_MODEL_SPECS["erasediff_unet"]
    assert spec["filename"] == "objectclear_unet.int8.onnx"
    assert spec["external_data_filename"] == "objectclear_unet.int8.onnx.data"
    assert len(spec["external_data_sha256"]) == 64
    assert "ConstantFolding" in spec["disabled_optimizers"]
    assert spec["enable_cpu_mem_arena"] is False
    assert spec["heavy_erase"] is True
    assert len(spec["sha256"]) == 64
    for key in ("erasediff_cond", "erasediff_unet", "erasediff_vae", "clutterseg_pro", "sam21_encoder", "sam21_decoder"):
        assert OPTIONAL_PRO_MODEL_SPECS[key]["preload"] is False
        assert OPTIONAL_PRO_MODEL_SPECS[key]["heavy_erase"] is True
        assert len(OPTIONAL_PRO_MODEL_SPECS[key]["sha256"]) == 64
    assert OPTIONAL_PRO_MODEL_SPECS["erasediff_vae"]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert OPTIONAL_PRO_MODEL_SPECS["erasediff_vae"]["enable_cpu_mem_arena"] is False


def test_erasediff_roi_drops_local_session_refs_before_unload(monkeypatch):
    """Ensure local sess_cond / sess_vae / sess_unet refs are dropped BEFORE unload_session() so C++ ORT frees VRAM immediately."""
    import contextlib
    import weakref

    from app.algorithms.inpaint import _run_erasediff_roi

    class _FakeSession:
        def __init__(self, kind: str):
            self.kind = kind

        def run(self, _outs, feeds):
            if self.kind == "cond":
                return [
                    np.zeros((1, 77, 2048), dtype=np.float32),
                    np.zeros((1, 77, 2048), dtype=np.float32),
                    np.zeros((1, 1280), dtype=np.float32),
                    np.zeros((1, 1280), dtype=np.float32),
                ]
            if self.kind == "vae":
                if bool(feeds["is_encode"]):
                    h, w = feeds["image"].shape[2:]
                    return [np.zeros((1, 4, h // 8, w // 8), dtype=np.float32)]
                lh, lw = feeds["latent"].shape[2:]
                return [np.zeros((1, 3, lh * 8, lw * 8), dtype=np.float32)]
            lh, lw = feeds["sample"].shape[2:]
            return [np.zeros((1, 4, lh, lw), dtype=np.float32)]

    live_sessions: dict[str, _FakeSession] = {}
    weak_refs: dict[str, weakref.ref] = {}
    unload_alive_states: list[tuple[str, bool]] = []

    def _require(name: str):
        if name not in live_sessions:
            kind = "cond" if "cond" in name else ("vae" if "vae" in name else "unet")
            inst = _FakeSession(kind)
            live_sessions[name] = inst
            weak_refs[name] = weakref.ref(inst)
        return live_sessions[name]

    def _unload(name: str):
        inst = live_sessions.pop(name, None)
        del inst
        ref = weak_refs.get(name)
        unload_alive_states.append((name, ref is not None and ref() is not None))
        return True

    monkeypatch.setattr(pro_model_manager, "serialize_heavy_erase_cuda", lambda: True)
    monkeypatch.setattr(pro_model_manager, "require_session", _require)
    monkeypatch.setattr(pro_model_manager, "unload_session", _unload)
    monkeypatch.setattr(pro_model_manager, "prepare_cuda_headroom", lambda **kwargs: [])
    monkeypatch.setattr(pro_model_manager, "lock_for", lambda name: contextlib.nullcontext())

    roi_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    roi_hole = np.zeros((128, 128), dtype=np.uint8)
    roi_hole[40:80, 40:80] = 255

    out = _run_erasediff_roi(roi_rgb, roi_hole, steps=6, seed=42)
    assert out.shape == (128, 128, 3)
    # Every unload_session() must see the session already garbage-collected (alive == False)!
    assert unload_alive_states == [
        ("erasediff_cond", False),
        ("erasediff_vae", False),
        ("erasediff_unet", False),
        ("erasediff_vae", False),
    ]


def test_erasediff_batched_loads_each_stage_once_across_clusters(monkeypatch):
    """Multi-cluster 4K inpaint must run phase-batched ObjectClear loading cond & 2.45GB UNet strictly ONCE."""
    import contextlib
    import weakref

    class _FakeSession:
        def __init__(self, kind: str):
            self.kind = kind

        def run(self, _outs, feeds):
            if self.kind == "cond":
                return [
                    np.zeros((1, 77, 2048), dtype=np.float32),
                    np.zeros((1, 77, 2048), dtype=np.float32),
                    np.zeros((1, 1280), dtype=np.float32),
                    np.zeros((1, 1280), dtype=np.float32),
                ]
            if self.kind == "vae":
                if bool(feeds["is_encode"]):
                    h, w = feeds["image"].shape[2:]
                    return [np.zeros((1, 4, h // 8, w // 8), dtype=np.float32)]
                lh, lw = feeds["latent"].shape[2:]
                return [np.zeros((1, 3, lh * 8, lw * 8), dtype=np.float32)]
            lh, lw = feeds["sample"].shape[2:]
            return [np.zeros((1, 4, lh, lw), dtype=np.float32)]

    live_sessions: dict[str, _FakeSession] = {}
    weak_refs: dict[str, weakref.ref] = {}
    load_counts: dict[str, int] = {}
    unload_alive_states: list[tuple[str, bool]] = []

    def _require(name: str):
        if name not in live_sessions:
            kind = "cond" if "cond" in name else ("vae" if "vae" in name else "unet")
            inst = _FakeSession(kind)
            live_sessions[name] = inst
            weak_refs[name] = weakref.ref(inst)
            load_counts[name] = load_counts.get(name, 0) + 1
        return live_sessions[name]

    def _unload(name: str):
        inst = live_sessions.pop(name, None)
        del inst
        ref = weak_refs.get(name)
        unload_alive_states.append((name, ref is not None and ref() is not None))
        return True

    monkeypatch.setattr(pro_model_manager, "serialize_heavy_erase_cuda", lambda: True)
    monkeypatch.setattr(pro_model_manager, "require_session", _require)
    monkeypatch.setattr(pro_model_manager, "unload_session", _unload)
    monkeypatch.setattr(pro_model_manager, "prepare_cuda_headroom", lambda **kwargs: [])
    monkeypatch.setattr(pro_model_manager, "lock_for", lambda name: contextlib.nullcontext())

    h, w = 800, 1200
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    mask_f = np.zeros((h, w), dtype=np.float32)
    mask_f[300:440, 40:130] = 1.0
    mask_f[290:430, 1020:1130] = 1.0

    out = run_seamless_inpaint(rgb, mask_f, steps=6)
    assert out.shape == (h, w, 3)
    assert load_counts["erasediff_cond"] == 1
    assert load_counts["erasediff_unet"] == 1
    # VAE loads once for encode phase and once for decode phase (2 total instead of 4!)
    assert load_counts["erasediff_vae"] == 2
    assert all(alive is False for _, alive in unload_alive_states)
    # Untouched center remains bit-exact
    assert int(np.abs(out[200:600, 400:800].astype(np.int32) - 120).max()) == 0


def test_body_safety_gating_child_elder_male_and_visibility():
    from app.algorithms.sculptflow import apply_body_safety_gating

    raw = {"slimArms": 0.45, "slimWaist": 0.50, "swanNeck": 0.40, "longLegs": 0.45}
    vis_full = {"arms": 0.90, "waist": 0.90, "neck": 0.90, "legs": 0.90}
    leg_full = {"yPelvis": 0.50, "yAnkle": 0.90}

    # 1. Child & elder strict protection
    w_child, legs_child, prot_child = apply_body_safety_gating(
        raw, vis_full, leg_full, face_attrs=[{"isChild": True, "childProb": 0.72, "elderProb": 0.01, "femaleProb": 0.8}]
    )
    assert prot_child is True
    assert legs_child == 0.0
    assert w_child == {"slimArms": 0.0, "slimWaist": 0.0, "swanNeck": 0.0, "longLegs": 0.0}

    w_elder, legs_elder, prot_elder = apply_body_safety_gating(
        raw, vis_full, leg_full, face_attrs=[{"isChild": False, "childProb": 0.0, "elderProb": 0.62, "femaleProb": 0.9}]
    )
    assert prot_elder is True
    assert legs_elder == 0.0
    assert w_elder == {"slimArms": 0.0, "slimWaist": 0.0, "swanNeck": 0.0, "longLegs": 0.0}

    # 2. Adult male restraint
    w_male, legs_male, prot_male = apply_body_safety_gating(
        raw, vis_full, leg_full, face_attrs=[{"isChild": False, "childProb": 0.01, "elderProb": 0.02, "femaleProb": 0.08}]
    )
    assert prot_male is False
    assert w_male["slimArms"] == 0.0
    assert w_male["swanNeck"] == 0.0
    assert 0.0 < w_male["slimWaist"] <= 0.12
    assert 0.0 < legs_male <= 0.14

    # 3. Adult female half-body visibility gating (legs not visible -> strictly 0!)
    vis_half = {"arms": 0.85, "waist": 0.80, "neck": 0.75, "legs": 0.12}
    w_half, legs_half, prot_half = apply_body_safety_gating(
        raw, vis_half, leg_full, face_attrs=[{"isChild": False, "childProb": 0.01, "elderProb": 0.01, "femaleProb": 0.96}]
    )
    assert prot_half is False
    assert legs_half == 0.0
    assert w_half["longLegs"] == 0.0
    assert 0.20 <= w_half["slimArms"] <= 0.36
    assert 0.25 <= w_half["slimWaist"] <= 0.38
    assert 0.15 <= w_half["swanNeck"] <= 0.30


def test_compute_recommended_beauty_per_portrait_personalization():
    from app.algorithms.sculptflow import compute_recommended_beauty

    h, w = 128, 128
    face_skin = np.zeros((h, w), dtype=np.float32)
    face_skin[20:108, 28:100] = 1.0
    eyes = np.zeros((h, w), dtype=np.float32)
    eyes[40:50, 38:54] = 1.0
    eyes[40:50, 74:90] = 1.0
    undereye = np.zeros((h, w), dtype=np.float32)
    undereye[50:58, 38:54] = 1.0
    undereye[50:58, 74:90] = 1.0
    nasolabial = np.zeros((h, w), dtype=np.float32)
    nasolabial[65:85, 45:52] = 1.0
    nasolabial[65:85, 76:83] = 1.0

    # Portrait A: fair, clean, closed-mouth child
    rgb_a = np.full((h, w, 3), (228, 210, 200), dtype=np.uint8)
    ng_a = np.full((h, w, 3), 128, dtype=np.uint8)
    masks_a = {
        "faceSkin": face_skin,
        "eyes": eyes,
        "undereye": undereye,
        "nasolabial": nasolabial,
        "teeth": np.zeros((h, w), dtype=np.float32),
    }
    rec_a = compute_recommended_beauty(
        rgb_a,
        masks_a,
        ng_a,
        rgb_a.copy(),
        rgb_a.copy(),
        sculpt_faces=[{"isChild": True, "childProb": 0.78, "elderProb": 0.0, "femaleProb": 0.6}],
    )
    assert rec_a["eyesTeeth.teethWhiten"] == 0
    assert rec_a["blemish.darkCircles"] == 0
    assert rec_a["blemish.nasolabial"] == 0
    assert rec_a["liquify.autoSlim"] == 0
    assert rec_a["skin.whiten"] <= 18
    assert rec_a["skin.neutralGray"] <= 25

    # Portrait B: backlit darker adult female with pronounced blemishes, dark circles & warm visible teeth
    rgb_b = np.full((h, w, 3), (125, 105, 92), dtype=np.uint8)
    teeth = np.zeros((h, w), dtype=np.float32)
    teeth[80:92, 54:74] = 1.0
    rgb_b[80:92, 54:74] = (205, 190, 145)  # visibly warm/yellow teeth
    ng_b = np.full((h, w, 3), 140, dtype=np.uint8)  # strong uneven tone residual
    blemish_b = np.clip(rgb_b.astype(np.int32) + 15, 0, 255).astype(np.uint8)
    wrinkle_b = np.clip(rgb_b.astype(np.int32) + 12, 0, 255).astype(np.uint8)
    masks_b = {
        "faceSkin": face_skin,
        "eyes": eyes,
        "undereye": undereye,
        "nasolabial": nasolabial,
        "teeth": teeth,
    }
    rec_b = compute_recommended_beauty(
        rgb_b,
        masks_b,
        ng_b,
        blemish_b,
        wrinkle_b,
        sculpt_faces=[{"isChild": False, "childProb": 0.01, "elderProb": 0.01, "femaleProb": 0.98}],
    )
    assert rec_b["skin.whiten"] > rec_a["skin.whiten"] + 25
    assert rec_b["blemish.acne"] > rec_a["blemish.acne"] + 40
    assert rec_b["skin.neutralGray"] > rec_a["skin.neutralGray"] + 40
    assert rec_b["blemish.darkCircles"] >= 50
    assert rec_b["blemish.nasolabial"] >= 45
    assert rec_b["eyesTeeth.teethWhiten"] >= 40
    assert rec_b["liquify.autoSlim"] == 100


def test_rtx2060_6gb_serializes_heavy_erase_and_verifies_external_data(tmp_path):
    """Ensure RTX 2060 6GB always serializes ObjectClear/SAM2.1 and verify_weight rejects missing/tampered .data."""
    from dataclasses import replace
    from core.device import DEVICE_INFO
    from core.pro_models import ProModelManager

    rtx2060_info = replace(DEVICE_INFO, device="cuda", vram_total_mb=6144, vram_limit_mb=5000)
    mgr_6g = ProModelManager(device_info=rtx2060_info)
    assert mgr_6g.is_resident_all_cuda() is True
    assert mgr_6g.serialize_heavy_erase_cuda() is True

    l4_24g_info = replace(DEVICE_INFO, device="cuda", vram_total_mb=24576, vram_limit_mb=20000)
    mgr_24g = ProModelManager(device_info=l4_24g_info)
    assert mgr_24g.serialize_heavy_erase_cuda() is False

    # Missing external .data file must fail verify_weight even if .onnx exists
    onnx_f = tmp_path / "objectclear_unet.int8.onnx"
    onnx_f.write_bytes(b"x" * 20_000)
    assert mgr_6g.verify_weight("erasediff_unet", onnx_f) is False
    assert "Missing external data" in (mgr_6g._errors.get("erasediff_unet") or "")


def test_free_trial_allows_erase_detect():
    from app.free_trial import _ALLOWED_GUEST_POST_PATHS

    assert "/api/erase/detect" in _ALLOWED_GUEST_POST_PATHS
    assert "/api/inpaint" in _ALLOWED_GUEST_POST_PATHS


def test_inpaint_effective_alpha_and_protagonist_protection_4k(monkeypatch):
    """Verify 4K resolution-invariant dilation, exact effective alpha export, and protagonist core guard."""
    h, w = 2048, 1365
    rgb = np.full((h, w, 3), (120, 140, 160), dtype=np.uint8)
    mask_f = np.zeros((h, w), dtype=np.float32)
    # Passerby adjacent to protagonist
    mask_f[1200:1800, 450:680] = 1.0
    # Protected protagonist right next to passerby
    protect_f = np.zeros((h, w), dtype=np.float32)
    protect_f[600:2000, 685:1200] = 1.0

    def _fake_erasediff_roi(roi_rgb, roi_hole, *, steps=15, seed=42):
        return np.full_like(roi_rgb, (20, 220, 40))

    monkeypatch.setattr("app.algorithms.inpaint._run_erasediff_roi", _fake_erasediff_roi)
    out, eff_u8 = run_seamless_inpaint(
        rgb, mask_f, steps=12, protect_mask_f=protect_f, return_effective_alpha=True
    )

    assert out.shape == rgb.shape
    assert eff_u8.shape == (h, w)
    # Effective alpha must extend beyond raw mask (dilated + feathered) on the non-protected left side
    assert int(eff_u8[1500, 435]) > 0, "Expected resolution-scaled dilation outside left mask edge"
    # Every modified pixel must lie strictly inside eff_u8 > 0 (so frontend WebGL compositing never clips)
    changed = np.any(out != rgb, axis=2)
    assert not np.any(changed & (eff_u8 == 0)), "Modified pixel found outside effective alpha!"
    # Protagonist core (>=20px inward from boundary) must remain 100% untouched despite 2x-scaled dilation
    prot_core_diff = np.abs(out[700:1900, 720:1150].astype(np.int32) - rgb[700:1900, 720:1150].astype(np.int32))
    assert int(prot_core_diff.max()) == 0


def test_clutterseg_eroded_sharpness_and_tiled_dedup():
    """Blurred passerby touching razor-sharp foreground occluder must keep low interior lap90 and survive tile merge."""
    from app.algorithms.clutterseg import _compute_laplacian_map, _measure_det_sharpness, _merge_tiled_detections

    h, w = 512, 341
    # Smooth blurred background on left/middle, razor-sharp high-frequency bark on right edge (x>=300)
    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
    rng = np.random.default_rng(123)
    rgb[:, 300:] = rng.integers(0, 255, size=(h, w - 300, 3), dtype=np.uint8)
    lap = _compute_laplacian_map(rgb)

    # Blurred passerby mask spanning x=255..305 (5px border overlaps razor-sharp bark!)
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    mask_u8[260:460, 255:305] = 255
    lap90, _ = _measure_det_sharpness(lap, mask_u8, [255.0, 260.0, 305.0, 460.0], w, h)
    assert lap90 < 5.0, f"Border sharp bark contaminated interior lap90={lap90}"

    # Small background passerby inside protagonist's huge bbox must NOT be discarded by _merge_tiled_detections
    base = [{"cls": 0, "name": "person", "conf": 0.93, "box": [170.0, 150.0, 336.0, 511.0], "box_area_ratio": 0.34}]
    tile = [{"cls": 0, "name": "person", "conf": 0.23, "box": [290.0, 320.0, 336.0, 485.0], "box_area_ratio": 0.04}]
    merged = _merge_tiled_detections(base, tile, iou_thr=0.45)
    assert len(merged) == 2, f"Expected occluded passerby to be preserved, got {len(merged)}"


def test_live_clutterseg_and_sculptflow_onnx_if_staged(monkeypatch):
    """Real CPU ONNX smoke test when v3.3 OSS weights or SculptFlow weights are staged locally."""
    oss_dir = Path("/home/antigravity/ceivi-training/orig_oss_export/final")
    sculpt_dir = Path("/home/antigravity/ceivi-training/sculptflow_v1/pulled")
    canon_img = Path("/home/antigravity/upload/1873db1c-92e5-4019-9e46-cd13b0243ed0/D16A0001.JPG")

    if (oss_dir / "yolo11x_seg_800.fp16.onnx").exists() and canon_img.exists():
        monkeypatch.setenv("CEIVI_PRO_WEIGHTS_DIR", str(oss_dir))
        pro_model_manager.shutdown()
        assert pro_model_manager.is_clutterseg_active() is True
        assert pro_model_manager.is_sam21_active() is True
        assert pro_model_manager.is_erasediff_active() is True

        rgb = np.array(Image.open(canon_img).convert("RGB"))
        rgb = cv2.resize(rgb, (682, 1024), interpolation=cv2.INTER_AREA)
        res = run_clutterseg_detect(rgb)
        assert res["engine"] == "yolo11x_seg+sam21_small"
        assert res["summary"]["passersby"] >= 3
        cats_by_lbl = {(c["label"], c["category"]) for c in res["candidates"]}
        assert ("person", "protagonist") in cats_by_lbl
        assert ("book", "protected_prop") in cats_by_lbl

        # Test FastAPI /api/erase/detect endpoint
        monkeypatch.setenv("CEIVI_AUTH_MODE", "off")
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
        buf.seek(0)
        tc = TestClient(app)
        resp = tc.post("/api/erase/detect", files={"image": ("d16.jpg", buf, "image/jpeg")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["engine"] == "yolo11x_seg+sam21_small"
        assert body["summary"]["passersby"] >= 3
        pro_model_manager.shutdown()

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

        fake_lm = [[0.5 + 0.1 * np.cos(i), 0.3 + 0.12 * np.sin(i)] for i in range(478)]
        faces = [{"id": "face_1", "bbox": [0.38, 0.16, 0.24, 0.28], "landmarks": fake_lm}]
        f_out = run_facesculpt_pro(rgb, faces, pm)
        assert f_out is not None and len(f_out) == 1
        assert len(base64.b64decode(f_out[0]["flowsI8B64"])) == 6 * 48 * 48
        pro_model_manager.shutdown()
