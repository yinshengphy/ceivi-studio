"""RetouchFormer (optional deep retouch) tests.

* Pure-numpy/OpenCV unit tests (always run): FFHQ similarity alignment, align -> inverse-warp round trip,
  and the mask-guided low-frequency fusion math driven by a fake ONNX session.
* API plumbing tests with stubbed pipeline stages (no weights needed).
* A real-model smoke test that is skipped when the exported ONNX is absent.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import main as main_mod  # noqa: E402
from app.algorithms import retouchformer_skin as rs  # noqa: E402
from core.device import DEVICE_INFO, required_model_names_for_device  # noqa: E402
from core.model_manager import model_manager  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _face_dict(points_px: np.ndarray, w: int, h: int) -> Dict[str, Any]:
    names = ("leftEye", "rightEye", "noseTip", "mouthLeft", "mouthRight")
    kp = {n: [float(p[0]) / w, float(p[1]) / h] for n, p in zip(names, points_px)}
    xs, ys = points_px[:, 0] / w, points_px[:, 1] / h
    return {"id": "face_1", "bbox": [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()], "keyPoints": kp}


def _synthetic_scene(w: int = 760, h: int = 900):
    """Smooth synthetic portrait-like image + 5 face anchor points (rotated, scaled template)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [
            0.55 + 0.25 * np.sin(xx / 97.0) * np.cos(yy / 131.0),
            0.45 + 0.20 * np.cos(xx / 73.0 + 0.3),
            0.40 + 0.20 * np.sin(yy / 59.0 - 0.7),
        ],
        axis=2,
    ).astype(np.float32)
    ang = np.deg2rad(12.0)
    s = 0.85
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * s
    pts = (rs.FFHQ_TEMPLATE_512 - 256.0) @ rot.T + np.array([w * 0.5, h * 0.45])
    return img, pts


class FakeSession:
    """Mimics an onnxruntime.InferenceSession for the exported RetouchFormer graph."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    class _IO:
        def __init__(self, name):
            self.name = name

    def get_inputs(self):
        return [self._IO("input")]

    def get_outputs(self):
        return [self._IO("retouched"), self._IO("imperfection_mask"), self._IO("blemish_map")]

    def run(self, names, feeds):
        self.calls += 1
        x = feeds["input"]
        assert x.shape == (1, 3, 512, 512) and x.dtype == np.float32
        assert -1.001 <= float(x.min()) and float(x.max()) <= 1.001
        ret, imp, ble = self.fn(x)
        outs = {"retouched": ret, "imperfection_mask": imp, "blemish_map": ble}
        return [outs[n] for n in names]


def _full_skin_masks(h: int, w: int, skin_box=None) -> Dict[str, np.ndarray]:
    skin = np.zeros((h, w), np.float32)
    if skin_box is None:
        skin[:] = 1.0
    else:
        x0, y0, x1, y1 = skin_box
        skin[y0:y1, x0:x1] = 1.0
    zeros = np.zeros((h, w), np.float32)
    return {"faceSkin": skin, "skin": skin, "eyes": zeros, "eyebrows": zeros, "lips": zeros, "teeth": zeros, "hair": zeros}


# ---------------------------------------------------------------------------
# 1. Alignment
# ---------------------------------------------------------------------------
def test_similarity_transform_recovers_known_matrix():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 500, size=(5, 2))
    ang, s, t = np.deg2rad(-23.0), 1.7, np.array([31.0, -12.5])
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = s * src @ rot.T + t
    m = rs.similarity_transform(src, dst)
    np.testing.assert_allclose(m[:, :2], s * rot, atol=1e-9)
    np.testing.assert_allclose(m[:, 2], t, atol=1e-7)
    assert abs(rs.matrix_scale(m) - s) < 1e-9


def test_alignment_maps_points_onto_ffhq_template():
    img, pts = _synthetic_scene()
    h, w = img.shape[:2]
    face = _face_dict(pts, w, h)
    p5 = rs.face_five_points(face, w, h)
    np.testing.assert_allclose(p5, pts, atol=0.01)
    m = rs.alignment_matrix(p5)
    mapped = np.hstack([p5, np.ones((5, 1))]) @ m.T
    np.testing.assert_allclose(mapped, rs.FFHQ_TEMPLATE_512, atol=1e-6)


def test_face_five_points_landmark_fallback():
    lm = [[0.5, 0.5]] * 478
    lm = [list(p) for p in lm]
    lm[468], lm[473], lm[1], lm[61], lm[291] = [0.4, 0.4], [0.6, 0.4], [0.5, 0.5], [0.42, 0.6], [0.58, 0.6]
    p5 = rs.face_five_points({"landmarks": lm}, 1000, 800)
    np.testing.assert_allclose(p5[0], [400.0, 320.0])
    np.testing.assert_allclose(p5[4], [580.0, 480.0])
    assert rs.face_five_points({"landmarks": lm[:100]}, 100, 100) is None


def test_align_inverse_warp_round_trip_is_identity_inside_crop():
    img, pts = _synthetic_scene()
    h, w = img.shape[:2]
    m = rs.alignment_matrix(pts)
    aligned = rs.warp_to_aligned(img, m)
    assert aligned.shape == (512, 512, 3)
    border = rs.cosine_border_weight(512, 0.10)
    stack = np.concatenate([aligned * border[:, :, None], border[:, :, None]], axis=2)
    back, roi = rs.warp_from_aligned(stack, m, w, h)
    assert roi is not None
    x0, y0, x1, y1 = roi
    wgt = back[:, :, 3]
    inner = wgt > 0.999  # strictly inside the un-feathered crop area
    assert inner.sum() > 20000
    rec = back[:, :, :3][inner] / wgt[inner][:, None]
    orig = img[y0:y1, x0:x1][inner]
    err = np.abs(rec - orig)
    assert float(err.max()) < 2.0 / 255.0, float(err.max())
    assert float(err.mean()) < 0.25 / 255.0


# ---------------------------------------------------------------------------
# 2. Fusion math (fake session)
# ---------------------------------------------------------------------------
def _identity_model(x):
    ones = np.ones((1, 1, 512, 512), np.float32)
    return x.copy(), ones, ones


def _shift_model(delta: float, mask_value: float = 1.0):
    def fn(x):
        m = np.full((1, 1, 512, 512), mask_value, np.float32)
        return np.clip(x + 2.0 * delta, -1.0, 1.0), m, m

    return fn


def _scene_u8():
    img, pts = _synthetic_scene()
    h, w = img.shape[:2]
    base = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    return base, _face_dict(pts, w, h)


def test_fusion_identity_model_is_noop():
    base, face = _scene_u8()
    h, w = base.shape[:2]
    sess = FakeSession(_identity_model)
    res = rs.run_retouchformer_fusion(base, [face], _full_skin_masks(h, w), strength=1.0, session=sess)
    assert sess.calls == 1 and res.faces_processed == 1
    assert int(np.abs(res.rgb.astype(int) - base.astype(int)).max()) <= 1


def test_fusion_strength_zero_skips_model():
    base, face = _scene_u8()
    h, w = base.shape[:2]
    sess = FakeSession(_shift_model(0.1))
    res = rs.run_retouchformer_fusion(base, [face], _full_skin_masks(h, w), strength=0.0, session=sess)
    assert sess.calls == 0
    assert np.array_equal(res.rgb, base)
    assert res.info.get("skipped") == "zero_strength"


def test_fusion_shift_is_gated_by_skin_mask_and_strength():
    base, face = _scene_u8()
    h, w = base.shape[:2]
    p5 = rs.face_five_points(face, w, h)
    cx, cy = p5[:, 0].mean(), p5[:, 1].mean()
    # skin only on the left half of the face region
    box = (int(cx - 150), int(cy - 150), int(cx), int(cy + 150))
    masks = _full_skin_masks(h, w, skin_box=box)
    delta = 0.10
    out = {}
    for s in (0.5, 1.0):
        res = rs.run_retouchformer_fusion(base, [face], masks, strength=s, session=FakeSession(_shift_model(delta)))
        out[s] = res
        diff = res.rgb.astype(np.float32) - base.astype(np.float32)
        # deep inside the skin box: ~ alpha * delta (low-frequency residual of a constant shift = shift)
        core = diff[box[1] + 40: box[3] - 40, box[0] + 40: box[2] - 40]
        expected = rs.FusionParams(strength=s).alpha() * delta * 255.0
        assert abs(float(np.median(core)) - expected) < 0.12 * expected + 1.0, (s, float(np.median(core)), expected)
        # outside skin: untouched
        outside = np.ones((h, w), bool)
        outside[box[1] - 10: box[3] + 10, box[0] - 10: box[2] + 10] = False
        assert int(np.abs(diff[outside]).max()) <= 1
        assert res.applied_gate.shape == (h, w) and res.imperfection_mask.shape == (h, w)
        assert float(res.applied_gate[outside].max()) < 1e-3
    assert out[1.0].applied_gate.max() > out[0.5].applied_gate.max()


def test_fusion_zero_imperfection_mask_means_no_change():
    base, face = _scene_u8()
    h, w = base.shape[:2]
    res = rs.run_retouchformer_fusion(
        base, [face], _full_skin_masks(h, w), strength=1.0, session=FakeSession(_shift_model(0.1, mask_value=0.0))
    )
    assert int(np.abs(res.rgb.astype(int) - base.astype(int)).max()) <= 1


def test_fusion_does_not_transfer_high_frequency():
    base, face = _scene_u8()
    h, w = base.shape[:2]

    def hf_model(x):
        yy, xx = np.mgrid[0:512, 0:512]
        checker = ((xx + yy) % 2).astype(np.float32) * 2.0 - 1.0  # 1px pattern (pores/hair scale)
        ones = np.ones((1, 1, 512, 512), np.float32)
        return np.clip(x + 0.3 * checker[None, None], -1, 1), ones, ones

    res = rs.run_retouchformer_fusion(base, [face], _full_skin_masks(h, w), strength=1.0, session=FakeSession(hf_model))
    diff = np.abs(res.rgb.astype(int) - base.astype(int))
    assert int(diff.max()) <= 3, int(diff.max())  # +-0.15 (38 levels) of 1px texture is filtered out


def test_lowfreq_residual_and_gate_math():
    rng = np.random.default_rng(1)
    inp = rng.uniform(0.2, 0.8, size=(64, 64, 3)).astype(np.float32)
    ret = inp + 0.5  # large constant shift is clamped to residual_limit
    r = rs.lowfreq_residual(inp, ret, sigma=2.6, limit=0.22)
    assert np.allclose(r, 0.22, atol=1e-5)
    p = rs.FusionParams(strength=1.0, mask_dilate_px=0, mask_feather_sigma=0)
    imp = np.zeros((32, 32), np.float32)
    imp[:, 16:] = 1.0
    g = rs.gate_from_masks(imp, None, p)
    assert float(g[:, :16].max()) == 0.0 and abs(float(g[:, 16:].min()) - p.alpha()) < 1e-6
    # thresholds / alpha are monotonic in strength
    assert rs.FusionParams(strength=0.2).threshold() > rs.FusionParams(strength=0.8).threshold()
    assert rs.FusionParams(strength=0.2).alpha() < rs.FusionParams(strength=0.8).alpha()


def test_neutral_gray_soft_light_identity():
    rgb = np.random.default_rng(2).integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    gray = np.full_like(rgb, 128)
    assert int(np.abs(rs.apply_neutral_gray(rgb, gray).astype(int) - rgb.astype(int)).max()) <= 1


def test_fusion_tiny_face_skips_before_loading_model(monkeypatch):
    base = np.full((180, 270, 3), 120, dtype=np.uint8)
    # Inter-ocular distance ~13px (< ~21px => matrix_scale > 6.0)
    tiny_face = {
        "keyPoints": {
            "leftEye": [0.48, 0.42],
            "rightEye": [0.53, 0.42],
            "noseTip": [0.505, 0.46],
            "mouthLeft": [0.485, 0.50],
            "mouthRight": [0.525, 0.50],
        }
    }

    def _forbid_load(name):
        raise AssertionError(f"require_model({name!r}) must not be called when all faces are too small")

    monkeypatch.setattr(rs.model_manager, "require_model", _forbid_load)
    res = rs.run_retouchformer_fusion(base, [tiny_face], _full_skin_masks(180, 270), strength=0.6, session=None)
    assert res.faces_processed == 0
    assert res.info.get("skipped") == "face_too_small"
    assert res.info.get("skippedTooSmall") == 1
    assert np.array_equal(res.rgb, base)


def test_fusion_unaligned_face_skips_before_loading_model(monkeypatch):
    base = np.full((320, 320, 3), 120, dtype=np.uint8)
    broken_face = {"id": "face_1", "keyPoints": {}, "landmarks": []}

    def _forbid_load(name):
        raise AssertionError(f"require_model({name!r}) must not be called when no face can be aligned")

    monkeypatch.setattr(rs.model_manager, "require_model", _forbid_load)
    res = rs.run_retouchformer_fusion(base, [broken_face], _full_skin_masks(320, 320), strength=0.6, session=None)
    assert res.faces_processed == 0
    assert res.info.get("skipped") == "no_aligned_faces"


def test_extract_uncovered_face_rois_targets_only_missed_faces():
    from app.algorithms.portrait import _extract_uncovered_face_rois

    h, w = 682, 1024
    mask = np.zeros((h, w), dtype=np.float32)
    # Face A (already covered by full-frame detection) around (250, 220)
    mask[180:260, 210:290] = 1.0
    # Face B (missed by full-frame detection) around (610, 200)
    mask[165:235, 575:645] = 1.0

    existing = [[(215 / w, 185 / h), (285 / w, 255 / h)]]
    rois = _extract_uncovered_face_rois(mask, existing, w, h)
    assert len(rois) == 1
    rx0, ry0, rx1, ry1 = rois[0]
    assert rx0 < 575 and rx1 > 645 and ry0 < 165 and ry1 > 235
    assert (rx1 - rx0) >= 160 and (ry1 - ry0) >= 160


# ---------------------------------------------------------------------------
# 3. Optional-model policy & API plumbing (no weights needed)
# ---------------------------------------------------------------------------
def test_retouchformer_is_optional_and_never_required():
    assert "retouchformer" not in required_model_names_for_device(DEVICE_INFO)
    from app.config import MODEL_SPECS

    spec = MODEL_SPECS["retouchformer"]
    assert spec["optional"] is True and spec["auto_download"] is False and spec["resident"] is False


def test_health_reports_deep_retouch_feature_flag():
    st = model_manager.optional_model_status("retouchformer")
    client = TestClient(main_mod.app)  # no lifespan: does not warm up resident models
    data = client.get("/api/health").json()
    assert data["features"]["deepRetouch"] is bool(st["available"])
    assert "retouchformer" not in data.get("required_models", [])
    assert "retouchformer" not in data.get("missing_required_models", [])
    assert data["optional_models"]["retouchformer"]["available"] is bool(st["available"])
    if not st["weightPresent"]:
        assert data["features"]["deepRetouch"] is False
        assert st["reason"]


def test_parse_deep_options():
    assert main_mod._parse_deep_options(None, None, None) is None
    assert main_mod._parse_deep_options(None, "false", "0.9") is None
    assert main_mod._parse_deep_options(None, "true", None) == 0.6
    assert main_mod._parse_deep_options(None, "1", "0.73") == 0.75  # quantised to 0.05
    assert main_mod._parse_deep_options(None, "on", "7") == 1.0
    with pytest.raises(Exception):
        main_mod._parse_deep_options(None, "true", "abc")
    assert main_mod._portrait_hash(b"x", None) != main_mod._portrait_hash(b"x", 0.6)
    assert main_mod._portrait_hash(b"x", 0.6) != main_mod._portrait_hash(b"x", 0.65)


def _png_bytes(h=96, w=80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 150, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def stubbed_pipeline(monkeypatch, tmp_path):
    """Replace every heavy stage of the portrait pipeline with cheap fakes."""
    from app.cache_store import cache_store

    monkeypatch.setattr(cache_store, "cache_dir", tmp_path)

    def fake_seg(rgb):
        h, w = rgb.shape[:2]
        z = np.zeros((h, w), np.float32)
        return {"hair": z, "person": np.ones((h, w), np.float32)}

    def fake_masks(rgb, faces, **kw):
        h, w = rgb.shape[:2]
        m = _full_skin_masks(h, w)
        m["person"] = np.ones((h, w), np.float32)
        return m

    calls: Dict[str, List[Any]] = {"deep": []}
    stubs = {
        "segment_selfie_multiclass": fake_seg,
        "detect_faces": lambda rgb, hair_mask=None, face_skin_mask=None: [],
        "build_semantic_masks": fake_masks,
        "generate_neutral_gray_delta": lambda rgb, masks, faces: np.full_like(rgb, 128),
        "generate_blemish_delta": lambda rgb, masks, faces, neutral_gray_u8=None: rgb.copy(),
        "generate_wrinkle_delta": lambda rgb, masks, faces: rgb.copy(),
    }
    for k, v in stubs.items():
        if hasattr(main_mod, k):
            monkeypatch.setattr(main_mod, k, v)
    return calls


def test_pipeline_deep_success_adds_assets(monkeypatch, stubbed_pipeline):
    def fake_deep(base_rgb, masks, faces, strength=0.6):
        stubbed_pipeline["deep"].append(strength)
        h, w = base_rgb.shape[:2]
        return rs.DeepRetouchResult(
            rgb=np.clip(base_rgb.astype(int) + 3, 0, 255).astype(np.uint8),
            imperfection_mask=np.full((h, w), 0.5, np.float32),
            applied_gate=np.full((h, w), 0.25, np.float32),
            faces_processed=1,
            timing_ms=1.0,
            info={"strength": strength},
        )

    monkeypatch.setattr(main_mod, "generate_deep_retouch_delta", fake_deep)
    raw = _png_bytes()
    ph = main_mod._portrait_hash(raw, 0.8) + "_t1"
    payload = main_mod._run_portrait_analysis_pipeline(raw, ph, deep_strength=0.8)
    assert stubbed_pipeline["deep"] == [0.8]
    assert payload["deepRetouch"]["applied"] is True and payload["deepRetouch"]["strength"] == 0.8
    assert payload["deltas"]["deepRetouchDelta"].startswith("/api/cache/")
    assert payload["deltas"]["imperfectionMask"].startswith("/api/cache/")
    assert {"neutralGrayDelta", "blemishDelta", "wrinkleDelta"} <= set(payload["deltas"])
    assert "pose" not in payload and "poses" not in payload and "cleanBgPlate" not in payload


def test_pipeline_deep_failure_degrades_and_is_not_cached(monkeypatch, stubbed_pipeline):
    from app.cache_store import cache_store

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(main_mod, "generate_deep_retouch_delta", boom)
    raw = _png_bytes(90, 70)
    ph = main_mod._portrait_hash(raw, 0.6) + "_t2"
    payload = main_mod._run_portrait_analysis_pipeline(raw, ph, deep_strength=0.6)
    assert payload["deepRetouch"]["applied"] is False
    assert "simulated" in payload["deepRetouch"]["reason"]
    assert "deepRetouchDelta" not in payload["deltas"]
    assert cache_store.get_json(f"portrait_{ph}") is None


def test_api_deep_requested_but_unavailable(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_pipeline(raw_bytes, photo_hash, progress_cb=None, deep_strength=None):
        seen["hash"], seen["deep"] = photo_hash, deep_strength
        return {"photoHash": photo_hash, "deltas": {"blemishDelta": "/api/cache/x.jpg"}, "timingMs": 1.0}

    monkeypatch.setattr(main_mod, "_run_portrait_analysis_pipeline", fake_pipeline)
    monkeypatch.setattr(
        model_manager, "optional_model_status", lambda name: {"available": False, "weightPresent": False, "reason": "absent"}
    )
    client = TestClient(main_mod.app)
    raw = _png_bytes(64, 64) + b"\x00unavail"
    resp = client.post(
        "/api/analyze/portrait",
        files={"image": ("p.png", raw, "image/png")},
        data={"deep_retouch": "true", "deep_strength": "0.7"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert seen["deep"] is None  # ran the plain ABPN pipeline
    assert seen["hash"] == main_mod._portrait_hash(raw, None)
    assert body["deepRetouch"] == {
        "requested": True,
        "applied": False,
        "available": False,
        "strength": 0.7,
        "reason": "absent",
    }


def test_api_deep_query_param_routes_strength(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_pipeline(raw_bytes, photo_hash, progress_cb=None, deep_strength=None):
        seen["hash"], seen["deep"] = photo_hash, deep_strength
        return {"photoHash": photo_hash, "deltas": {}, "deepRetouch": {"applied": True}, "timingMs": 1.0}

    monkeypatch.setattr(main_mod, "_run_portrait_analysis_pipeline", fake_pipeline)
    monkeypatch.setattr(
        model_manager, "optional_model_status", lambda name: {"available": True, "weightPresent": True, "reason": None}
    )
    client = TestClient(main_mod.app)
    raw = _png_bytes(64, 64) + b"\x00avail"
    resp = client.post(
        "/api/analyze/portrait?deep_retouch=1&deep_strength=0.4",
        files={"image": ("p.png", raw, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    assert seen["deep"] == 0.4
    assert seen["hash"] == main_mod._portrait_hash(raw, 0.4)


# ---------------------------------------------------------------------------
# 4. CUDA FP16 preference, cuDNN algo search, convert_fp16 guard & CORS
# ---------------------------------------------------------------------------
def test_cudnn_conv_algo_search_config_and_cuda_provider(monkeypatch):
    from core.device import DeviceInfo, get_ort_providers_and_options, resolve_cudnn_conv_algo_search

    monkeypatch.delenv("CEIVI_CUDNN_CONV_ALGO_SEARCH", raising=False)
    monkeypatch.delenv("PIXCAKE_CUDNN_CONV_ALGO_SEARCH", raising=False)
    assert resolve_cudnn_conv_algo_search(fixed_shape=True) == "EXHAUSTIVE"
    assert resolve_cudnn_conv_algo_search(fixed_shape=False) == "HEURISTIC"

    monkeypatch.setenv("CEIVI_CUDNN_CONV_ALGO_SEARCH", "HEURISTIC")
    assert resolve_cudnn_conv_algo_search(fixed_shape=True) == "HEURISTIC"

    cuda_info = DeviceInfo(
        device="cuda",
        requested_device="cuda",
        gpu_name="RTX 2060",
        vram_total_mb=6144,
        vram_limit_mb=4500,
        cpu_ram_limit_mb=2400,
        matting_engine="birefnet_matting",
        face_parsing_engine="easyportrait",
        inpaint_engine="auto",
        strict_no_fallback=True,
        unload_heavy_after_use=False,
        fp16_capable=True,
        ort_available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        active_ort_provider="CUDAExecutionProvider",
    )
    provs = get_ort_providers_and_options(cuda_info, fixed_shape=True)
    assert provs[0][0] == "CUDAExecutionProvider"
    assert provs[0][1]["cudnn_conv_algo_search"] == "HEURISTIC"

    monkeypatch.setenv("CEIVI_CUDNN_CONV_ALGO_SEARCH", "EXHAUSTIVE")
    provs2 = get_ort_providers_and_options(cuda_info, fixed_shape=False)
    assert provs2[0][1]["cudnn_conv_algo_search"] == "EXHAUSTIVE"


def test_retouchformer_cuda_arena_limit_and_exclusive_eviction(monkeypatch, stubbed_pipeline):
    from core import model_manager as mm_mod
    from core.device import DeviceInfo, get_ort_providers_and_options, retouchformer_cuda_limit_mib

    cuda_info = DeviceInfo(
        device="cuda",
        requested_device="cuda",
        gpu_name="RTX 2060",
        vram_total_mb=6144,
        vram_limit_mb=2400,
        cpu_ram_limit_mb=2400,
        matting_engine="modnet",
        face_parsing_engine="easyportrait",
        inpaint_engine="auto",
        strict_no_fallback=True,
        unload_heavy_after_use=True,
        fp16_capable=True,
        ort_available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        active_ort_provider="CUDAExecutionProvider",
    )

    monkeypatch.delenv("CEIVI_RETOUCHFORMER_CUDA_LIMIT_MB", raising=False)
    monkeypatch.delenv("PIXCAKE_RETOUCHFORMER_CUDA_LIMIT_MB", raising=False)
    assert retouchformer_cuda_limit_mib(cuda_info) == 2400

    monkeypatch.setenv("CEIVI_RETOUCHFORMER_CUDA_LIMIT_MB", "3600")
    assert retouchformer_cuda_limit_mib(cuda_info) == 3600
    rf_provs = get_ort_providers_and_options(
        cuda_info,
        model_vram_limit_mb=3112,
        fixed_shape=True,
        arena_limit_mb=retouchformer_cuda_limit_mib(cuda_info),
        cudnn_conv_use_max_workspace=False,
    )
    assert rf_provs[0][1]["gpu_mem_limit"] == 3600 * 1024 * 1024
    assert rf_provs[0][1]["cudnn_conv_use_max_workspace"] == "0"
    # Other models remain strictly bounded by CEIVI_VRAM_LIMIT_MB (2400 MiB)
    other_provs = get_ort_providers_and_options(cuda_info, model_vram_limit_mb=3112, fixed_shape=True)
    assert other_provs[0][1]["gpu_mem_limit"] == 2400 * 1024 * 1024
    assert "cudnn_conv_use_max_workspace" not in other_provs[0][1]

    # Excessive requests are capped at hardware headroom (vram_total_mb - 1200)
    monkeypatch.setenv("CEIVI_RETOUCHFORMER_CUDA_LIMIT_MB", "9000")
    assert retouchformer_cuda_limit_mib(cuda_info) == 4944

    # Exclusive CUDA eviction unloads CUDA residents while keeping CPU MediaPipe residents intact
    mgr = mm_mod.ModelManager(device_info=cuda_info)
    mgr._instances = {
        "mediapipe_face_landmarker": object(),
        "easyportrait_face_parsing": object(),
        "abpn_retouch_generator": object(),
        "retouchformer": object(),
    }
    mgr._providers_used = {
        "mediapipe_face_landmarker": "MediaPipe-XNNPACK-CPU",
        "easyportrait_face_parsing": "CUDAExecutionProvider",
        "abpn_retouch_generator": "CUDAExecutionProvider",
        "retouchformer": "CUDAExecutionProvider",
    }
    evicted = mgr.unload_cuda_models(exclude=("retouchformer",))
    assert set(evicted) == {"easyportrait_face_parsing", "abpn_retouch_generator"}
    assert set(mgr._instances.keys()) == {"mediapipe_face_landmarker", "retouchformer"}

    # 1. When there are NO eligible faces (stubbed detect_faces returns []), CUDA models are NEVER evicted!
    order: List[str] = []
    rewarm_calls: List[List[str]] = []
    monkeypatch.setattr(main_mod, "DEVICE_INFO", cuda_info)
    monkeypatch.setattr(
        main_mod.model_manager,
        "unload_cuda_models",
        lambda exclude=(): order.append("unload") or ["easyportrait_face_parsing"],
    )
    monkeypatch.setattr(
        main_mod.model_manager,
        "schedule_rewarm_residents",
        lambda names: rewarm_calls.append(list(names)) or True,
    )
    monkeypatch.setattr(main_mod, "cuda_free_memory_mib", lambda: order.append("free") or 2000)
    monkeypatch.delenv("CEIVI_RETOUCHFORMER_MIN_FREE_MB", raising=False)
    raw = _png_bytes(80, 64)
    ph_nofaces = main_mod._portrait_hash(raw, 0.6) + "_no_faces"
    payload_nf = main_mod._run_portrait_analysis_pipeline(raw, ph_nofaces, deep_strength=0.6)
    assert order == []
    assert rewarm_calls == []
    assert payload_nf["deepRetouch"]["applied"] is False

    # 2. When an eligible face IS present and free VRAM is tight, evict other CUDA models,
    #    and schedule background re-warm of evicted residents once RetouchFormer finishes/skips.
    monkeypatch.setattr(main_mod, "has_eligible_deep_retouch_faces", lambda *a, **kw: True)
    ph = main_mod._portrait_hash(raw, 0.6) + "_low_vram"
    payload = main_mod._run_portrait_analysis_pipeline(raw, ph, deep_strength=0.6)
    assert order == ["free", "unload", "free"]
    assert rewarm_calls == [["easyportrait_face_parsing"]]
    assert payload["deepRetouch"]["applied"] is False
    assert "显存不足" in payload["deepRetouch"]["reason"]

    # 3. When free VRAM is already ample (>= min_free_mib), core CUDA models are NOT evicted
    order.clear()
    rewarm_calls.clear()
    monkeypatch.setattr(main_mod, "cuda_free_memory_mib", lambda: order.append("free") or 3400)
    monkeypatch.setattr(
        main_mod,
        "generate_deep_retouch_delta",
        lambda base_rgb, masks, faces, strength=0.6: rs.DeepRetouchResult(
            rgb=base_rgb.copy(),
            imperfection_mask=np.zeros(base_rgb.shape[:2], np.float32),
            applied_gate=np.zeros(base_rgb.shape[:2], np.float32),
            faces_processed=1,
            timing_ms=1.0,
        ),
    )
    ph2 = main_mod._portrait_hash(raw, 0.6) + "_ample_vram"
    payload2 = main_mod._run_portrait_analysis_pipeline(raw, ph2, deep_strength=0.6)
    assert order == ["free"]
    assert rewarm_calls == []
    assert payload2["deepRetouch"]["applied"] is True

    # Core-6 CUDA residency: active matting engine (modnet) is resident, unused birefnet is NOT;
    # CEIVI_RESIDENT_ALL=1 also marks retouchformer resident.
    monkeypatch.delenv("CEIVI_RESIDENT_ALL", raising=False)
    assert mgr.is_resident("modnet_portrait_matting") is True
    assert mgr.is_resident("birefnet_matting") is False
    assert mgr.is_resident("abpn_local_detection") is True
    assert mgr.is_resident("abpn_local_inpainting") is True
    assert mgr.is_resident("retouchformer") is False
    monkeypatch.setenv("CEIVI_RESIDENT_ALL", "1")
    assert mgr.is_resident("retouchformer") is True


def test_upgraded_auto_color_returns_10_sliders_and_scene_label():
    from app.algorithms.color_ai import compute_auto_color

    # Simulated slightly green-cast outdoor portrait with bright background
    img = np.full((120, 160, 3), [130, 148, 122], dtype=np.uint8)
    img[30:80, 55:105] = [195, 160, 142]  # skin patch
    res = compute_auto_color(img)
    for key in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "vibrance", "clarity"):
        assert key in res and isinstance(res[key], (int, float))
    assert isinstance(res.get("sceneLabel"), str) and len(str(res["sceneLabel"])) > 0


def test_cuda_fp16_sibling_selection_and_sha_verification(monkeypatch, tmp_path):
    from core import model_manager as mm_mod
    from core.device import DeviceInfo

    cuda_info = DeviceInfo(
        device="cuda",
        requested_device="cuda",
        gpu_name="RTX 2060",
        vram_total_mb=6144,
        vram_limit_mb=4500,
        cpu_ram_limit_mb=2400,
        matting_engine="birefnet_matting",
        face_parsing_engine="easyportrait",
        inpaint_engine="auto",
        strict_no_fallback=True,
        unload_heavy_after_use=False,
        fp16_capable=True,
        ort_available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        active_ort_provider="CUDAExecutionProvider",
    )
    monkeypatch.setattr(mm_mod, "WEIGHTS_DIR", tmp_path)
    mgr = mm_mod.ModelManager(device_info=cuda_info)

    # LaMa is explicitly kept FP32 (FFT ops)
    assert [p.name for p in mgr.weight_candidates("lama_inpaint")] == ["lama_fp32.onnx"]
    # Safe CUDA models prefer <stem>_fp16.onnx when present on CUDA
    assert [p.name for p in mgr.weight_candidates("easyportrait_face_parsing")] == [
        "easyportrait_fpn_r50_512_fp16.onnx",
        "easyportrait_fpn_r50_512.onnx",
    ]

    fp32_file = tmp_path / "easyportrait_fpn_r50_512.onnx"
    fp16_file = tmp_path / "easyportrait_fpn_r50_512_fp16.onnx"
    fp32_file.write_bytes(b"A" * 20_000)
    fp16_file.write_bytes(b"B" * 20_000)
    fp32_sha = mm_mod.compute_file_sha256(fp32_file)
    fp16_sha = mm_mod.compute_file_sha256(fp16_file)

    assert mgr.weight_path("easyportrait_face_parsing") == fp16_file

    # With CEIVI_PREFER_FP16=0, FP32 is selected instead
    monkeypatch.setenv("CEIVI_PREFER_FP16", "0")
    assert mgr.weight_path("easyportrait_face_parsing") == fp32_file
    monkeypatch.setenv("CEIVI_PREFER_FP16", "1")

    # When variants.fp16 is listed in manifest -> SHA-256 is verified strictly (tamper rejected)
    mgr._manifest["easyportrait_face_parsing"] = {
        "filename": fp32_file.name,
        "sha256": fp32_sha,
        "variants": {
            "fp32": {"filename": fp32_file.name, "sha256": fp32_sha},
            "fp16": {"filename": fp16_file.name, "sha256": fp16_sha},
        },
    }
    assert mgr.verify_weight_integrity("easyportrait_face_parsing", fp16_file) is True
    fp16_file.write_bytes(b"C" * 20_000)  # tamper
    assert mgr.verify_weight_integrity("easyportrait_face_parsing", fp16_file) is False

    # When variants.fp16 is NOT in manifest, unpinned sibling is accepted only alongside verified FP32 base
    mgr._manifest["easyportrait_face_parsing"] = {"filename": fp32_file.name, "sha256": fp32_sha}
    mgr._verified_sha256.clear()
    assert mgr.verify_weight_integrity("easyportrait_face_parsing", fp16_file) is True
    fp32_file.unlink()
    assert mgr.verify_weight_integrity("easyportrait_face_parsing", fp16_file) is False


def test_convert_fp16_guard_excludes_lama():
    tools_dir = BACKEND_DIR / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import convert_fp16  # noqa: E402

    assert set(convert_fp16.resolve_target_models(["all"])) == {
        "birefnet_matting",
        "easyportrait_face_parsing",
        "abpn_retouch_generator",
    }
    with pytest.raises(ValueError, match="MUST remain FP32"):
        convert_fp16.resolve_target_models(["lama_inpaint"])


def test_cors_allows_capacitor_and_localhost_origins():
    client = TestClient(main_mod.app)
    for origin in ("capacitor://localhost", "https://localhost", "http://localhost:5173"):
        resp = client.get("/api/health", headers={"Origin": origin})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin


# ---------------------------------------------------------------------------
# 5. Real exported model (skipped when the optional ONNX is absent)
# ---------------------------------------------------------------------------
def _real_weight() -> Path:
    for p in model_manager.weight_candidates("retouchformer"):
        if p.exists():
            return p
    return model_manager.weight_path("retouchformer")


@pytest.mark.skipif(not _real_weight().exists(), reason="optional retouchformer ONNX not exported locally")
def test_real_retouchformer_onnx_smoke():
    import onnxruntime as ort

    path = _real_weight()
    assert model_manager.verify_weight_integrity("retouchformer", path)
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    assert names[:3] == ["retouched", "imperfection_mask", "blemish_map"]
    img, _ = _synthetic_scene(512, 512)
    ret01, imp, ble = rs.run_model(sess, img)
    assert ret01.shape == (512, 512, 3) and imp.shape == (512, 512) and ble.shape == (512, 512)
    assert 0.0 <= float(imp.min()) and float(imp.max()) <= 1.0
    # smooth synthetic input: the retouched output stays close to the input
    assert float(np.abs(ret01 - img).mean()) < 0.08
