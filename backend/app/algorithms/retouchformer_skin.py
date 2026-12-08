"""Optional RetouchFormer (AAAI 2024) deep blemish retouching with mask-guided low-frequency fusion.

RetouchFormer ("Semi-supervised High-Quality Face Retouching Transformer with Prior-Based Selective
Self-Attention", Xue et al., AAAI 2024; weights `Davidscut/RetouchFormer`, MIT) is a 512x512 face model
trained on FFHQ-aligned crops. It is exported offline to ONNX by
`backend/tools/retouchformer/export_onnx.py` and is OPTIONAL: when the weight is absent the feature is
reported unavailable and nothing else in the strict pipeline changes.

The 512px output is never pasted back directly. Instead (per review):

  a. every face is similarity-aligned to the FFHQ 5-point template (eye centres, nose tip, mouth
     corners from the MediaPipe landmarks already computed by the portrait analysis) with a reflect
     border;
  b. RetouchFormer predicts `retouched_512` plus its own imperfection masks (`imperfection_mask` = the
     sigmoid region head, `blemish_map` = the fine L1-regressed intensity head);
  c. only a LOW-FREQUENCY residual  R = G_s(retouched) - G_s(input)  is kept (Gaussian sigma chosen so
     pores, fine hair and lashes are NOT transferred), gated by a soft / thresholded / feathered version
     of the model mask;
  d. R and the mask are inverse-warped to the working resolution, gated again by the semantic skin mask
     minus protected regions (eyes, brows, lips, teeth, hair — the same masks `abpn_skin` uses) and added
     to the ABPN-cleaned base image, so every original high frequency is preserved;
  e. `strength` in [0, 1] drives both the mask threshold and the blend alpha.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.image_utils import feather_mask
from core.model_manager import StrictModelUnavailableError, model_manager

logger = logging.getLogger("ceivi.retouchformer")

MODEL_NAME = "retouchformer"
ALIGN_SIZE = 512

# FFHQ-aligned 5-point template at 512x512 (facexlib / GFPGAN convention; viewer-left eye first):
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float64,
)

# MediaPipe FaceMesh indices used when `keyPoints` are not present (viewer-left first).
_MP_LEFT_EYE_FALLBACK = [33, 133, 159, 145]
_MP_RIGHT_EYE_FALLBACK = [362, 263, 386, 374]
_MP_LEFT_IRIS = 468
_MP_RIGHT_IRIS = 473
_MP_NOSE_TIP = 1
_MP_MOUTH_LEFT = 61
_MP_MOUTH_RIGHT = 291


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FusionParams:
    """Tunable fusion parameters (all spatial values are in 512px aligned space)."""

    strength: float = 0.6
    lowpass_sigma: float = 2.6  # pores (~1-2px @512) & hair strands are removed by this low-pass
    mask_softness: float = 0.12  # half-width of the smoothstep around the threshold
    mask_dilate_px: int = 5  # grow the gate slightly so blemish halos are covered
    mask_feather_sigma: float = 3.0
    blemish_gain: float = 1.25  # blemish_map (fine head) is merged into the region mask with this gain
    residual_limit: float = 0.22  # |R| clamp in [0, 1] units (safety against hallucinations)
    border_ratio: float = 0.10  # cosine feather at the 512 crop border before inverse warp

    def threshold(self) -> float:
        s = float(np.clip(self.strength, 0.0, 1.0))
        return 0.60 - 0.42 * s  # strength 0 -> 0.60 (only confident areas) ... 1 -> 0.18

    def alpha(self) -> float:
        s = float(np.clip(self.strength, 0.0, 1.0))
        return s ** 0.75  # strength 0 -> no-op, 1 -> full residual


# ---------------------------------------------------------------------------
# Alignment helpers (pure numpy / OpenCV — unit tested)
# ---------------------------------------------------------------------------
def _pt_from_landmarks(lm: Sequence[Sequence[float]], idx: int) -> Optional[Tuple[float, float]]:
    if idx < len(lm):
        return float(lm[idx][0]), float(lm[idx][1])
    return None


def _mean_from_landmarks(lm: Sequence[Sequence[float]], indices: Sequence[int]) -> Optional[Tuple[float, float]]:
    pts = [lm[i] for i in indices if i < len(lm)]
    if not pts:
        return None
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


def face_five_points(face: Dict[str, Any], width: int, height: int) -> Optional[np.ndarray]:
    """Return the 5 FFHQ anchor points (pixels, shape [5, 2]) for one analysed face, or None."""
    kp = face.get("keyPoints") or {}
    names = ("leftEye", "rightEye", "noseTip", "mouthLeft", "mouthRight")
    pts: List[Optional[Tuple[float, float]]] = []
    if all(n in kp for n in names):
        pts = [(float(kp[n][0]), float(kp[n][1])) for n in names]
    else:
        lm = face.get("landmarks") or []
        if len(lm) < 300:
            return None
        if len(lm) >= 478:
            le, re_ = _pt_from_landmarks(lm, _MP_LEFT_IRIS), _pt_from_landmarks(lm, _MP_RIGHT_IRIS)
        else:
            le = _mean_from_landmarks(lm, _MP_LEFT_EYE_FALLBACK)
            re_ = _mean_from_landmarks(lm, _MP_RIGHT_EYE_FALLBACK)
        pts = [
            le,
            re_,
            _pt_from_landmarks(lm, _MP_NOSE_TIP),
            _pt_from_landmarks(lm, _MP_MOUTH_LEFT),
            _pt_from_landmarks(lm, _MP_MOUTH_RIGHT),
        ]
    if any(p is None for p in pts):
        return None
    arr = np.array(pts, dtype=np.float64)
    arr[:, 0] *= float(width)
    arr[:, 1] *= float(height)
    return arr


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (rotation + uniform scale + translation, no reflection) src -> dst.

    Umeyama (1991) closed form; deterministic (unlike RANSAC/LMEDS estimators). Returns a 2x3 matrix.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc ** 2).sum() / len(src)
    cov = dc.T @ sc / len(src)
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[1, 1] = -1.0
    rot = u @ s_mat @ vt
    scale = float(np.trace(np.diag(d) @ s_mat) / max(var_s, 1e-12))
    t = mu_d - scale * rot @ mu_s
    return np.hstack([scale * rot, t[:, None]]).astype(np.float64)


def alignment_matrix(points5: np.ndarray, size: int = ALIGN_SIZE) -> np.ndarray:
    """Image -> aligned (size x size) similarity matrix for 5 landmark points."""
    template = FFHQ_TEMPLATE_512 * (float(size) / 512.0)
    return similarity_transform(points5, template)


def matrix_scale(m: np.ndarray) -> float:
    return float(np.sqrt(abs(np.linalg.det(m[:, :2]))))


def warp_to_aligned(img: np.ndarray, m: np.ndarray, size: int = ALIGN_SIZE) -> np.ndarray:
    """Warp image into aligned space with a reflect border (anti-aliased when downscaling)."""
    src = img
    s = matrix_scale(m)
    if s < 0.7:
        # pre-blur to avoid aliasing when the face is much larger than 512px
        sigma = 0.45 * (1.0 / s - 1.0)
        src = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.warpAffine(
        src,
        m.astype(np.float64),
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _roi_for_inverse(m: np.ndarray, width: int, height: int, size: int, pad: int = 2) -> Optional[Tuple[int, int, int, int]]:
    inv = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1]], dtype=np.float64)
    mapped = corners @ inv.T
    x0 = int(np.floor(max(0.0, mapped[:, 0].min()) - pad))
    y0 = int(np.floor(max(0.0, mapped[:, 1].min()) - pad))
    x1 = int(np.ceil(min(float(width), mapped[:, 0].max()) + pad))
    y1 = int(np.ceil(min(float(height), mapped[:, 1].max()) + pad))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def warp_from_aligned(
    arr: np.ndarray, m: np.ndarray, width: int, height: int, size: int = ALIGN_SIZE
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Inverse-warp an aligned-space array back into its ROI of the original image (zero outside)."""
    roi = _roi_for_inverse(m, width, height, size)
    if roi is None:
        shape = (0, 0) + arr.shape[2:]
        return np.zeros(shape, dtype=np.float32), None
    x0, y0, x1, y1 = roi
    inv = cv2.invertAffineTransform(m).astype(np.float64)
    inv[:, 2] -= np.array([x0, y0], dtype=np.float64)
    out = cv2.warpAffine(
        arr.astype(np.float32),
        inv,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if arr.ndim == 3 and out.ndim == 2:
        out = out[:, :, None]
    return out, roi


def cosine_border_weight(size: int = ALIGN_SIZE, border_ratio: float = 0.10) -> np.ndarray:
    b = max(4, int(round(size * border_ratio)))
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, b, dtype=np.float32))).astype(np.float32)
    w = np.ones((size, size), dtype=np.float32)
    w[:b, :] *= ramp[:, None]
    w[-b:, :] *= ramp[::-1, None]
    w[:, :b] *= ramp[None, :]
    w[:, -b:] *= ramp[None, ::-1]
    return w


# ---------------------------------------------------------------------------
# Fusion math (pure numpy — unit tested with a fake session)
# ---------------------------------------------------------------------------
def gate_from_masks(imperfection: np.ndarray, blemish: Optional[np.ndarray], params: FusionParams) -> np.ndarray:
    """Soft, thresholded, feathered gate in [0, alpha] from the model masks (512 space)."""
    m = np.clip(imperfection.astype(np.float32), 0.0, 1.0)
    if blemish is not None:
        m = np.maximum(m, np.clip(blemish.astype(np.float32) * params.blemish_gain, 0.0, 1.0))
    thr = params.threshold()
    lo, hi = thr - params.mask_softness, thr + params.mask_softness
    t = np.clip((m - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    g = t * t * (3.0 - 2.0 * t)  # smoothstep
    if params.mask_dilate_px > 0:
        k = 2 * int(params.mask_dilate_px) + 1
        g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if params.mask_feather_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigmaX=params.mask_feather_sigma, sigmaY=params.mask_feather_sigma)
    return (np.clip(g, 0.0, 1.0) * params.alpha()).astype(np.float32)


def lowfreq_residual(inp01: np.ndarray, ret01: np.ndarray, sigma: float, limit: float) -> np.ndarray:
    """R = G_sigma(retouched) - G_sigma(input), clamped to +-limit (float32, [0,1] units)."""
    lo_in = cv2.GaussianBlur(inp01.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    lo_ret = cv2.GaussianBlur(ret01.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(lo_ret - lo_in, -limit, limit).astype(np.float32)


def fuse_aligned(
    inp01: np.ndarray,
    ret01: np.ndarray,
    imperfection: np.ndarray,
    blemish: Optional[np.ndarray],
    params: FusionParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gated_residual [H,W,3], gate [H,W], soft model mask [H,W]) in aligned space."""
    gate = gate_from_masks(imperfection, blemish, params)
    resid = lowfreq_residual(inp01, ret01, params.lowpass_sigma, params.residual_limit)
    soft = np.clip(imperfection.astype(np.float32), 0.0, 1.0)
    if blemish is not None:
        soft = np.maximum(soft, np.clip(blemish.astype(np.float32) * params.blemish_gain, 0.0, 1.0))
    return resid * gate[:, :, None], gate, soft


def skin_protect_gate(masks: Dict[str, np.ndarray], h: int, w: int) -> np.ndarray:
    """Skin minus protected regions, using the same masks/weights as `abpn_skin`."""
    zeros = np.zeros((h, w), dtype=np.float32)
    protect = feather_mask(
        np.clip(
            masks.get("eyes", zeros) * 1.4
            + masks.get("eyebrows", zeros) * 1.2
            + masks.get("lips", zeros) * 1.3
            + masks.get("teeth", zeros) * 1.4
            + masks.get("hair", zeros) * 1.1,
            0.0,
            1.0,
        ),
        3,
    )
    skin = masks.get("faceSkin")
    if skin is None or float(np.max(skin)) < 0.05:
        skin = masks.get("skin", zeros)
    skin = feather_mask(np.clip(skin.astype(np.float32) * 1.15, 0.0, 1.0), 3)
    return np.clip(skin * (1.0 - protect), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------
def _to_model_input(aligned_u8_or_01: np.ndarray) -> np.ndarray:
    arr = aligned_u8_or_01.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return (arr * 2.0 - 1.0).transpose(2, 0, 1)[None].astype(np.float32)


def run_model(sess: Any, aligned01: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run an ORT-like session -> (retouched01 [512,512,3], imperfection [512,512], blemish|None)."""
    out_names = [o.name for o in sess.get_outputs()]
    wanted = [n for n in ("retouched", "imperfection_mask", "blemish_map") if n in out_names]
    if "retouched" not in wanted or "imperfection_mask" not in wanted:
        wanted = out_names[:3]
    in_name = sess.get_inputs()[0].name
    outs = sess.run(wanted, {in_name: _to_model_input(aligned01)})
    res = dict(zip(wanted, outs))
    ret = res.get("retouched", outs[0])
    imp = res.get("imperfection_mask", outs[1])
    ble = res.get("blemish_map", outs[2] if len(outs) > 2 else None)
    ret01 = np.clip((ret[0].transpose(1, 2, 0).astype(np.float32) + 1.0) * 0.5, 0.0, 1.0)
    imp2 = np.clip(imp[0, 0].astype(np.float32), 0.0, 1.0)
    ble2 = np.clip(ble[0, 0].astype(np.float32), 0.0, 1.0) if ble is not None else None
    return ret01, imp2, ble2


@dataclass
class DeepRetouchResult:
    rgb: np.ndarray  # uint8 [H,W,3]
    imperfection_mask: np.ndarray  # float32 [H,W] in [0,1] (soft model mask x skin gate)
    applied_gate: np.ndarray  # float32 [H,W] in [0,1] (what was actually blended, incl. alpha)
    faces_processed: int = 0
    timing_ms: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)


def _collect_aligned_matrices(h: int, w: int, faces: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], int]:
    """Return (aligned_matrices, skipped_too_small) using pure CPU landmark math (zero GPU/VRAM)."""
    aligned_matrices: List[np.ndarray] = []
    skipped_too_small = 0
    for face in faces:
        pts = face_five_points(face, w, h)
        if pts is None:
            continue
        m = alignment_matrix(pts, ALIGN_SIZE)
        # skip faces that are far too small to benefit (< ~21px inter-ocular => upscale > 6x)
        if matrix_scale(m) > 6.0:
            skipped_too_small += 1
            continue
        aligned_matrices.append(m)
    return aligned_matrices, skipped_too_small


def has_eligible_deep_retouch_faces(
    base_rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    strength: float = 0.6,
    params: Optional[FusionParams] = None,
) -> bool:
    """Fast pure-CPU check: returns True only if RetouchFormer actually has >=1 eligible face to process."""
    p = params or FusionParams(strength=float(np.clip(strength, 0.0, 1.0)))
    if p.alpha() <= 0.0 or not faces:
        return False
    h, w = base_rgb.shape[:2]
    aligned_matrices, _ = _collect_aligned_matrices(h, w, faces)
    return len(aligned_matrices) > 0


def run_retouchformer_fusion(
    base_rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    masks: Dict[str, np.ndarray],
    strength: float = 0.6,
    params: Optional[FusionParams] = None,
    session: Any = None,
) -> DeepRetouchResult:
    """Mask-guided low-frequency RetouchFormer fusion on `base_rgb` (ABPN-cleaned image, uint8 RGB).

    `session` may be injected (tests); otherwise the optional `retouchformer` model is required from
    the ModelManager and released right after use.
    """
    t0 = time.perf_counter()
    params = params or FusionParams(strength=float(np.clip(strength, 0.0, 1.0)))
    h, w = base_rgb.shape[:2]
    base01 = base_rgb.astype(np.float32) / 255.0

    resid_acc = np.zeros((h, w, 3), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    gate_acc = np.zeros((h, w), dtype=np.float32)
    soft_acc = np.zeros((h, w), dtype=np.float32)
    border = cosine_border_weight(ALIGN_SIZE, params.border_ratio)

    processed = 0
    owns_session = session is None
    if params.alpha() <= 0.0 or not faces:
        return DeepRetouchResult(
            rgb=base_rgb.copy(),
            imperfection_mask=np.zeros((h, w), dtype=np.float32),
            applied_gate=np.zeros((h, w), dtype=np.float32),
            faces_processed=0,
            timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            info={"skipped": "no_faces" if not faces else "zero_strength"},
        )

    # Pre-validate face alignment & scale BEFORE loading the heavy GPU model so tiny or
    # unaligned faces skip in <1ms without triggering GPU eviction/reload of RetouchFormer.
    aligned_matrices, skipped_too_small = _collect_aligned_matrices(h, w, faces)

    if not aligned_matrices:
        skip_reason = "face_too_small" if skipped_too_small > 0 else "no_aligned_faces"
        return DeepRetouchResult(
            rgb=base_rgb.copy(),
            imperfection_mask=np.zeros((h, w), dtype=np.float32),
            applied_gate=np.zeros((h, w), dtype=np.float32),
            faces_processed=0,
            timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            info={"skipped": skip_reason, "skippedTooSmall": skipped_too_small},
        )

    try:
        sess = session if session is not None else model_manager.require_model(MODEL_NAME)
        for m in aligned_matrices:
            aligned01 = warp_to_aligned(base01, m, ALIGN_SIZE)
            try:
                if owns_session:
                    with model_manager.lock_for(MODEL_NAME):
                        ret01, imp, ble = run_model(sess, aligned01)
                else:
                    ret01, imp, ble = run_model(sess, aligned01)
            except Exception as exc:  # pragma: no cover - runtime failure path
                raise StrictModelUnavailableError(MODEL_NAME, f"ONNX inference failed: {exc}") from exc

            gated_r, gate, soft = fuse_aligned(aligned01, ret01, imp, ble, params)
            stack = np.concatenate(
                [gated_r * border[:, :, None], (gate * border)[:, :, None], (soft * border)[:, :, None], border[:, :, None]],
                axis=2,
            )
            back, roi = warp_from_aligned(stack, m, w, h, ALIGN_SIZE)
            if roi is None:
                continue
            x0, y0, x1, y1 = roi
            resid_acc[y0:y1, x0:x1] += back[:, :, 0:3]
            gate_acc[y0:y1, x0:x1] += back[:, :, 3]
            soft_acc[y0:y1, x0:x1] += back[:, :, 4]
            weight_acc[y0:y1, x0:x1] += back[:, :, 5]
            processed += 1
    finally:
        if owns_session:
            model_manager.maybe_release_heavy(MODEL_NAME)

    norm = np.maximum(weight_acc, 1.0)
    resid = resid_acc / norm[:, :, None]
    gate_full = np.clip(gate_acc / norm, 0.0, 1.0)
    soft_full = np.clip(soft_acc / norm, 0.0, 1.0)

    skin_gate = skin_protect_gate(masks, h, w)
    out01 = np.clip(base01 + resid * skin_gate[:, :, None], 0.0, 1.0)
    out = np.clip(np.round(out01 * 255.0), 0, 255).astype(np.uint8)
    return DeepRetouchResult(
        rgb=out,
        imperfection_mask=(soft_full * skin_gate).astype(np.float32),
        applied_gate=(gate_full * skin_gate).astype(np.float32),
        faces_processed=processed,
        timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        info={
            "strength": params.strength,
            "threshold": round(params.threshold(), 4),
            "alpha": round(params.alpha(), 4),
            "lowpassSigma": params.lowpass_sigma,
        },
    )


def apply_neutral_gray(rgb: np.ndarray, neutral_gray_u8: np.ndarray) -> np.ndarray:
    """Apply the ABPN Pegtop soft-light neutral-gray map (same formula as abpn_skin / the WebGL shader)."""
    base = rgb.astype(np.float32) / 255.0
    g = neutral_gray_u8.astype(np.float32) / 255.0
    out = (1.0 - 2.0 * g) * base * base + 2.0 * g * base
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
