"""Pure-ONNX Alibaba DAMO ABPN (CVPR 2022) Neural Portrait Skin Retouching & Blemish Removal.

Zero PyTorch / zero ModelScope runtime dependencies — runs on ONNXRuntime
(CUDAExecutionProvider on RTX 2060 6GB, CPUExecutionProvider on CPU VMs).

Architecture alignment with Ceivi Studio L2 non-destructive WebGL2 shaders:
1. `retouch_generator.onnx` (52 MB, Apache-2.0) predicts a 3-channel 0.5-centered
   Pegtop Soft-Light Neutral-Gray Dodge & Burn map `G`:
       out = (1 - 2*G) * base^2 + 2*G * base
   which removes freckles, blotches, uneven shadows, and dark circles while
   preserving 100% of real high-frequency skin pores, eyelashes, brows, and hair.
2. `local_detection.onnx` (69 MB) + `local_inpainting.onnx` (138 MB) surgically
   detect and inpaint discrete acne, moles, and blemishes inside face ROIs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.image_utils import fast_guided_filter, feather_mask
from core.model_manager import StrictModelUnavailableError, model_manager

logger = logging.getLogger("ceivi.abpn")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _gen_diffuse_mask(size: int = 512, border_ratio: float = 0.08) -> np.ndarray:
    """Smooth cosine-feathered ROI border mask (1 inside, 0 at edges) so face crops stitch seamlessly."""
    b = max(4, int(round(size * border_ratio)))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, b, dtype=np.float32))
    mask = np.ones((size, size), dtype=np.float32)
    mask[:b, :] *= ramp[:, None]
    mask[-b:, :] *= ramp[::-1, None]
    mask[:, :b] *= ramp[None, :]
    mask[:, -b:] *= ramp[None, ::-1]
    return mask


_DIFFUSE_512 = _gen_diffuse_mask(512, 0.08)


def _compute_face_crop_box(
    bbox: List[float], w: int, h: int, expand_ratio: float = 1.5
) -> Optional[Tuple[int, int, int, int]]:
    bx, by, bw, bh = bbox
    x1, y1 = bx * w, by * h
    x2, y2 = (bx + bw) * w, (by + bh) * h
    fw = max(1.0, x2 - x1)
    fh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    side = max(fw, fh) * expand_ratio
    left = max(0, int(round(cx - side * 0.5)))
    right = min(w, int(round(cx + side * 0.5)))
    top = max(0, int(round(cy - side * 0.5)))
    bottom = min(h, int(round(cy + side * 0.5)))
    if right - left < 32 or bottom - top < 32:
        return None
    return top, bottom, left, right


def _rgb_to_nchw_neg1_1(rgb_u8: np.ndarray) -> np.ndarray:
    arr = rgb_u8.astype(np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))[None, :, :, :].astype(np.float32)


def _nchw_neg1_1_to_rgb01(nchw: np.ndarray) -> np.ndarray:
    hwc = np.transpose(nchw[0], (1, 2, 0))
    return np.clip((hwc + 1.0) * 0.5, 0.0, 1.0)


def _resize_nchw(nchw: np.ndarray, size_wh: Tuple[int, int], interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    hwc = np.transpose(nchw[0], (1, 2, 0))
    res = cv2.resize(hwc, size_wh, interpolation=interp)
    if res.ndim == 2:
        res = res[:, :, None]
    return np.transpose(res, (2, 0, 1))[None, :, :, :].astype(np.float32)


def _pad_to_multiple(nchw: np.ndarray, mult: int = 512) -> Tuple[np.ndarray, int, int]:
    _, _, h, w = nchw.shape
    ph = ((h + mult - 1) // mult) * mult
    pw = ((w + mult - 1) // mult) * mult
    if ph == h and pw == w:
        return nchw, ph, pw
    padded = np.pad(nchw, ((0, 0), (0, 0), (0, ph - h), (0, pw - w)), mode="reflect")
    return padded, ph, pw


def run_abpn_neutral_gray(
    rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    masks: Dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly predict 128-centered 3-channel Pegtop Soft-Light Neutral-Gray map via ABPN ONNX.

    If `faces` is empty, returns identity 128 neutral gray. Never falls back to guided-filter approximation.
    """
    h, w = rgb.shape[:2]
    if not faces:
        return np.full((h, w, 3), 128, dtype=np.uint8)

    sess = model_manager.require_model("abpn_retouch_generator")

    mg_full = np.full((h, w, 3), 0.5, dtype=np.float32)
    weight_acc = np.zeros((h, w, 1), dtype=np.float32)

    input_name = sess.get_inputs()[0].name
    any_face = False

    for face in faces:
        box = _compute_face_crop_box(face["bbox"], w, h, expand_ratio=1.55)
        if box is None:
            continue
        top, bottom, left, right = box
        roi = rgb[top:bottom, left:right]
        roi_h, roi_w = roi.shape[:2]
        roi_512 = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_AREA)
        inp = _rgb_to_nchw_neg1_1(roi_512)

        try:
            with model_manager.lock_for("abpn_retouch_generator"):
                pred = sess.run(None, {input_name: inp})[0]
        except Exception as exc:
            raise StrictModelUnavailableError(
                "abpn_retouch_generator", f"ONNX inference failed: {exc}"
            ) from exc

        pred_hwc = np.clip(np.transpose(pred[0], (1, 2, 0)), 0.0, 1.0).astype(np.float32)
        if pred_hwc.shape[2] == 1:
            pred_hwc = np.repeat(pred_hwc, 3, axis=2)

        # Feather border smoothly back to 0.5 neutral gray
        pred_hwc = 0.5 + (pred_hwc - 0.5) * _DIFFUSE_512[:, :, None]
        pred_roi = cv2.resize(pred_hwc, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        w_roi = cv2.resize(_DIFFUSE_512, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)[:, :, None]

        # Weighted accumulation handles overlapping multi-face ROIs cleanly
        mg_full[top:bottom, left:right] = (
            mg_full[top:bottom, left:right] * weight_acc[top:bottom, left:right]
            + pred_roi * w_roi
        ) / np.maximum(weight_acc[top:bottom, left:right] + w_roi, 1e-5)
        weight_acc[top:bottom, left:right] = np.minimum(1.0, weight_acc[top:bottom, left:right] + w_roi)
        any_face = True

    if not any_face:
        return np.full((h, w, 3), 128, dtype=np.uint8)

    # Subtle guided-filter neutral-gray smoothing for exposed neck/body skin outside face ROIs
    body_skin = masks.get("bodySkin", np.zeros((h, w), dtype=np.float32))
    outside_face_roi = np.clip(1.0 - weight_acc[:, :, 0], 0.0, 1.0)
    body_zone = np.clip(body_skin * outside_face_roi, 0.0, 1.0)
    if body_zone.max() > 0.15:
        rgb_f = rgb.astype(np.float32) / 255.0
        luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        l_fine = fast_guided_filter(luma, luma, radius=3, eps=0.002, subsample=1)
        l_coarse = fast_guided_filter(luma, luma, radius=24, eps=0.02, subsample=2)
        blotch = l_fine - l_coarse
        slope = np.maximum(0.14, 2.0 * np.clip(luma, 0.05, 0.95) * (1.0 - np.clip(luma, 0.05, 0.95)))
        g_body = np.clip(0.5 + (-0.65 * blotch) / slope, 0.22, 0.78)
        bz3 = body_zone[:, :, None]
        mg_full = mg_full * (1.0 - bz3) + g_body[:, :, None] * bz3

    protect = np.clip(
        masks.get("eyes", 0.0) * 1.25
        + masks.get("eyebrows", 0.0) * 1.1
        + masks.get("lips", 0.0) * 1.05
        + masks.get("teeth", 0.0) * 1.3
        + masks.get("hair", 0.0) * 0.85,
        0.0,
        1.0,
    )
    skin_gate = np.maximum(
        masks.get("faceSkin", np.zeros((h, w), dtype=np.float32)),
        masks.get("bodySkin", np.zeros((h, w), dtype=np.float32)) * 0.85,
    )
    skin_gate = feather_mask(np.clip(skin_gate * 1.15, 0.0, 1.0), 4)
    effective = np.clip(skin_gate * (1.0 - protect), 0.0, 1.0)[:, :, None]

    mg_final = 0.5 + (mg_full - 0.5) * effective
    return np.clip(np.round(mg_final * 255.0), 0, 255).astype(np.uint8)


def run_abpn_local_blemish(
    rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    masks: Dict[str, np.ndarray],
    neutral_gray_u8: Optional[np.ndarray] = None,
    guide_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Strictly run surgical neural acne/mole/blemish removal via ABPN local_detection + local_inpainting ONNX.

    If `faces` is empty, returns rgb.copy(). Never falls back to Lab DoG + OpenCV Telea.
    `guide_mask` (optional, float [0,1] at rgb resolution, e.g. the RetouchFormer imperfection mask) is
    max-merged with the ABPN detector mask (values >= 0.5 only) to drive the local inpainter.
    """
    if not faces:
        return rgb.copy()

    s_det = model_manager.require_model("abpn_local_detection")
    s_inp = model_manager.require_model("abpn_local_inpainting")

    h, w = rgb.shape[:2]
    out_rgb = rgb.copy()

    det_in = s_det.get_inputs()[0].name
    inp_inputs = s_inp.get_inputs()
    inp_names = [x.name for x in inp_inputs]
    patch_size = 576
    try:
        shape_h = inp_inputs[0].shape[2]
        if isinstance(shape_h, int) and shape_h >= 256:
            patch_size = int(shape_h)
    except Exception:
        patch_size = 576

    protect = feather_mask(
        np.clip(
            masks.get("eyes", 0.0) * 1.4
            + masks.get("eyebrows", 0.0) * 1.2
            + masks.get("lips", 0.0) * 1.3
            + masks.get("teeth", 0.0) * 1.4
            + masks.get("hair", 0.0) * 1.1,
            0.0,
            1.0,
        ),
        3,
    )
    skin_safe = np.clip(masks.get("skin", np.zeros((h, w), dtype=np.float32)) * (1.0 - protect), 0.0, 1.0)

    try:
        for face in faces:
            box = _compute_face_crop_box(face["bbox"], w, h, expand_ratio=1.45)
            if box is None:
                continue
            top, bottom, left, right = box
            roi = out_rgb[top:bottom, left:right]
            roi_h, roi_w = roi.shape[:2]
            roi_nchw = _rgb_to_nchw_neg1_1(roi)

            try:
                std_768 = _resize_nchw(roi_nchw, (768, 768), cv2.INTER_LINEAR)
                with model_manager.lock_for("abpn_local_detection"):
                    logits = s_det.run(None, {det_in: std_768})[0]
                mask_pred = _sigmoid(logits)
                mask_pred = _resize_nchw(mask_pred, (roi_w, roi_h), cv2.INTER_LINEAR)

                hard_low = (mask_pred >= 0.32).astype(np.float32)
                hard_high = (mask_pred >= 0.50).astype(np.float32)
                blemish_m = mask_pred * (1.0 - hard_high) + hard_high
                blemish_m = blemish_m * hard_low
                if guide_mask is not None and guide_mask.shape[:2] == (h, w):
                    g_roi = np.clip(guide_mask[top:bottom, left:right].astype(np.float32), 0.0, 1.0)
                    g_roi = (g_roi * (g_roi >= 0.5))[None, None, :, :]
                    blemish_m = np.maximum(blemish_m, g_roi)

                if float(blemish_m.max()) > 0.1:
                    mask_keep = 1.0 - blemish_m
                    img_pad, ph, pw = _pad_to_multiple(roi_nchw, patch_size)
                    msk_pad, _, _ = _pad_to_multiple(mask_keep, patch_size)

                    composed = img_pad.copy()
                    rows = ph // patch_size
                    cols = pw // patch_size
                    for r_i in range(rows):
                        for c_i in range(cols):
                            y0, y1 = r_i * patch_size, (r_i + 1) * patch_size
                            x0, x1 = c_i * patch_size, (c_i + 1) * patch_size
                            mp = msk_pad[:, :, y0:y1, x0:x1].astype(np.float32)
                            if float((1.0 - mp).max()) < 0.1:
                                continue
                            ip = img_pad[:, :, y0:y1, x0:x1].astype(np.float32)
                            masked_ip = ip * mp
                            with model_manager.lock_for("abpn_local_inpainting"):
                                inpainted = s_inp.run(None, {inp_names[0]: masked_ip, inp_names[1]: mp})[0]
                            composed[:, :, y0:y1, x0:x1] = masked_ip + (1.0 - mp) * inpainted

                    roi_repaired = np.clip(_nchw_neg1_1_to_rgb01(composed[:, :, :roi_h, :roi_w]) * 255.0, 0, 255)
                    roi_skin = skin_safe[top:bottom, left:right, None]
                    border_w = cv2.resize(_DIFFUSE_512, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
                    alpha = np.clip(roi_skin * border_w, 0.0, 1.0)
                    out_rgb[top:bottom, left:right] = np.clip(
                        roi.astype(np.float32) * (1.0 - alpha) + roi_repaired * alpha,
                        0,
                        255,
                    ).astype(np.uint8)
            except StrictModelUnavailableError:
                raise
            except Exception as exc:
                raise StrictModelUnavailableError(
                    "abpn_local_inpainting", f"ABPN local blemish ONNX inference failed: {exc}"
                ) from exc
    finally:
        model_manager.maybe_release_heavy("abpn_local_detection")
        model_manager.maybe_release_heavy("abpn_local_inpainting")

    if neutral_gray_u8 is not None:
        base_f = out_rgb.astype(np.float32) / 255.0
        ng_f = neutral_gray_u8.astype(np.float32) / 255.0
        abpn_clean = np.clip((1.0 - 2.0 * ng_f) * base_f * base_f + 2.0 * ng_f * base_f, 0.0, 1.0)
        spot_signal = np.clip(np.max(ng_f - 0.5, axis=2) * 5.2, 0.0, 1.0)
        spot_signal = feather_mask(spot_signal, 2) * skin_safe
        s3 = np.clip(spot_signal * 0.92, 0.0, 1.0)[:, :, None]
        out_f = base_f * (1.0 - s3) + abpn_clean * s3
        out_rgb = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)

    return out_rgb
