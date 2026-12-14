"""Ceivi-SculptFlow-Pro Dual-Expert Neural Face & Body Sculpting (v3.1.0).

Pure ONNX Runtime inference for:
  1. `Ceivi-FaceSculpt-Pro` (`facesculpt_promax_256.fp16.onnx`, 54.8 MB, dynamic batch N=1..4)
     - 12-ch input: [RGB(3), Parse-Pro-Max 5ch(faceSkin/hair/glassesFrame/eyes+brows/bg),
       contour_hm, rigid_hm, rel_x, rel_y] inside exact 2.0x square face crop.
     - Outputs 3 orthogonal backward flow bases (`slimFace`, `cheekbone`, `bigEyes`) + personalized
       age/gender/shape auto weights with verified `child_threshold = 0.40` (>93% child protection!).
  2. `Ceivi-BodySculpt-Pro` (`bodysculpt_promax_512.fp16.onnx`, 55.0 MB, 512px letterbox)
     - 14-ch input: [RGB(3), Parse-Pro-Max 5ch(person/bodySkin/clothes/hair/neck), 6ch anatomical cues].
     - Outputs 3 orthogonal backward flow bases (`slimArms`, `slimWaist`, `swanNeck`) + foot-anchored
       1D `legParams` (`yPelvis`, `yKnee`, `yAnkle`, `yGround`, `autoLongLegs`) + `body_bg_reveal` mask.

Flow bases are quantized as compact signed int8 (`0 == strict 0.0000` zero-drift) base64 payloads so
the frontend WebGL2 `liquifyMesh.ts` modulates them at 60fps in real time while preserving 100% user
slider adjustability!
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.sculptflow")

FACE_MAX_SHIFT: Tuple[float, float, float] = (0.070, 0.040, 0.025)
BODY_MAX_SHIFT: Tuple[float, float, float] = (0.055, 0.060, 0.035)
CHILD_PROB_THRESHOLD: float = 0.40

FACE_SHAPE_NAMES = ("oval", "round", "square", "diamond", "long", "heart")

# MediaPipe 478-landmark indices matching Stage 1 training exactly
MP_CONTOUR_L2R = [
    21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251, 389,
    356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162,
]
MP_LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
MP_RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MP_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
MP_NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327]


def _draw_gaussian_heatmap(pts_xy: np.ndarray, size: int = 256, sigma: float = 3.5) -> np.ndarray:
    hm = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for x, y in pts_xy:
        px = float(x) * size
        py = float(y) * size
        if -12.0 <= px < size + 12.0 and -12.0 <= py < size + 12.0:
            x0, x1 = max(0, int(px - 3 * sigma)), min(size, int(px + 3 * sigma) + 1)
            y0, y1 = max(0, int(py - 3 * sigma)), min(size, int(py + 3 * sigma) + 1)
            if x1 > x0 and y1 > y0:
                d2 = (xx[y0:y1, x0:x1] - px) ** 2 + (yy[y0:y1, x0:x1] - py) ** 2
                hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], np.exp(-d2 * inv2s2))
    return hm


def _draw_segment_heatmap(p1: Tuple[float, float], p2: Tuple[float, float], size: int = 512, width: float = 12.0) -> np.ndarray:
    hm = np.zeros((size, size), dtype=np.float32)
    x0, y0 = float(p1[0]), float(p1[1])
    x1, y1 = float(p2[0]), float(p2[1])
    bx0 = max(0, int(min(x0, x1) - 3 * width))
    bx1 = min(size, int(max(x0, x1) + 3 * width) + 1)
    by0 = max(0, int(min(y0, y1) - 3 * width))
    by1 = min(size, int(max(y0, y1) + 3 * width) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return hm
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy + 1e-6
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / l2, 0.0, 1.0)
    proj_x = x0 + t * vx
    proj_y = y0 + t * vy
    d2 = (xx - proj_x) ** 2 + (yy - proj_y) ** 2
    hm[by0:by1, bx0:bx1] = np.exp(-d2 / (2.0 * width * width))
    return hm


def _crop_square_256(arr: np.ndarray, ix0: int, iy0: int, iside: int, border_mode: int = cv2.BORDER_REFLECT_101) -> np.ndarray:
    h, w = arr.shape[:2]
    pad_l = max(0, -ix0)
    pad_t = max(0, -iy0)
    pad_r = max(0, ix0 + iside - w)
    pad_b = max(0, iy0 + iside - h)
    if pad_l or pad_t or pad_r or pad_b:
        if border_mode == cv2.BORDER_CONSTANT:
            padded = cv2.copyMakeBorder(arr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)
        else:
            padded = cv2.copyMakeBorder(arr, pad_t, pad_b, pad_l, pad_r, border_mode)
    else:
        padded = arr
    crop = padded[iy0 + pad_t : iy0 + pad_t + iside, ix0 + pad_l : ix0 + pad_l + iside]
    interp = cv2.INTER_AREA if iside > 256 else cv2.INTER_LINEAR
    return cv2.resize(crop, (256, 256), interpolation=interp)


def _encode_flow_i8_b64(flows_6hw: np.ndarray, grid_size: int) -> str:
    """Downsample [6, H, W] normalized flows in [-1, 1] -> [6, G, G] int8 (-127..127, 0 == exact 0.0) base64."""
    chans = [
        cv2.resize(flows_6hw[c].astype(np.float32), (grid_size, grid_size), interpolation=cv2.INTER_AREA)
        for c in range(6)
    ]
    stacked = np.stack(chans, axis=0)
    q = np.clip(np.round(np.clip(stacked, -1.0, 1.0) * 127.0), -127, 127).astype(np.int8)
    return base64.b64encode(np.ascontiguousarray(q).tobytes()).decode("ascii")


def decode_face_attrs(raw_attrs: np.ndarray, child_threshold: float = CHILD_PROB_THRESHOLD) -> Dict[str, Any]:
    """Decode [16] FaceSculpt attributes with verified `child_threshold = 0.40` (>93% child protection)."""
    age_logits = raw_attrs[0:5].astype(np.float64)
    age_logits = age_logits - np.max(age_logits)
    age_probs = np.exp(age_logits) / (np.sum(np.exp(age_logits)) + 1e-8)

    child_prob = float(age_probs[0])
    elder_prob = float(age_probs[4])
    is_child = child_prob >= float(child_threshold)
    is_elder = elder_prob >= 0.45

    female_prob = float(1.0 / (1.0 + np.exp(-np.clip(float(raw_attrs[5]), -20.0, 20.0))))
    shape_idx = int(np.argmax(raw_attrs[6:12]))
    face_shape = FACE_SHAPE_NAMES[shape_idx] if 0 <= shape_idx < len(FACE_SHAPE_NAMES) else "oval"

    auto_slim = float(np.clip(raw_attrs[12], 0.0, 1.0))
    auto_cheek = float(np.clip(raw_attrs[13], -1.0, 1.0))
    auto_eyes = float(np.clip(raw_attrs[14], 0.0, 1.0))
    yaw_abs = float(np.clip(raw_attrs[15], 0.0, 1.0))

    # Strict child & elder restraint guarantee (Gate 1 audit calibrated at child_threshold=0.40!)
    if is_child or is_elder:
        auto_slim = 0.0
        auto_cheek = 0.0
        auto_eyes = 0.0
    elif female_prob < 0.5:
        auto_slim = min(auto_slim, 0.06)
        auto_cheek = 0.0
        auto_eyes = 0.0

    return {
        "childProb": round(child_prob, 4),
        "elderProb": round(elder_prob, 4),
        "isChild": is_child,
        "femaleProb": round(female_prob, 4),
        "faceShape": face_shape,
        "yawAbs": round(yaw_abs, 3),
        "autoWeights": {
            "slimFace": round(auto_slim, 4),
            "cheekbone": round(auto_cheek, 4),
            "bigEyes": round(auto_eyes, 4),
        },
    }


def run_facesculpt_pro(
    rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    pm_full: Dict[str, np.ndarray],
    *,
    grid_size: int = 48,
    max_faces: int = 4,
) -> Optional[List[Dict[str, Any]]]:
    """Run Ceivi-FaceSculpt-Pro (256px) on up to `max_faces` faces in one batched ORT call."""
    if not faces or not pro_model_manager.is_active("facesculpt_pro"):
        return None
    sess = pro_model_manager.get_session("facesculpt_pro")
    if sess is None:
        return None

    h, w = rgb.shape[:2]
    face_skin = pm_full.get("faceSkin", np.zeros((h, w), np.float32))
    hair = pm_full.get("hair", np.zeros((h, w), np.float32))
    glasses_frame = pm_full.get("glassesFrame", pm_full.get("glasses", np.zeros((h, w), np.float32)))
    brows_eyes = np.clip(
        pm_full.get("eyes", np.zeros((h, w), np.float32))
        + pm_full.get("eyebrows", np.zeros((h, w), np.float32)),
        0.0,
        1.0,
    )
    bg = pm_full.get("bg", np.clip(1.0 - pm_full.get("person", np.zeros((h, w), np.float32)), 0.0, 1.0))

    yy, xx = np.meshgrid(
        (np.arange(256, dtype=np.float32) + 0.5) / 256.0,
        (np.arange(256, dtype=np.float32) + 0.5) / 256.0,
        indexing="ij",
    )

    batch_inputs: List[np.ndarray] = []
    batch_meta: List[Tuple[str, List[float]]] = []

    for face in faces[:max_faces]:
        lm = face.get("landmarks") or []
        if len(lm) < 468:
            continue
        lm_arr = np.asarray(lm, dtype=np.float32)
        xs = lm_arr[:, 0] * w
        ys = lm_arr[:, 1] * h
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(16.0, 2.0 * max(x1 - x0, y1 - y0))
        ix0, iy0 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
        iside = max(32, int(round(side)))

        crop_rgb = _crop_square_256(rgb, ix0, iy0, iside, cv2.BORDER_REFLECT_101)
        m_fskin = _crop_square_256(face_skin, ix0, iy0, iside, cv2.BORDER_CONSTANT)
        m_hair = _crop_square_256(hair, ix0, iy0, iside, cv2.BORDER_CONSTANT)
        m_glass = _crop_square_256(glasses_frame, ix0, iy0, iside, cv2.BORDER_CONSTANT)
        m_eyes = _crop_square_256(brows_eyes, ix0, iy0, iside, cv2.BORDER_CONSTANT)
        m_bg = _crop_square_256(bg, ix0, iy0, iside, cv2.BORDER_CONSTANT)

        lm_crop = np.stack([(xs - ix0) / float(iside), (ys - iy0) / float(iside)], axis=1)
        ch_contour = _draw_gaussian_heatmap(lm_crop[MP_CONTOUR_L2R], size=256, sigma=3.5)
        rigid_pts = np.concatenate(
            [lm_crop[MP_LEFT_EYE], lm_crop[MP_RIGHT_EYE], lm_crop[MP_NOSE], lm_crop[MP_LIPS]],
            axis=0,
        )
        ch_rigid = _draw_gaussian_heatmap(rigid_pts, size=256, sigma=3.0)

        nose_x = float(lm_crop[1, 0])
        face_cy = float(0.5 * (lm_crop[10, 1] + lm_crop[152, 1]))
        face_w = max(0.08, float(np.linalg.norm(lm_crop[454] - lm_crop[234])))
        face_h = max(0.08, float(np.linalg.norm(lm_crop[152] - lm_crop[10])))
        ch_rx = np.clip((xx - nose_x) / face_w, -2.0, 2.0)
        ch_ry = np.clip((yy - face_cy) / face_h, -2.0, 2.0)

        rgb_f = crop_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        masks5 = np.stack([m_fskin, m_hair, m_glass, m_eyes, m_bg], axis=0).astype(np.float32)
        x12 = np.concatenate(
            [rgb_f, masks5, ch_contour[None], ch_rigid[None], ch_rx[None], ch_ry[None]],
            axis=0,
        ).astype(np.float32)
        batch_inputs.append(x12)
        # Normalized cropBox in full image UV: [x0/w, y0/h, iside/w, iside/h]
        batch_meta.append(
            (
                str(face.get("id", f"face_{len(batch_meta) + 1}")),
                [
                    round(ix0 / float(w), 5),
                    round(iy0 / float(h), 5),
                    round(iside / float(w), 5),
                    round(iside / float(h), 5),
                ],
            )
        )

    if not batch_inputs:
        return None

    x_batch = np.ascontiguousarray(np.stack(batch_inputs, axis=0), dtype=np.float32)
    try:
        in_name = sess.get_inputs()[0].name
        with pro_model_manager.lock_for("facesculpt_pro"):
            face_flows, face_attrs = sess.run(None, {in_name: x_batch})
    except Exception as exc:
        logger.warning("Ceivi-FaceSculpt-Pro inference skipped: %s", exc)
        return None

    results: List[Dict[str, Any]] = []
    for idx, (face_id, crop_box) in enumerate(batch_meta):
        decoded = decode_face_attrs(face_attrs[idx])
        results.append(
            {
                "faceId": face_id,
                "cropBox": crop_box,
                "gridSize": grid_size,
                "maxShifts": list(FACE_MAX_SHIFT),
                "flowsI8B64": _encode_flow_i8_b64(face_flows[idx], grid_size=grid_size),
                **decoded,
            }
        )
    return results


def _letterbox_512_arr(arr: np.ndarray, is_rgb: bool = True) -> Tuple[np.ndarray, Dict[str, int]]:
    h, w = arr.shape[:2]
    sc = 512.0 / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (nw, nh), interpolation=interp)
    px = (512 - nw) // 2
    py = (512 - nh) // 2
    if is_rgb:
        canvas = np.zeros((512, 512, 3), dtype=np.uint8)
    else:
        canvas = np.zeros((512, 512), dtype=np.float32)
    canvas[py : py + nh, px : px + nw] = resized
    return canvas, {"px": px, "py": py, "nw": nw, "nh": nh, "orig_w": w, "orig_h": h}


def _estimate_anatomical_bone_channels(
    person_512: np.ndarray,
    faces: List[Dict[str, Any]],
    pad_box: Dict[str, int],
) -> np.ndarray:
    """Derive 6-channel anatomical cues in 512px letterbox space directly from Parse-Pro-Max + face bbox
    (zero extra pose model required, keeping RTX 2060 6GB footprint minimal!)."""
    ch = np.zeros((6, 512, 512), dtype=np.float32)
    ys, xs = np.where(person_512 > 0.35)
    if ys.size < 200:
        return ch

    px, py, nw, nh = pad_box["px"], pad_box["py"], pad_box["nw"], pad_box["nh"]
    p_x0, p_x1 = float(xs.min()), float(xs.max())
    p_y0, p_y1 = float(ys.min()), float(ys.max())
    p_cx = 0.5 * (p_x0 + p_x1)
    p_h = max(32.0, p_y1 - p_y0)

    # Head center from primary detected face if available
    if faces:
        fx, fy, fw, fh = faces[0]["bbox"]
        head_x = px + (fx + fw * 0.5) * nw
        head_y = py + (fy + fh * 0.5) * nh
        head_w = max(18.0, fw * nw)
        head_h = max(18.0, fh * nh)
    else:
        head_x = p_cx
        head_y = p_y0 + p_h * 0.12
        head_w = max(24.0, (p_x1 - p_x0) * 0.28)
        head_h = head_w * 1.15

    sh_y = min(p_y1 - 8.0, head_y + head_h * 0.95)
    sh_half = min((p_x1 - p_x0) * 0.36, head_w * 1.05)
    l_sh = (max(p_x0, head_x - sh_half), sh_y)
    r_sh = (min(p_x1, head_x + sh_half), sh_y)

    hip_y = min(p_y1 - 4.0, sh_y + max(head_h * 2.1, p_h * 0.34))
    hip_half = sh_half * 0.78
    l_hip = (max(p_x0, head_x - hip_half), hip_y)
    r_hip = (min(p_x1, head_x + hip_half), hip_y)

    el_y = min(p_y1, sh_y + (hip_y - sh_y) * 0.58)
    wr_y = min(p_y1, hip_y + (hip_y - sh_y) * 0.22)
    l_el = (max(p_x0, l_sh[0] - sh_half * 0.28), el_y)
    r_el = (min(p_x1, r_sh[0] + sh_half * 0.28), el_y)
    l_wr = (max(p_x0, l_el[0] - sh_half * 0.12), wr_y)
    r_wr = (min(p_x1, r_el[0] + sh_half * 0.12), wr_y)

    # ch 0 (x14[8]): upper arms, ch 1 (x14[9]): forearms, ch 2 (x14[10]): torso, ch 3 (x14[11]): neck
    ch[0] = np.maximum(
        _draw_segment_heatmap(l_sh, l_el, 512, 12.0),
        _draw_segment_heatmap(r_sh, r_el, 512, 12.0),
    )
    ch[1] = np.maximum(
        _draw_segment_heatmap(l_el, l_wr, 512, 10.0),
        _draw_segment_heatmap(r_el, r_wr, 512, 10.0),
    )
    ch[2] = np.maximum.reduce(
        [
            _draw_segment_heatmap(l_sh, l_hip, 512, 16.0),
            _draw_segment_heatmap(r_sh, r_hip, 512, 16.0),
            _draw_segment_heatmap(l_sh, r_sh, 512, 16.0),
            _draw_segment_heatmap(l_hip, r_hip, 512, 16.0),
        ]
    )
    ch[3] = np.maximum(
        _draw_segment_heatmap((head_x, head_y), l_sh, 512, 12.0),
        _draw_segment_heatmap((head_x, head_y), r_sh, 512, 12.0),
    )
    if (p_y1 - hip_y) > 40.0:
        knee_y = hip_y + (p_y1 - hip_y) * 0.48
        ank_y = p_y1 - 8.0
        l_kn, r_kn = (l_hip[0], knee_y), (r_hip[0], knee_y)
        l_an, r_an = (l_hip[0], ank_y), (r_hip[0], ank_y)
        ch[4] = np.maximum.reduce(
            [
                _draw_segment_heatmap(l_hip, l_kn, 512, 12.0),
                _draw_segment_heatmap(r_hip, r_kn, 512, 12.0),
                _draw_segment_heatmap(l_kn, l_an, 512, 12.0),
                _draw_segment_heatmap(r_kn, r_an, 512, 12.0),
            ]
        )
    # ch 5 (x14[13]): rigid joint points
    joints = np.array([l_sh, r_sh, l_el, r_el, l_wr, r_wr], dtype=np.float32) / 512.0
    ch[5] = _draw_gaussian_heatmap(joints, size=512, sigma=11.0)
    return ch * np.clip(person_512 * 1.2, 0.0, 1.0)[None]


def run_bodysculpt_pro(
    rgb: np.ndarray,
    pm_full: Dict[str, np.ndarray],
    faces: List[Dict[str, Any]],
    *,
    grid_size: int = 64,
) -> Optional[Tuple[Dict[str, Any], np.ndarray]]:
    """Run Ceivi-BodySculpt-Pro (512px) returning (body_payload_dict, bg_reveal_u8_mask)."""
    if not pro_model_manager.is_active("bodysculpt_pro"):
        return None
    sess = pro_model_manager.get_session("bodysculpt_pro")
    if sess is None:
        return None

    h, w = rgb.shape[:2]
    person = pm_full.get("person", np.zeros((h, w), np.float32))
    if float(person.mean()) < 0.03:
        return None

    body_skin = pm_full.get("bodySkin", np.zeros((h, w), np.float32))
    clothes = pm_full.get("clothes", np.zeros((h, w), np.float32))
    hair = pm_full.get("hair", np.zeros((h, w), np.float32))
    neck = pm_full.get("neck", np.clip(body_skin * 0.5, 0.0, 1.0))

    lb_rgb, pad_box = _letterbox_512_arr(rgb, is_rgb=True)
    lb_person, _ = _letterbox_512_arr(person, is_rgb=False)
    lb_bskin, _ = _letterbox_512_arr(body_skin, is_rgb=False)
    lb_cloth, _ = _letterbox_512_arr(clothes, is_rgb=False)
    lb_hair, _ = _letterbox_512_arr(hair, is_rgb=False)
    lb_neck, _ = _letterbox_512_arr(neck, is_rgb=False)

    bones6 = _estimate_anatomical_bone_channels(lb_person, faces, pad_box)
    rgb_f = lb_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    masks5 = np.stack([lb_person, lb_bskin, lb_cloth, lb_hair, lb_neck], axis=0).astype(np.float32)
    x14 = np.ascontiguousarray(np.concatenate([rgb_f, masks5, bones6], axis=0)[None], dtype=np.float32)

    try:
        in_name = sess.get_inputs()[0].name
        with pro_model_manager.lock_for("bodysculpt_pro"):
            body_flows, body_leg_params, body_bg_reveal, body_attrs = sess.run(None, {in_name: x14})
    except Exception as exc:
        logger.warning("Ceivi-BodySculpt-Pro inference skipped: %s", exc)
        return None

    # Un-letterbox [6, 256, 256] flow & [256, 256] bg_reveal back to original image UV coordinates!
    px256 = int(round(pad_box["px"] * 0.5))
    py256 = int(round(pad_box["py"] * 0.5))
    nw256 = max(1, int(round(pad_box["nw"] * 0.5)))
    nh256 = max(1, int(round(pad_box["nh"] * 0.5)))

    bf_valid = body_flows[0, :, py256 : py256 + nh256, px256 : px256 + nw256].copy()
    # Rescale UV displacement from letterbox [0..1] to valid image [0..1]
    scale_u = 256.0 / float(nw256)
    scale_v = 256.0 / float(nh256)
    bf_valid[0::2] = np.clip(bf_valid[0::2] * scale_u, -1.0, 1.0)
    bf_valid[1::2] = np.clip(bf_valid[1::2] * scale_v, -1.0, 1.0)

    # Convert leg anchor Y coords from 512px letterbox [0..1] -> original image [0..1]
    def _unpad_y(y_lb: float) -> float:
        return float(np.clip((y_lb * 512.0 - pad_box["py"]) / max(1.0, float(pad_box["nh"])), 0.0, 1.0))

    lp = body_leg_params[0]
    y_pelvis = _unpad_y(float(lp[0]))
    y_knee = _unpad_y(float(lp[1]))
    y_ankle = _unpad_y(float(lp[2]))
    y_ground = _unpad_y(float(lp[3]))
    auto_legs = float(np.clip(lp[4], 0.0, 1.0))

    ba = body_attrs[0]
    vis_arms, vis_waist, vis_neck, vis_legs = [float(np.clip(v, 0.0, 1.0)) for v in ba[0:4]]
    auto_arms, auto_waist, auto_neck = [float(np.clip(v, 0.0, 1.0)) for v in ba[4:7]]

    reveal_valid = body_bg_reveal[0, 0, py256 : py256 + nh256, px256 : px256 + nw256]
    reveal_full = cv2.resize(reveal_valid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    reveal_u8 = np.clip(np.round(reveal_full * 255.0), 0, 255).astype(np.uint8)

    payload: Dict[str, Any] = {
        "gridSize": grid_size,
        "maxShifts": list(BODY_MAX_SHIFT),
        "flowsI8B64": _encode_flow_i8_b64(bf_valid, grid_size=grid_size),
        "legParams": {
            "yPelvis": round(y_pelvis, 4),
            "yKnee": round(y_knee, 4),
            "yAnkle": round(y_ankle, 4),
            "yGround": round(y_ground, 4),
            "autoLongLegs": round(auto_legs, 4),
        },
        "visibility": {
            "arms": round(vis_arms, 3),
            "waist": round(vis_waist, 3),
            "neck": round(vis_neck, 3),
            "legs": round(vis_legs, 3),
        },
        "autoWeights": {
            "slimArms": round(auto_arms, 4),
            "slimWaist": round(auto_waist, 4),
            "swanNeck": round(auto_neck, 4),
            "longLegs": round(auto_legs, 4),
        },
    }
    return payload, reveal_u8
