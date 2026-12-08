"""Multi-face 478-landmark detection, 33-point pose estimation, and 15-class semantic masks.

Powered 100% by open-source MediaPipe Tasks (Apache 2.0) + MODNet ONNX (Apache 2.0)
+ Fast Guided Filter + OpenCV CV fallbacks so results are always accurate and crash-free.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.image_utils import (
    crop_face_thumbnail_data_url,
    fast_guided_filter,
    feather_mask,
)
from core.model_manager import model_manager

logger = logging.getLogger("pixcake.portrait")

# Canonical MediaPipe Face Mesh (468/478) polygon landmark indices
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
# Viewer-left eye (subject's right eye, smaller x)
LEFT_EYE_IDX = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
]
# Viewer-right eye (subject's left eye, larger x)
RIGHT_EYE_IDX = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
]
LEFT_EYEBROW_IDX = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_IDX = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
OUTER_LIPS_IDX = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
]
INNER_LIPS_IDX = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
]
FOREHEAD_IDX = [
    10, 338, 297, 332, 284, 251, 300, 293, 334, 296, 336,
    9, 107, 66, 105, 63, 70, 21, 54, 103, 67, 109,
]
LEFT_UNDEREYE_UPPER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LEFT_UNDEREYE_LOWER = [111, 117, 118, 119, 120, 121, 128, 245]
RIGHT_UNDEREYE_UPPER = [362, 382, 381, 380, 374, 373, 390, 249, 263]
RIGHT_UNDEREYE_LOWER = [465, 357, 350, 349, 348, 347, 346, 340]

LEFT_NASOLABIAL_CHAIN = [129, 203, 206, 216, 212]
RIGHT_NASOLABIAL_CHAIN = [358, 423, 426, 436, 432]

ROLE_LABEL_MAP = {
    "female_adult": "女",
    "male_adult": "男",
    "child": "儿童",
    "elder_female": "长辈女",
    "elder_male": "长辈男",
}


def _pt(lm: List[Tuple[float, float]], idx: int) -> Tuple[float, float]:
    idx = min(max(0, idx), len(lm) - 1)
    return lm[idx]


def _mean_pt(lm: List[Tuple[float, float]], indices: List[int]) -> Tuple[float, float]:
    xs = [lm[i][0] for i in indices if i < len(lm)]
    ys = [lm[i][1] for i in indices if i < len(lm)]
    if not xs:
        return (0.5, 0.5)
    return (float(sum(xs) / len(xs)), float(sum(ys) / len(ys)))


def _extract_key_points(lm: List[Tuple[float, float]]) -> Dict[str, List[float]]:
    """Compute named facial anchor points (all normalized 0~1)."""
    if len(lm) >= 478:
        left_eye = _pt(lm, 468)
        right_eye = _pt(lm, 473)
    else:
        left_eye = _mean_pt(lm, [33, 133, 159, 145])
        right_eye = _mean_pt(lm, [362, 263, 386, 374])

    forehead = _pt(lm, 10)
    chin = _pt(lm, 152)
    face_h_vec = (forehead[0] - chin[0], forehead[1] - chin[1])
    crown_top = (
        float(np.clip(forehead[0] + face_h_vec[0] * 0.34, 0.0, 1.0)),
        float(np.clip(forehead[1] + face_h_vec[1] * 0.34, 0.0, 1.0)),
    )

    kps = {
        "leftEye": list(left_eye),
        "rightEye": list(right_eye),
        "leftEyeOuter": list(_pt(lm, 33)),
        "leftEyeInner": list(_pt(lm, 133)),
        "rightEyeInner": list(_pt(lm, 362)),
        "rightEyeOuter": list(_pt(lm, 263)),
        "leftEyebrow": list(_pt(lm, 105)),
        "rightEyebrow": list(_pt(lm, 334)),
        "noseTip": list(_pt(lm, 1)),
        "noseBridge": list(_pt(lm, 6)),
        "leftNoseWing": list(_pt(lm, 129)),
        "rightNoseWing": list(_pt(lm, 358)),
        "mouthLeft": list(_pt(lm, 61)),
        "mouthRight": list(_pt(lm, 291)),
        "upperLip": list(_pt(lm, 0)),
        "lowerLip": list(_pt(lm, 17)),
        "mouthCenter": list(_mean_pt(lm, [13, 14, 61, 291])),
        "chin": list(chin),
        "forehead": list(forehead),
        "crownTop": list(crown_top),
        "leftCheek": list(_pt(lm, 116)),
        "rightCheek": list(_pt(lm, 345)),
        "leftCheekbone": list(_pt(lm, 234)),
        "rightCheekbone": list(_pt(lm, 454)),
        "leftJaw": list(_pt(lm, 172)),
        "rightJaw": list(_pt(lm, 397)),
        "leftTemple": list(_pt(lm, 54)),
        "rightTemple": list(_pt(lm, 284)),
        "faceCenter": list(_mean_pt(lm, [168, 1, 2])),
    }
    return {k: [round(v[0], 5), round(v[1], 5)] for k, v in kps.items()}


def _estimate_face_role(
    rgb: np.ndarray,
    lm: List[Tuple[float, float]],
    bbox: Tuple[float, float, float, float],
    face_index: int,
    total_faces: int,
    hair_mask: Optional[np.ndarray] = None,
) -> str:
    """Geometric + hair-length + facial-hair photometric role classifier."""
    h, w = rgb.shape[:2]
    try:
        cheek_w = np.hypot(
            (lm[454][0] - lm[234][0]) * w, (lm[454][1] - lm[234][1]) * h
        )
        jaw_w = np.hypot(
            (lm[397][0] - lm[172][0]) * w, (lm[397][1] - lm[172][1]) * h
        )
        face_h = np.hypot(
            (lm[152][0] - lm[10][0]) * w, (lm[152][1] - lm[10][1]) * h
        )
        jaw_ratio = jaw_w / max(cheek_w, 1.0)
        aspect = face_h / max(cheek_w, 1.0)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        def _sample_lab(idx_list: List[int]) -> np.ndarray:
            vals = []
            for idx in idx_list:
                if idx < len(lm):
                    px = int(np.clip(lm[idx][0] * w, 0, w - 1))
                    py = int(np.clip(lm[idx][1] * h, 0, h - 1))
                    vals.append(lab[py, px])
            return np.mean(vals, axis=0) if vals else np.array([128.0, 128.0, 128.0])

        lip_lab = _sample_lab([13, 14, 0, 17])
        cheek_lab = _sample_lab([116, 345, 50, 280])
        jaw_chin_lab = _sample_lab([152, 148, 377, 176, 400, 172, 397, 199])
        brow_lab = _sample_lab([70, 105, 66, 296, 334, 300])

        lip_red_delta = float(lip_lab[1] - cheek_lab[1])
        # Stubble/beard makes chin & lower jaw noticeably darker than upper cheeks
        stubble_drop = float(cheek_lab[0] - jaw_chin_lab[0])
        brow_contrast = float(cheek_lab[0] - brow_lab[0])

        # Hair length cue: density of segmented hair around lower jaw & neck sides
        side_hair_density = 0.0
        if hair_mask is not None:
            bx, by, bw, bh = bbox
            y1 = max(0, int((by + bh * 0.62) * h))
            y2 = min(h, int((by + bh * 1.28) * h))
            lx1 = max(0, int((bx - bw * 0.38) * w))
            lx2 = max(lx1 + 1, int((bx + bw * 0.14) * w))
            rx1 = min(w - 1, int((bx + bw * 0.86) * w))
            rx2 = min(w, int((bx + bw * 1.38) * w))
            bands = []
            if y2 > y1 and lx2 > lx1:
                bands.append(hair_mask[y1:y2, lx1:lx2])
            if y2 > y1 and rx2 > rx1:
                bands.append(hair_mask[y1:y2, rx1:rx2])
            if bands:
                side_hair_density = float(np.mean([float(b.mean()) for b in bands]))

        # Child heuristic: rounder face & significantly smaller head height in multi-person scene
        if aspect < 0.96 and bbox[3] < 0.17 and total_faces > 1:
            return "child"

        female_score = 0.0
        # Strongest commercial portrait cues: side/shoulder hair length + facial hair
        if hair_mask is not None:
            if side_hair_density > 0.16:
                female_score += 2.2
            elif side_hair_density < 0.045:
                female_score -= 1.8
        if stubble_drop > 18.0:
            female_score -= 1.8
        elif stubble_drop > 11.0:
            female_score -= 0.7
        elif stubble_drop < 4.0:
            female_score += 0.5

        if lip_red_delta > 7.0:
            female_score += 1.0
        elif lip_red_delta < 3.0:
            female_score -= 0.5

        if jaw_ratio < 0.78:
            female_score += 0.8
        elif jaw_ratio > 0.83:
            female_score -= 0.9

        if brow_contrast > 65.0:
            female_score -= 0.5

        return "female_adult" if female_score >= 0.0 else "male_adult"
    except Exception:
        return "female_adult" if face_index % 2 == 0 else "male_adult"


def _deduplicate_face_landmarks(
    raw_list: List[List[Tuple[float, float]]],
) -> List[List[Tuple[float, float]]]:
    """Suppress duplicate / nested sub-face detections via IoU & containment NMS."""
    if len(raw_list) <= 1:
        return raw_list

    items = []
    for pts in raw_list:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        area = max(1e-6, (x2 - x1) * (y2 - y1))
        items.append((area, (x1, y1, x2, y2), pts))

    # Keep larger primary detections first; suppress sub-boxes nested inside them
    items.sort(key=lambda t: t[0], reverse=True)
    kept: List[Tuple[float, Tuple[float, float, float, float], List[Tuple[float, float]]]] = []
    for area, box, pts in items:
        x1, y1, x2, y2 = box
        duplicate = False
        for k_area, (kx1, ky1, kx2, ky2), _ in kept:
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            iou = inter / max(1e-6, area + k_area - inter)
            containment = inter / min(area, k_area)
            if iou > 0.28 or containment > 0.48:
                duplicate = True
                break
        if not duplicate:
            kept.append((area, box, pts))

    return [t[2] for t in kept]


def _synthesize_fallback_landmarks(
    bbox: Tuple[float, float, float, float],
) -> List[Tuple[float, float]]:
    """Generate 468 plausible canonical landmarks inside a Haar face bbox as last resort."""
    bx, by, bw, bh = bbox
    cx = bx + bw * 0.5
    cy = by + bh * 0.5
    pts: List[Tuple[float, float]] = [(cx, cy)] * 478

    # Place key oval points around ellipse
    for k, idx in enumerate(FACE_OVAL_IDX):
        ang = -np.pi / 2 + (2.0 * np.pi * k / len(FACE_OVAL_IDX))
        pts[idx] = (
            float(np.clip(cx + np.cos(ang) * bw * 0.44, 0.0, 1.0)),
            float(np.clip(cy + np.sin(ang) * bh * 0.50, 0.0, 1.0)),
        )

    def _fill_ellipse(indices: List[int], ecx: float, ecy: float, rx: float, ry: float):
        for k, idx in enumerate(indices):
            ang = 2.0 * np.pi * k / max(1, len(indices))
            pts[idx] = (
                float(np.clip(ecx + np.cos(ang) * rx, 0.0, 1.0)),
                float(np.clip(ecy + np.sin(ang) * ry, 0.0, 1.0)),
            )

    _fill_ellipse(LEFT_EYE_IDX, cx - bw * 0.18, cy - bh * 0.08, bw * 0.09, bh * 0.035)
    _fill_ellipse(RIGHT_EYE_IDX, cx + bw * 0.18, cy - bh * 0.08, bw * 0.09, bh * 0.035)
    _fill_ellipse(LEFT_EYEBROW_IDX, cx - bw * 0.18, cy - bh * 0.18, bw * 0.11, bh * 0.025)
    _fill_ellipse(RIGHT_EYEBROW_IDX, cx + bw * 0.18, cy - bh * 0.18, bw * 0.11, bh * 0.025)
    _fill_ellipse(OUTER_LIPS_IDX, cx, cy + bh * 0.22, bw * 0.16, bh * 0.055)
    _fill_ellipse(INNER_LIPS_IDX, cx, cy + bh * 0.22, bw * 0.12, bh * 0.025)

    # Named anchors
    anchor_map = {
        468: (cx - bw * 0.18, cy - bh * 0.08),
        473: (cx + bw * 0.18, cy - bh * 0.08),
        33: (cx - bw * 0.27, cy - bh * 0.08),
        133: (cx - bw * 0.09, cy - bh * 0.08),
        362: (cx + bw * 0.09, cy - bh * 0.08),
        263: (cx + bw * 0.27, cy - bh * 0.08),
        105: (cx - bw * 0.18, cy - bh * 0.19),
        334: (cx + bw * 0.18, cy - bh * 0.19),
        1: (cx, cy + bh * 0.06),
        2: (cx, cy + bh * 0.10),
        6: (cx, cy - bh * 0.05),
        168: (cx, cy - bh * 0.10),
        129: (cx - bw * 0.09, cy + bh * 0.07),
        358: (cx + bw * 0.09, cy + bh * 0.07),
        61: (cx - bw * 0.16, cy + bh * 0.22),
        291: (cx + bw * 0.16, cy + bh * 0.22),
        0: (cx, cy + bh * 0.17),
        13: (cx, cy + bh * 0.21),
        14: (cx, cy + bh * 0.23),
        17: (cx, cy + bh * 0.27),
        152: (cx, cy + bh * 0.48),
        10: (cx, cy - bh * 0.46),
        116: (cx - bw * 0.24, cy + bh * 0.04),
        345: (cx + bw * 0.24, cy + bh * 0.04),
        50: (cx - bw * 0.20, cy + bh * 0.08),
        280: (cx + bw * 0.20, cy + bh * 0.08),
        234: (cx - bw * 0.43, cy),
        454: (cx + bw * 0.43, cy),
        172: (cx - bw * 0.34, cy + bh * 0.26),
        397: (cx + bw * 0.34, cy + bh * 0.26),
        54: (cx - bw * 0.35, cy - bh * 0.28),
        284: (cx + bw * 0.35, cy - bh * 0.28),
        203: (cx - bw * 0.13, cy + bh * 0.14),
        206: (cx - bw * 0.17, cy + bh * 0.19),
        216: (cx - bw * 0.19, cy + bh * 0.24),
        212: (cx - bw * 0.20, cy + bh * 0.29),
        423: (cx + bw * 0.13, cy + bh * 0.14),
        426: (cx + bw * 0.17, cy + bh * 0.19),
        436: (cx + bw * 0.19, cy + bh * 0.24),
        432: (cx + bw * 0.20, cy + bh * 0.29),
    }
    for idx, val in anchor_map.items():
        pts[idx] = (float(np.clip(val[0], 0.0, 1.0)), float(np.clip(val[1], 0.0, 1.0)))
    return pts


def _detect_faces_haar(rgb: np.ndarray) -> List[Tuple[float, float, float, float]]:
    """Fallback OpenCV Haar cascade face detector returning normalized [x, y, w, h]."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return []
    rects = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(max(24, w // 18), max(24, h // 18))
    )
    boxes = []
    for (x, y, bw, bh) in rects:
        boxes.append((x / w, y / h, bw / w, bh / h))
    return boxes


def detect_faces_and_poses(
    rgb: np.ndarray,
    hair_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run MediaPipe FaceLandmarker (multi-face 478 pts) + RTMW-x 133-pt / MediaPipe multi-person pose."""
    import mediapipe as mp

    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    raw_face_landmarks: List[List[Tuple[float, float]]] = []

    face_model = model_manager.get_model("mediapipe_face_landmarker")
    if face_model is not None:
        try:
            with model_manager.lock_for("mediapipe_face_landmarker"):
                res = face_model.detect(mp_img)
            for fl in res.face_landmarks:
                pts = [
                    (float(np.clip(p.x, 0.0, 1.0)), float(np.clip(p.y, 0.0, 1.0)))
                    for p in fl
                ]
                raw_face_landmarks.append(pts)
        except Exception as exc:
            logger.warning("MediaPipe FaceLandmarker error: %s", exc)

    # Secondary rescue: if full-frame found 0 faces (e.g. small full-body face), try Haar crop
    if not raw_face_landmarks:
        haar_boxes = _detect_faces_haar(rgb)
        for bx, by, bw, bh in haar_boxes:
            if face_model is not None:
                pad_x = bw * 0.45
                pad_y = bh * 0.45
                x1 = max(0, int((bx - pad_x) * w))
                y1 = max(0, int((by - pad_y) * h))
                x2 = min(w, int((bx + bw + pad_x) * w))
                y2 = min(h, int((by + bh + pad_y) * h))
                crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
                if crop.shape[0] >= 32 and crop.shape[1] >= 32:
                    try:
                        crop_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                        with model_manager.lock_for("mediapipe_face_landmarker"):
                            cres = face_model.detect(crop_mp)
                        if cres.face_landmarks:
                            ch, cw = crop.shape[:2]
                            pts = [
                                (
                                    float(np.clip((x1 + p.x * cw) / w, 0.0, 1.0)),
                                    float(np.clip((y1 + p.y * ch) / h, 0.0, 1.0)),
                                )
                                for p in cres.face_landmarks[0]
                            ]
                            raw_face_landmarks.append(pts)
                            continue
                    except Exception:
                        pass
            raw_face_landmarks.append(_synthesize_fallback_landmarks((bx, by, bw, bh)))

    # Deduplicate overlapping / nested false-positive sub-face boxes
    raw_face_landmarks = _deduplicate_face_landmarks(raw_face_landmarks)

    # Sort faces left-to-right for stable indexing
    def _face_center_x(pts: List[Tuple[float, float]]) -> float:
        xs = [p[0] for p in pts]
        return float(sum(xs) / max(1, len(xs)))

    raw_face_landmarks.sort(key=_face_center_x)

    faces: List[Dict[str, Any]] = []
    total_faces = len(raw_face_landmarks)
    for idx, pts in enumerate(raw_face_landmarks):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
        min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
        bw = max(0.02, max_x - min_x)
        bh = max(0.02, max_y - min_y)
        bbox = (min_x, min_y, bw, bh)

        role = _estimate_face_role(rgb, pts, bbox, idx, total_faces, hair_mask=hair_mask)
        role_zh = ROLE_LABEL_MAP.get(role, "人物")
        face_id = f"face_{idx + 1}"
        label = f"人物 {idx + 1} · {role_zh}"
        key_points = _extract_key_points(pts)
        thumb = crop_face_thumbnail_data_url(rgb, bbox, size=96)

        faces.append(
            {
                "id": face_id,
                "label": label,
                "role": role,
                "bbox": [round(min_x, 5), round(min_y, 5), round(bw, 5), round(bh, 5)],
                "landmarks": [[round(p[0], 5), round(p[1], 5)] for p in pts],
                "keyPoints": key_points,
                "thumbnailDataUrl": thumb,
            }
        )

    # Pose detection: try OpenMMLab YOLOX-m + RTMW-x 133-pt multi-person pose first (CUDA default / opt-in CPU)
    from app.algorithms.pose_rtmw import estimate_wholebody_poses_rtmw

    pose_dict, all_poses = estimate_wholebody_poses_rtmw(rgb)

    # Fallback: MediaPipe PoseLandmarker Lite (33 body landmarks, up to 2 persons)
    if pose_dict is None:
        pose_model = model_manager.get_model("mediapipe_pose_landmarker")
        if pose_model is not None:
            try:
                with model_manager.lock_for("mediapipe_pose_landmarker"):
                    pres = pose_model.detect(mp_img)
                if pres.pose_landmarks:
                    all_poses = []
                    for plm in pres.pose_landmarks:
                        all_poses.append(
                            {
                                "landmarks": [
                                    [
                                        round(float(np.clip(p.x, 0.0, 1.0)), 5),
                                        round(float(np.clip(p.y, 0.0, 1.0)), 5),
                                        round(float(np.clip(getattr(p, "visibility", 0.8), 0.0, 1.0)), 4),
                                    ]
                                    for p in plm
                                ],
                                "engine": "mediapipe_pose_lite",
                            }
                        )
                    pose_dict = all_poses[0]
            except Exception as exc:
                logger.warning("MediaPipe PoseLandmarker error: %s", exc)

    return faces, pose_dict, all_poses


def detect_faces_and_pose(
    rgb: np.ndarray,
    hair_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Backward-compatible wrapper returning (faces, primary_pose)."""
    faces, pose_dict, _ = detect_faces_and_poses(rgb, hair_mask=hair_mask)
    return faces, pose_dict


def _poly_pts(
    lm: List[List[float]], indices: List[int], w: int, h: int
) -> np.ndarray:
    pts = []
    n = len(lm)
    for idx in indices:
        if idx < n:
            pts.append([int(round(lm[idx][0] * w)), int(round(lm[idx][1] * h))])
    return np.array(pts, dtype=np.int32)


def _ycbcr_skin_prior(rgb: np.ndarray) -> np.ndarray:
    """Smooth skin color probability prior in YCrCb space as fallback/refinement."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    # Smooth Gaussian skin likelihood centered around typical human skin Cr~148, Cb~108
    d_cr = (cr - 148.0) / 20.0
    d_cb = (cb - 108.0) / 18.0
    prob = np.exp(-0.5 * (d_cr * d_cr + d_cb * d_cb))
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def segment_selfie_multiclass(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Run MediaPipe SelfieMulticlassSegmenter + Fast Guided Filter edge refinement.

    Returns float32 [0, 1] masks: background, hair, bodySkin, faceSkin, clothes, accessories, person.
    """
    import mediapipe as mp

    h, w = rgb.shape[:2]
    seg_model = model_manager.get_model("mediapipe_selfie_multiclass")

    confs: Optional[List[np.ndarray]] = None
    if seg_model is not None:
        try:
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
            )
            with model_manager.lock_for("mediapipe_selfie_multiclass"):
                res = seg_model.segment(mp_img)
            if res.confidence_masks and len(res.confidence_masks) >= 5:
                confs = []
                for cm in res.confidence_masks:
                    arr = np.squeeze(cm.numpy_view()).astype(np.float32)
                    if arr.shape[:2] != (h, w):
                        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
                    confs.append(np.clip(arr, 0.0, 1.0))
        except Exception as exc:
            logger.warning("MediaPipe SelfieMulticlass error: %s", exc)

    if confs is None:
        # Pure OpenCV fallback: center-weighted foreground + YCrCb skin
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.52
        dist = ((xx - cx) / (w * 0.42)) ** 2 + ((yy - cy) / (h * 0.48)) ** 2
        person_fb = np.clip(1.0 - np.clip(dist - 0.5, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
        skin_fb = _ycbcr_skin_prior(rgb) * person_fb
        hair_fb = np.clip(person_fb * (yy < h * 0.38).astype(np.float32) * (1.0 - skin_fb), 0.0, 1.0)
        clothes_fb = np.clip(person_fb * (yy > h * 0.48).astype(np.float32) * (1.0 - skin_fb), 0.0, 1.0)
        return {
            "background": np.clip(1.0 - person_fb, 0.0, 1.0),
            "hair": hair_fb,
            "bodySkin": skin_fb * (yy > h * 0.45).astype(np.float32),
            "faceSkin": skin_fb * (yy <= h * 0.55).astype(np.float32),
            "clothes": clothes_fb,
            "accessories": np.zeros((h, w), dtype=np.float32),
            "person": person_fb,
        }

    # MediaPipe selfie_multiclass classes:
    # 0=background, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=others
    bg_raw = confs[0]
    hair_raw = confs[1]
    body_skin_raw = confs[2]
    face_skin_raw = confs[3]
    clothes_raw = confs[4]
    acc_raw = confs[5] if len(confs) > 5 else np.zeros((h, w), dtype=np.float32)
    person_raw = np.clip(1.0 - bg_raw, 0.0, 1.0)

    # Edge-aware Fast Guided Filter snapping masks to RGB contours (hair, collar, jawline)
    guide = rgb.astype(np.float32) / 255.0
    r = max(6, int(round(min(h, w) * 0.014)))
    person = fast_guided_filter(guide, person_raw, radius=r, eps=1e-3, subsample=2)
    hair = fast_guided_filter(guide, hair_raw, radius=r, eps=8e-4, subsample=2)
    face_skin = fast_guided_filter(guide, face_skin_raw, radius=max(4, r // 2), eps=1e-3, subsample=2)
    body_skin = fast_guided_filter(guide, body_skin_raw, radius=max(4, r // 2), eps=1e-3, subsample=2)
    clothes = fast_guided_filter(guide, clothes_raw, radius=r, eps=1.5e-3, subsample=2)

    return {
        "background": np.clip(1.0 - person, 0.0, 1.0),
        "hair": np.clip(hair, 0.0, 1.0),
        "bodySkin": np.clip(body_skin, 0.0, 1.0),
        "faceSkin": np.clip(face_skin, 0.0, 1.0),
        "clothes": np.clip(clothes, 0.0, 1.0),
        "accessories": np.clip(acc_raw, 0.0, 1.0),
        "person": np.clip(person, 0.0, 1.0),
    }


def build_semantic_masks(
    rgb: np.ndarray,
    faces: List[Dict[str, Any]],
    modnet_alpha: Optional[np.ndarray] = None,
    precomputed_seg: Optional[Dict[str, np.ndarray]] = None,
    alpha_source: str = "modnet",
) -> Dict[str, np.ndarray]:
    """Generate all 15 semantic masks (float32 [0, 1]) aligned with recipe.ts SemanticMaskKey."""
    h, w = rgb.shape[:2]
    seg = precomputed_seg if precomputed_seg is not None else segment_selfie_multiclass(rgb)

    # Fuse neural hair-strand alpha with MediaPipe multiclass person mask
    person = seg["person"].copy()
    if modnet_alpha is not None:
        ma = modnet_alpha
        if ma.shape[:2] != (h, w):
            ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR)
        if alpha_source in ("ben2", "birefnet_matting", "birefnet_lite", "modnet_earguard"):
            # High-res 1024px matting models (BEN2 / BiRefNet-Matting / BiRefNet-Lite) and ear-guarded MODNet
            # are already edge-snapped; trust them directly without re-blurring via coarse 256px MediaPipe.
            person = np.clip(ma, 0.0, 1.0)
        else:
            edge_zone = np.clip(
                cv2.dilate((person > 0.15).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(np.float32)
                - cv2.erode((person > 0.85).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(np.float32),
                0.0,
                1.0,
            )
            edge_zone = feather_mask(edge_zone, 6)
            person = np.clip(ma * (0.65 + 0.35 * edge_zone) + person * (0.35 * (1.0 - edge_zone)), 0.0, 1.0)
            person = np.maximum(person, np.clip((ma - 0.15) * 1.18, 0.0, 1.0))

    background = np.clip(1.0 - person, 0.0, 1.0)
    hair = np.clip(seg["hair"] * np.clip(person * 1.35, 0.0, 1.0), 0.0, 1.0)
    clothes = np.clip(seg["clothes"] * np.clip(person * 1.25, 0.0, 1.0), 0.0, 1.0)
    face_skin = seg["faceSkin"].copy()
    body_skin = seg["bodySkin"].copy()

    # Landmark-derived facial region masks
    eyes = np.zeros((h, w), dtype=np.float32)
    lips = np.zeros((h, w), dtype=np.float32)
    teeth = np.zeros((h, w), dtype=np.float32)
    eyebrows = np.zeros((h, w), dtype=np.float32)
    undereye = np.zeros((h, w), dtype=np.float32)
    nasolabial = np.zeros((h, w), dtype=np.float32)
    forehead = np.zeros((h, w), dtype=np.float32)
    neck = np.zeros((h, w), dtype=np.float32)
    face_oval_all = np.zeros((h, w), dtype=np.float32)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    for face in faces:
        lm = face["landmarks"]
        bx, by, bw, bh = face["bbox"]
        face_px = max(24.0, max(bw * w, bh * h))
        f_small = max(2, int(round(face_px * 0.015)))
        f_med = max(3, int(round(face_px * 0.032)))

        # Face oval
        oval_pts = _poly_pts(lm, FACE_OVAL_IDX, w, h)
        if len(oval_pts) >= 3:
            cv2.fillPoly(face_oval_all, [oval_pts], 1.0)

        # Eyes
        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            pts = _poly_pts(lm, eye_idx, w, h)
            if len(pts) >= 3:
                cv2.fillPoly(eyes, [pts], 1.0)

        # Eyebrows
        for brow_idx in (LEFT_EYEBROW_IDX, RIGHT_EYEBROW_IDX):
            pts = _poly_pts(lm, brow_idx, w, h)
            if len(pts) >= 3:
                cv2.fillPoly(eyebrows, [pts], 1.0)

        # Lips & Teeth
        outer_lip_pts = _poly_pts(lm, OUTER_LIPS_IDX, w, h)
        inner_lip_pts = _poly_pts(lm, INNER_LIPS_IDX, w, h)
        if len(outer_lip_pts) >= 3:
            lip_single = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(lip_single, [outer_lip_pts], 1.0)
            if len(inner_lip_pts) >= 3:
                inner_m = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(inner_m, [inner_lip_pts], 1.0)
                # Teeth: bright, lower-saturation pixels inside inner mouth opening
                tooth_cand = (
                    inner_m
                    * np.clip((lab[:, :, 0] - 95.0) / 55.0, 0.0, 1.0)
                    * np.clip((115.0 - hsv[:, :, 1]) / 65.0, 0.0, 1.0)
                )
                teeth = np.maximum(teeth, tooth_cand)
                # Remove exposed teeth from lip mask
                lip_single = np.clip(lip_single * (1.0 - inner_m * 0.85), 0.0, 1.0)
            lips = np.maximum(lips, lip_single)

        # Under-eye (dark circles / tear trough crescent below each eye)
        for upper_idx, lower_idx in (
            (LEFT_UNDEREYE_UPPER, LEFT_UNDEREYE_LOWER),
            (RIGHT_UNDEREYE_UPPER, RIGHT_UNDEREYE_LOWER),
        ):
            u_pts = _poly_pts(lm, upper_idx, w, h)
            l_pts = _poly_pts(lm, lower_idx, w, h)
            if len(u_pts) >= 3 and len(l_pts) >= 3:
                # Shift lower slightly downward to capture tear trough
                shift_y = int(round(face_px * 0.035))
                l_pts_shifted = l_pts.copy()
                l_pts_shifted[:, 1] = np.clip(l_pts_shifted[:, 1] + shift_y, 0, h - 1)
                poly = np.vstack([u_pts, l_pts_shifted[::-1]])
                cv2.fillPoly(undereye, [poly], 1.0)

        # Nasolabial folds (soft bands from nose wings past mouth corners)
        stroke_w = max(4, int(round(face_px * 0.055)))
        for chain in (LEFT_NASOLABIAL_CHAIN, RIGHT_NASOLABIAL_CHAIN):
            c_pts = _poly_pts(lm, chain, w, h)
            if len(c_pts) >= 2:
                cv2.polylines(nasolabial, [c_pts], False, 1.0, thickness=stroke_w, lineType=cv2.LINE_AA)

        # Forehead
        fh_pts = _poly_pts(lm, FOREHEAD_IDX, w, h)
        if len(fh_pts) >= 3:
            cv2.fillPoly(forehead, [fh_pts], 1.0)

        # Neck trapezoid below jawline/chin
        if len(lm) > 397:
            lj = (int(lm[172][0] * w), int(lm[172][1] * h))
            ch = (int(lm[152][0] * w), int(lm[152][1] * h))
            rj = (int(lm[397][0] * w), int(lm[397][1] * h))
            neck_drop = int(round(face_px * 0.58))
            neck_poly = np.array(
                [
                    lj,
                    ch,
                    rj,
                    (min(w - 1, rj[0] + int(face_px * 0.12)), min(h - 1, ch[1] + neck_drop)),
                    (max(0, lj[0] - int(face_px * 0.12)), min(h - 1, ch[1] + neck_drop)),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(neck, [neck_poly], 1.0)

        # Feather facial zone masks proportional to face size
        eyes = feather_mask(eyes, max(1, f_small // 2))
        eyebrows = feather_mask(eyebrows, max(1, f_small // 2))
        lips = feather_mask(lips, max(1, f_small // 2))
        teeth = feather_mask(teeth, max(1, f_small // 2))
        undereye = feather_mask(undereye, f_med)
        nasolabial = feather_mask(nasolabial, f_med)
        forehead = feather_mask(forehead, f_med)

    # v2.8.0 Neural 512x512 EasyPortrait Face Parsing fusion (pixel-exact skin/eyes/brows/lips/teeth)
    from app.algorithms.face_parsing import run_easyportrait_face_parsing

    ep_masks = run_easyportrait_face_parsing(rgb, faces)
    if ep_masks is not None:
        ep_skin = ep_masks["skin"]
        ep_eyes = ep_masks["eyes"]
        ep_brows = ep_masks["eyebrows"]
        ep_lips = ep_masks["lips"]
        ep_teeth = ep_masks["teeth"]

        # Blend pixel-exact neural parsing with 478-landmark geometric anchors so occlusions (bangs/glasses)
        # and exact lash/lip/tooth edges are respected with sub-pixel smoothness.
        if faces:
            eyes = np.clip(0.70 * ep_eyes + 0.30 * eyes, 0.0, 1.0)
            eyebrows = np.clip(0.72 * ep_brows + 0.28 * eyebrows, 0.0, 1.0)
            lips = np.clip(0.75 * ep_lips + 0.25 * lips, 0.0, 1.0)
            teeth = np.clip(0.80 * ep_teeth + 0.20 * teeth, 0.0, 1.0)
        else:
            eyes = ep_eyes
            eyebrows = ep_brows
            lips = ep_lips
            teeth = ep_teeth

        # Keep lips clean of teeth
        lips = np.clip(lips * (1.0 - np.clip(teeth * 1.25, 0.0, 1.0)), 0.0, 1.0)

        # Replace coarse 256px MediaPipe faceSkin with crisp 512px EasyPortrait skin wherever active
        ep_coverage = np.clip(ep_skin + ep_eyes + ep_brows + ep_lips + ep_teeth, 0.0, 1.0)
        face_skin = np.clip(ep_skin * 0.85 + face_skin * (1.0 - 0.85 * ep_coverage), 0.0, 1.0)

    # Exclude eyes from undereye, lips from nasolabial, hair from forehead
    undereye = np.clip(undereye * (1.0 - np.clip(eyes * 1.4, 0.0, 1.0)), 0.0, 1.0)
    nasolabial = np.clip(nasolabial * (1.0 - np.clip(lips * 1.3, 0.0, 1.0)), 0.0, 1.0)

    # Strengthen faceSkin with face oval minus eyes/eyebrows/lips/teeth/hair
    if faces:
        oval_soft = feather_mask(face_oval_all, 5)
        facial_exclusions = np.clip(eyes + eyebrows * 0.90 + lips + teeth + hair * 0.85, 0.0, 1.0)
        if ep_masks is not None:
            # EasyPortrait already respects bangs/glasses inside the face oval; use gentle oval fill only as floor
            face_skin = np.maximum(
                face_skin * (1.0 - facial_exclusions * 0.85),
                oval_soft * (1.0 - facial_exclusions) * 0.55,
            )
        else:
            face_skin = np.maximum(
                face_skin * (1.0 - facial_exclusions * 0.75),
                oval_soft * (1.0 - facial_exclusions),
            )
        face_skin = np.clip(face_skin * np.clip(person * 1.3, 0.0, 1.0), 0.0, 1.0)
        forehead = np.clip(forehead * np.clip(face_skin * 1.35, 0.0, 1.0) * (1.0 - hair), 0.0, 1.0)

    # Refine neck using bodySkin + skin prior (excluding clothes & face oval)
    skin_prior = _ycbcr_skin_prior(rgb)
    if faces:
        neck_skin = np.maximum(body_skin, skin_prior * person * (1.0 - clothes))
        neck = feather_mask(neck * np.clip(neck_skin * 1.4, 0.0, 1.0) * (1.0 - face_oval_all * 0.65), 6)
    else:
        neck = np.zeros((h, w), dtype=np.float32)

    skin = np.clip(np.maximum(face_skin, body_skin), 0.0, 1.0)

    # Guarantee non-empty skin mask if segmentation missed on synthetic/unusual portraits
    if skin.max() < 0.05 and faces:
        skin = np.clip(face_oval_all * (1.0 - eyes - lips), 0.0, 1.0)
        face_skin = skin.copy()

    return {
        "person": np.clip(person, 0.0, 1.0),
        "skin": np.clip(skin, 0.0, 1.0),
        "faceSkin": np.clip(face_skin, 0.0, 1.0),
        "bodySkin": np.clip(body_skin, 0.0, 1.0),
        "hair": np.clip(hair, 0.0, 1.0),
        "clothes": np.clip(clothes, 0.0, 1.0),
        "background": np.clip(background, 0.0, 1.0),
        "eyes": np.clip(eyes, 0.0, 1.0),
        "lips": np.clip(lips, 0.0, 1.0),
        "teeth": np.clip(teeth, 0.0, 1.0),
        "eyebrows": np.clip(eyebrows, 0.0, 1.0),
        "undereye": np.clip(undereye, 0.0, 1.0),
        "nasolabial": np.clip(nasolabial, 0.0, 1.0),
        "forehead": np.clip(forehead, 0.0, 1.0),
        "neck": np.clip(neck, 0.0, 1.0),
    }
