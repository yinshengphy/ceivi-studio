"""Strict OpenMMLab YOLOX-m HumanArt + RTMW-x Cocktail14 133-Keypoint Multi-Person Pose (2024, Apache-2.0).

Zero-fallback policy:
  - Always runs YOLOX-m + RTMW-x 133-keypoint whole-body pose on both CUDA and CPU.
  - Never falls back to MediaPipe Pose Lite.
  - Raises StrictModelUnavailableError if either ONNX model is missing or fails inference.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.model_manager import StrictModelUnavailableError, model_manager

logger = logging.getLogger("pixcake.pose_rtmw")

_RTMW_W = 288
_RTMW_H = 384
_SIMCC_SPLIT_RATIO = 2.0
_RTMW_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_RTMW_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def detect_person_boxes_yolox(
    rgb: np.ndarray,
    score_thr: float = 0.42,
    max_persons: int = 8,
) -> List[Tuple[float, float, float, float, float]]:
    """Strictly detect person bounding boxes [(x1, y1, x2, y2, score), ...] in pixel coords via YOLOX-m."""
    sess = model_manager.require_model("yolox_person_det")

    h, w = rgb.shape[:2]
    try:
        r = min(640.0 / float(h), 640.0 / float(w))
        nh = max(1, int(round(h * r)))
        nw = max(1, int(round(w * r)))

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        padded = np.full((640, 640, 3), 114.0, dtype=np.float32)
        padded[:nh, :nw] = resized
        inp = np.transpose(padded, (2, 0, 1))[None, :, :, :].astype(np.float32)

        input_name = sess.get_inputs()[0].name
        with model_manager.lock_for("yolox_person_det"):
            dets, labels = sess.run(None, {input_name: inp})

        dets_0 = dets[0]
        labels_0 = labels[0]

        boxes: List[Tuple[float, float, float, float, float]] = []
        for i in range(dets_0.shape[0]):
            if int(labels_0[i]) != 0:
                continue
            x1, y1, x2, y2, score = [float(v) for v in dets_0[i]]
            if score < score_thr:
                continue
            x1 = float(np.clip(x1 / r, 0.0, w - 1))
            y1 = float(np.clip(y1 / r, 0.0, h - 1))
            x2 = float(np.clip(x2 / r, 0.0, w))
            y2 = float(np.clip(y2 / r, 0.0, h))
            if (x2 - x1) >= 24.0 and (y2 - y1) >= 24.0:
                boxes.append((x1, y1, x2, y2, score))

        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes[:max_persons]
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("yolox_person_det", f"ONNX inference failed: {exc}") from exc
    finally:
        model_manager.maybe_release_heavy("yolox_person_det")


def _crop_topdown_box(
    rgb: np.ndarray,
    box: Tuple[float, float, float, float],
    padding: float = 1.25,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """MMPose-style aspect-ratio-preserving 3:4 top-down affine crop to (288, 384)."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = max(16.0, (x2 - x1) * padding)
    bh = max(16.0, (y2 - y1) * padding)

    aspect = float(_RTMW_W) / float(_RTMW_H)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect

    src_pts = np.array(
        [
            [cx - bw * 0.5, cy - bh * 0.5],
            [cx + bw * 0.5, cy - bh * 0.5],
            [cx - bw * 0.5, cy + bh * 0.5],
        ],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(_RTMW_W), 0.0],
            [0.0, float(_RTMW_H)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getAffineTransform(src_pts, dst_pts)
    crop = cv2.warpAffine(
        rgb,
        mat,
        (_RTMW_W, _RTMW_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return crop, (cx, cy), (bw, bh)


def _map_coco_wholebody133_to_mediapipe33(
    kpts_norm: np.ndarray,
    scores: np.ndarray,
) -> List[List[float]]:
    """Map RTMW-x COCO-WholeBody 133 keypoints -> MediaPipe 33-point body schema."""
    n = kpts_norm.shape[0]
    lm33: List[List[float]] = [[0.5, 0.5, 0.0] for _ in range(33)]

    def _set(mp_idx: int, coco_idx: int) -> None:
        if coco_idx < n:
            x, y = float(kpts_norm[coco_idx, 0]), float(kpts_norm[coco_idx, 1])
            s = float(scores[coco_idx])
            lm33[mp_idx] = [
                round(float(np.clip(x, 0.0, 1.0)), 5),
                round(float(np.clip(y, 0.0, 1.0)), 5),
                round(float(np.clip(s, 0.0, 1.0)), 4),
            ]

    _set(0, 0)
    _set(2, 1)
    _set(5, 2)
    _set(7, 3)
    _set(8, 4)
    _set(11, 5)
    _set(12, 6)
    _set(13, 7)
    _set(14, 8)
    _set(15, 9)
    _set(16, 10)
    _set(23, 11)
    _set(24, 12)
    _set(25, 13)
    _set(26, 14)
    _set(27, 15)
    _set(28, 16)

    lm33[1] = lm33[2]
    lm33[3] = lm33[2]
    lm33[4] = lm33[5]
    lm33[6] = lm33[5]

    if n >= 23:
        _set(31, 17)
        _set(29, 19)
        _set(32, 20)
        _set(30, 22)
    if n >= 91:
        _set(9, 23 + 54)
        _set(10, 23 + 48)
    if n >= 133:
        _set(19, 91 + 8)
        _set(17, 91 + 20)
        _set(21, 91 + 4)
        _set(20, 112 + 8)
        _set(18, 112 + 20)
        _set(22, 112 + 4)

    return lm33


def estimate_wholebody_poses_rtmw(
    rgb: np.ndarray,
    max_persons: int = 8,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Strictly run YOLOX-m + RTMW-x 133-keypoint multi-person pose estimation (zero fallback)."""
    pose_sess = model_manager.require_model("rtmw_wholebody_pose")

    h, w = rgb.shape[:2]
    boxes = detect_person_boxes_yolox(rgb, score_thr=0.42, max_persons=max_persons)
    if not boxes:
        return None, []

    poses: List[Dict[str, Any]] = []
    try:
        input_name = pose_sess.get_inputs()[0].name
        for (x1, y1, x2, y2, det_score) in boxes[:max_persons]:
            crop, (cx, cy), (bw, bh) = _crop_topdown_box(rgb, (x1, y1, x2, y2), padding=1.25)
            inp = (crop.astype(np.float32) - _RTMW_MEAN) / _RTMW_STD
            inp = np.transpose(inp, (2, 0, 1))[None, :, :, :].astype(np.float32)

            with model_manager.lock_for("rtmw_wholebody_pose"):
                simcc_x, simcc_y = pose_sess.run(None, {input_name: inp})

            sx = simcc_x[0]
            sy = simcc_y[0]
            x_idx = np.argmax(sx, axis=-1).astype(np.float32)
            y_idx = np.argmax(sy, axis=-1).astype(np.float32)
            max_x = np.max(sx, axis=-1).astype(np.float32)
            max_y = np.max(sy, axis=-1).astype(np.float32)

            raw_conf = np.minimum(max_x, max_y)
            vis = np.clip((raw_conf - 0.5) / 4.0, 0.0, 1.0)

            crop_x = x_idx / _SIMCC_SPLIT_RATIO
            crop_y = y_idx / _SIMCC_SPLIT_RATIO
            orig_x = (cx - bw * 0.5) + (crop_x / float(_RTMW_W)) * bw
            orig_y = (cy - bh * 0.5) + (crop_y / float(_RTMW_H)) * bh

            kpts_norm = np.stack([orig_x / float(w), orig_y / float(h)], axis=-1)
            core_conf = float(np.mean(vis[[0, 5, 6]]))
            if core_conf < 0.18:
                continue

            lm33 = _map_coco_wholebody133_to_mediapipe33(kpts_norm, vis)
            poses.append(
                {
                    "landmarks": lm33,
                    "bbox": [
                        round(x1 / float(w), 5),
                        round(y1 / float(h), 5),
                        round((x2 - x1) / float(w), 5),
                        round((y2 - y1) / float(h), 5),
                    ],
                    "score": round(float(det_score), 4),
                    "engine": "rtmw_x_133",
                    "wholebodyCount": int(kpts_norm.shape[0]),
                }
            )
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("rtmw_wholebody_pose", f"ONNX inference failed: {exc}") from exc
    finally:
        model_manager.maybe_release_heavy("rtmw_wholebody_pose")

    if not poses:
        return None, []
    return poses[0], poses
