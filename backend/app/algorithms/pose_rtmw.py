"""OpenMMLab YOLOX-m HumanArt + RTMW-x Cocktail14 133-Keypoint Multi-Person Pose (2024, Apache-2.0).

Replaces single-person MediaPipe Pose Lite on GPU (and optionally on CPU via
PIXCAKE_POSE_ENGINE=rtmw) with multi-person top-down 133-keypoint whole-body pose
estimation (COCO-17 body + 6 feet + 68 face + 42 hands), mapped cleanly to the
33-landmark MediaPipe Pose schema so all frontend body reshaping & group-photo
multi-person liquify work seamlessly.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.device import DEVICE_INFO
from core.model_manager import model_manager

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
) -> Optional[List[Tuple[float, float, float, float, float]]]:
    """Detect person bounding boxes [(x1, y1, x2, y2, score), ...] in pixel coordinates via YOLOX-m."""
    sess = model_manager.get_model("yolox_person_det")
    if sess is None:
        return None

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

        dets_0 = dets[0]  # (N, 5): x1, y1, x2, y2, score
        labels_0 = labels[0]  # (N,)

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

        # Sort by box area descending (primary foreground subject first)
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes[:max_persons]
    except Exception as exc:
        logger.warning("YOLOX-m person detector failed (%s).", exc)
        return None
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

    aspect = float(_RTMW_W) / float(_RTMW_H)  # 0.75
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
    """Map RTMW-x COCO-WholeBody 133 keypoints -> MediaPipe 33-point body schema.

    MediaPipe 33 key indices consumed by frontend body liquify:
      0=nose, 2=L_eye, 5=R_eye, 7=L_ear, 8=R_ear, 9=mouth_L, 10=mouth_R,
      11=L_shoulder, 12=R_shoulder, 13=L_elbow, 14=R_elbow, 15=L_wrist, 16=R_wrist,
      19=L_index, 20=R_index, 23=L_hip, 24=R_hip, 25=L_knee, 26=R_knee,
      27=L_ankle, 28=R_ankle, 29=L_heel, 30=R_heel, 31=L_foot_tip, 32=R_foot_tip.
    """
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

    # COCO-17 body keypoints
    _set(0, 0)  # nose
    _set(2, 1)  # left eye
    _set(5, 2)  # right eye
    _set(7, 3)  # left ear
    _set(8, 4)  # right ear
    _set(11, 5)  # left shoulder
    _set(12, 6)  # right shoulder
    _set(13, 7)  # left elbow
    _set(14, 8)  # right elbow
    _set(15, 9)  # left wrist
    _set(16, 10)  # right wrist
    _set(23, 11)  # left hip
    _set(24, 12)  # right hip
    _set(25, 13)  # left knee
    _set(26, 14)  # right knee
    _set(27, 15)  # left ankle
    _set(28, 16)  # right ankle

    # Inner/outer eye approximations from eye anchors
    lm33[1] = lm33[2]
    lm33[3] = lm33[2]
    lm33[4] = lm33[5]
    lm33[6] = lm33[5]

    # COCO-WholeBody feet (17..22): 17=L_big_toe, 19=L_heel, 20=R_big_toe, 22=R_heel
    if n >= 23:
        _set(31, 17)
        _set(29, 19)
        _set(32, 20)
        _set(30, 22)
    # COCO-WholeBody face (23..90): 23+48=mouth_right(viewer-left), 23+54=mouth_left(viewer-right)
    if n >= 91:
        _set(9, 23 + 54)
        _set(10, 23 + 48)
    # COCO-WholeBody hands (91..111 left hand, 112..132 right hand)
    if n >= 133:
        _set(19, 91 + 8)  # left index tip
        _set(17, 91 + 20)  # left pinky tip
        _set(21, 91 + 4)  # left thumb tip
        _set(20, 112 + 8)  # right index tip
        _set(18, 112 + 20)  # right pinky tip
        _set(22, 112 + 4)  # right thumb tip

    return lm33


def estimate_wholebody_poses_rtmw(
    rgb: np.ndarray,
    max_persons: int = 8,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run YOLOX-m + RTMW-x 133-keypoint multi-person pose estimation.

    Returns:
        (primary_pose_dict, all_poses_list)
        Both are compatible with BodyPose (`landmarks: [[x, y, vis], ...]` of length 33).
    """
    if DEVICE_INFO.pose_engine != "rtmw":
        return None, []

    pose_sess = model_manager.get_model("rtmw_wholebody_pose")
    if pose_sess is None:
        return None, []

    h, w = rgb.shape[:2]
    boxes = detect_person_boxes_yolox(rgb, score_thr=0.42, max_persons=max_persons)
    if not boxes:
        # Close-up portrait rescue: treat full frame as single person candidate
        boxes = [(0.0, 0.0, float(w), float(h), 0.75)]

    poses: List[Dict[str, Any]] = []
    try:
        input_name = pose_sess.get_inputs()[0].name
        for (x1, y1, x2, y2, det_score) in boxes[:max_persons]:
            crop, (cx, cy), (bw, bh) = _crop_topdown_box(rgb, (x1, y1, x2, y2), padding=1.25)
            inp = (crop.astype(np.float32) - _RTMW_MEAN) / _RTMW_STD
            inp = np.transpose(inp, (2, 0, 1))[None, :, :, :].astype(np.float32)

            with model_manager.lock_for("rtmw_wholebody_pose"):
                simcc_x, simcc_y = pose_sess.run(None, {input_name: inp})

            sx = simcc_x[0]  # (133, 576)
            sy = simcc_y[0]  # (133, 768)
            x_idx = np.argmax(sx, axis=-1).astype(np.float32)
            y_idx = np.argmax(sy, axis=-1).astype(np.float32)
            max_x = np.max(sx, axis=-1).astype(np.float32)
            max_y = np.max(sy, axis=-1).astype(np.float32)

            # SimCC logits typically peak around 3.0~10.0 for confident joints
            raw_conf = np.minimum(max_x, max_y)
            vis = np.clip((raw_conf - 0.5) / 4.0, 0.0, 1.0)

            # Map crop pixel coordinates back to original image normalized [0, 1]
            crop_x = x_idx / _SIMCC_SPLIT_RATIO  # [0..288]
            crop_y = y_idx / _SIMCC_SPLIT_RATIO  # [0..384]
            orig_x = (cx - bw * 0.5) + (crop_x / float(_RTMW_W)) * bw
            orig_y = (cy - bh * 0.5) + (crop_y / float(_RTMW_H)) * bh

            kpts_norm = np.stack([orig_x / float(w), orig_y / float(h)], axis=-1)

            # Reject bogus full-frame fallback if core upper-body joints have very low confidence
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
    except Exception as exc:
        logger.warning("RTMW-x 133-keypoint pose estimation failed (%s); falling back to MediaPipe.", exc)
        return None, []
    finally:
        model_manager.maybe_release_heavy("rtmw_wholebody_pose")

    if not poses:
        return None, []

    return poses[0], poses
