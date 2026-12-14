"""Automatic Passerby & Clutter Instance Segmentation — Ceivi-ClutterSeg M (v3.1.0).

Pure ONNX Runtime inference for `ceivi_clutterseg_m.fp16.onnx` (42.9 MiB, 640px letterbox)
with empirically verified protagonist, companion, and held-prop (umbrella/bag/pet) protection rules.
"""

from __future__ import annotations

import base64
import logging
import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from core.model_manager import StrictModelUnavailableError
from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.clutterseg")

COCO_CLUTTER_CLASSES: Dict[int, Tuple[str, str]] = {
    0: ("person", "路人"),
    1: ("bicycle", "自行车"),
    2: ("car", "车辆"),
    3: ("motorcycle", "摩托车"),
    5: ("bus", "公交车"),
    7: ("truck", "卡车"),
    13: ("bench", "长椅"),
    15: ("cat", "猫咪"),
    16: ("dog", "小狗"),
    24: ("backpack", "背包"),
    25: ("umbrella", "雨伞"),
    26: ("handbag", "手提包"),
    28: ("suitcase", "行李箱"),
    39: ("bottle", "水瓶"),
    41: ("cup", "杯子"),
    56: ("chair", "椅子"),
    58: ("potted_plant", "盆栽"),
    67: ("cell_phone", "手机"),
    73: ("book", "书本"),
}
CLUTTER_CLASS_IDS = set(COCO_CLUTTER_CLASSES.keys())
PROP_CLASS_IDS = {15, 16, 24, 25, 26, 28}


def _letterbox_640(rgb: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    r = min(size / float(h), size / float(w))
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, r, pad_x, pad_y


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thr)[0] + 1]
    return keep


def _box_dist_norm(b1: List[float], b2: List[float], w: int, h: int) -> float:
    dx = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2])) / max(1.0, float(w))
    dy = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3])) / max(1.0, float(h))
    return math.hypot(dx, dy)


def classify_protagonist_and_clutter(
    dets: List[Dict[str, Any]],
    w: int,
    h: int,
) -> List[Dict[str, Any]]:
    """Apply Step D verified protagonist / companion / held-prop protection rules.

    Each returned item gains:
      - `category`: "protagonist" | "companion" | "passerby" | "protected_prop" | "clutter"
      - `protected`: bool
      - `recommendedRemove`: bool
      - `zhLabel`: localized Chinese badge label
    """
    persons = [d for d in dets if d["cls"] == 0]
    props = [d for d in dets if d["cls"] in PROP_CLASS_IDS]
    others = [d for d in dets if d["cls"] not in ({0} | PROP_CLASS_IDS)]

    def _p_score(d: Dict[str, Any]) -> float:
        b = d["box"]
        cx = (b[0] + b[2]) * 0.5 / max(1.0, float(w))
        cy = (b[1] + b[3]) * 0.5 / max(1.0, float(h))
        center_w = max(0.2, 1.0 - math.hypot(cx - 0.5, cy - 0.55) * 1.1)
        return float(d["box_area_ratio"]) * center_w

    tagged: List[Dict[str, Any]] = []
    protected_people: List[Dict[str, Any]] = []

    if persons:
        persons_sorted = sorted(persons, key=_p_score, reverse=True)
        primary = persons_sorted[0]
        ps0 = _p_score(primary)

        primary_item = {
            **primary,
            "category": "protagonist",
            "protected": True,
            "recommendedRemove": False,
            "zhLabel": "主角（已保护）",
        }
        protected_people.append(primary_item)
        tagged.append(primary_item)

        for p in persons_sorted[1:]:
            sc = _p_score(p)
            dist = _box_dist_norm(p["box"], primary["box"], w, h)
            is_companion = (sc >= ps0 * 0.35) or (
                dist < 0.015 and p["box_area_ratio"] >= primary["box_area_ratio"] * 0.18
            )
            if is_companion:
                item = {
                    **p,
                    "category": "companion",
                    "protected": True,
                    "recommendedRemove": False,
                    "zhLabel": "同行人物（已保护）",
                }
                protected_people.append(item)
                tagged.append(item)
            else:
                tagged.append(
                    {
                        **p,
                        "category": "passerby",
                        "protected": False,
                        "recommendedRemove": True,
                        "zhLabel": "路人",
                    }
                )

    for pr in props:
        near = any(_box_dist_norm(pr["box"], pp["box"], w, h) < 0.025 for pp in protected_people)
        base_zh = COCO_CLUTTER_CLASSES.get(pr["cls"], (pr["name"], "杂物"))[1]
        if near:
            tagged.append(
                {
                    **pr,
                    "category": "protected_prop",
                    "protected": True,
                    "recommendedRemove": False,
                    "zhLabel": f"{base_zh}（主角道具）",
                }
            )
        else:
            tagged.append(
                {
                    **pr,
                    "category": "clutter",
                    "protected": False,
                    "recommendedRemove": True,
                    "zhLabel": base_zh,
                }
            )

    for ot in others:
        base_zh = COCO_CLUTTER_CLASSES.get(ot["cls"], (ot["name"], "杂物"))[1]
        tagged.append(
            {
                **ot,
                "category": "clutter",
                "protected": False,
                "recommendedRemove": True,
                "zhLabel": base_zh,
            }
        )

    # Sort removable items first (largest/most confident first), protected items last
    tagged.sort(key=lambda d: (0 if d["recommendedRemove"] else 1, -d["conf"], -d["box_area_ratio"]))
    return tagged


def _encode_mask_png_data_url(mask_u8: np.ndarray) -> str:
    ok, enc = cv2.imencode(".png", mask_u8)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def _extract_norm_polygon(mask_u8: np.ndarray) -> List[List[float]]:
    mh, mw = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    largest = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, max(1.0, 0.012 * peri), True)
    pts = approx.reshape(-1, 2)
    return [[round(float(x) / mw, 4), round(float(y) / mh, 4)] for x, y in pts[:48]]


def run_clutterseg_detect(
    rgb: np.ndarray,
    *,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
    mask_max_edge: int = 384,
) -> Dict[str, Any]:
    """Run Ceivi-ClutterSeg M (640px whole-image) and return interactive erase candidates."""
    sess = pro_model_manager.require_session("clutterseg_pro")
    h, w = rgb.shape[:2]
    inp, r, pad_x, pad_y = _letterbox_640(rgb, 640)
    x = np.ascontiguousarray((inp.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])

    resident_all = pro_model_manager.is_resident_all_cuda()
    try:
        in_name = sess.get_inputs()[0].name
        with pro_model_manager.lock_for("clutterseg_pro"):
            out0, out1 = sess.run(None, {in_name: x})
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("clutterseg_pro", f"ONNX inference failed: {exc}") from exc
    finally:
        if not resident_all:
            pro_model_manager.unload_session("clutterseg_pro")

    preds = out0[0].T  # [8400, 116]
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:84]
    mask_coeffs = preds[:, 84:116]

    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]
    valid = (confs >= conf_thr) & np.isin(cls_ids, list(CLUTTER_CLASS_IDS))

    if not np.any(valid):
        return {
            "width": w,
            "height": h,
            "engine": "ceivi_clutterseg_m",
            "candidates": [],
            "summary": {"total": 0, "removable": 0, "protected": 0, "passersby": 0, "clutter": 0},
        }

    boxes_xywh = boxes_xywh[valid]
    confs = confs[valid]
    cls_ids = cls_ids[valid]
    mask_coeffs = mask_coeffs[valid]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = np.clip((cx - bw * 0.5 - pad_x) / r, 0.0, float(w))
    y1 = np.clip((cy - bh * 0.5 - pad_y) / r, 0.0, float(h))
    x2 = np.clip((cx + bw * 0.5 - pad_x) / r, 0.0, float(w))
    y2 = np.clip((cy + bh * 0.5 - pad_y) / r, 0.0, float(h))
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    keep = _nms_boxes(boxes, confs, iou_thr=iou_thr)
    protos = out1[0]  # [32, 160, 160]
    mh, mw = protos.shape[1:]
    protos_flat = protos.reshape(32, -1)

    px1 = max(0, int(round(pad_x / 4.0)))
    py1 = max(0, int(round(pad_y / 4.0)))
    px2 = min(mw, int(round((640 - pad_x) / 4.0)))
    py2 = min(mh, int(round((640 - pad_y) / 4.0)))

    scale_m = min(1.0, float(mask_max_edge) / max(h, w))
    out_mw = max(32, int(round(w * scale_m)))
    out_mh = max(32, int(round(h * scale_m)))

    raw_dets: List[Dict[str, Any]] = []
    for i in keep:
        b = boxes[i]
        bw_o, bh_o = float(b[2] - b[0]), float(b[3] - b[1])
        if bw_o < 4.0 or bh_o < 4.0:
            continue

        m_logit = (mask_coeffs[i] @ protos_flat).reshape(mh, mw)
        m_sig = 1.0 / (1.0 + np.exp(-np.clip(m_logit, -20.0, 20.0)))
        m_valid = m_sig[py1:py2, px1:px2]
        m_resized = cv2.resize(m_valid.astype(np.float32), (out_mw, out_mh), interpolation=cv2.INTER_LINEAR)

        # Clip instance mask cleanly to its bounding box
        bx1_m = max(0, int(math.floor(b[0] / w * out_mw)))
        by1_m = max(0, int(math.floor(b[1] / h * out_mh)))
        bx2_m = min(out_mw, int(math.ceil(b[2] / w * out_mw)))
        by2_m = min(out_mh, int(math.ceil(b[3] / h * out_mh)))
        inst_u8 = np.zeros((out_mh, out_mw), dtype=np.uint8)
        if bx2_m > bx1_m and by2_m > by1_m:
            inst_u8[by1_m:by2_m, bx1_m:bx2_m] = (m_resized[by1_m:by2_m, bx1_m:bx2_m] > 0.5).astype(
                np.uint8
            ) * 255
        area_ratio = float(np.count_nonzero(inst_u8)) / float(out_mw * out_mh)

        cid = int(cls_ids[i])
        en_name = COCO_CLUTTER_CLASSES.get(cid, (str(cid), "杂物"))[0]
        raw_dets.append(
            {
                "cls": cid,
                "name": en_name,
                "conf": float(confs[i]),
                "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                "area_ratio": area_ratio,
                "box_area_ratio": float((bw_o * bh_o) / max(1.0, float(w * h))),
                "_mask_u8": inst_u8,
            }
        )

    classified = classify_protagonist_and_clutter(raw_dets, w, h)

    candidates: List[Dict[str, Any]] = []
    for idx, d in enumerate(classified):
        b = d["box"]
        inst_u8 = d["_mask_u8"]
        candidates.append(
            {
                "id": f"clutter_{idx + 1}",
                "classId": d["cls"],
                "label": d["name"],
                "zhLabel": d["zhLabel"],
                "category": d["category"],
                "confidence": round(float(d["conf"]), 3),
                "bbox": [
                    round(b[0] / w, 4),
                    round(b[1] / h, 4),
                    round((b[2] - b[0]) / w, 4),
                    round((b[3] - b[1]) / h, 4),
                ],
                "areaRatio": round(float(d["area_ratio"]), 4),
                "protected": bool(d["protected"]),
                "recommendedRemove": bool(d["recommendedRemove"]),
                "polygon": _extract_norm_polygon(inst_u8),
                "maskDataUrl": _encode_mask_png_data_url(inst_u8),
            }
        )

    n_removable = sum(1 for c in candidates if c["recommendedRemove"])
    n_passersby = sum(1 for c in candidates if c["category"] == "passerby")
    n_clutter = sum(1 for c in candidates if c["category"] == "clutter")
    return {
        "width": w,
        "height": h,
        "engine": "ceivi_clutterseg_m",
        "candidates": candidates,
        "summary": {
            "total": len(candidates),
            "removable": n_removable,
            "protected": len(candidates) - n_removable,
            "passersby": n_passersby,
            "clutter": n_clutter,
        },
    }
