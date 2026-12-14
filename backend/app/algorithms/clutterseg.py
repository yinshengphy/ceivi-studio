"""Automatic Passerby & Clutter Instance Segmentation — Official YOLO11x-seg + SAM 2.1 Small (v3.3.0).

Pure ONNX Runtime inference for:
  - `yolo11x_seg_800.fp16.onnx` (118.8 MiB, 800px letterbox FP16)
  - `sam21_small_encoder.fp16.onnx` (66.0 MiB, 1024px FP16) + `sam21_small_decoder.fp16.onnx` (15.8 MiB)
upgraded with:
  1. Focus-plane sharpness (`lap90`) + optional MediaPipe face-ownership gating so blurred
     background passersby standing behind the protagonist are NEVER misclassified as companions.
  2. Universal held/attached prop protection (mask/bbox overlap + focus-plane agreement + expanded
     handheld prop classes including `book`, `cell_phone`, `cup`, `bottle`, overhead `umbrella`).
  3. Targeted background-quadrant tiling + two-tier blurred-passerby recall (`conf >= 0.18`)
     for distant/occluded crowds.
  4. Anti-protagonist mask subtraction (`passerby_mask & ~protagonist_core`) + SAM 2.1 pixel-exact
     silhouettes (512px) for crisp pixel overlays & clean ObjectClear removal.
"""

from __future__ import annotations

import base64
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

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
# Handheld / carried / companion portrait props (protected when near/overlapping protagonist in-focus)
PROP_CLASS_IDS = {15, 16, 24, 25, 26, 28, 39, 41, 67, 73}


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


def _box_ioa(inner: List[float], outer: List[float]) -> float:
    """Intersection over inner box area (how much of `inner` sits inside `outer`)."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _mask_ioa(inner_u8: Optional[np.ndarray], outer_u8: Optional[np.ndarray]) -> float:
    if inner_u8 is None or outer_u8 is None or inner_u8.shape != outer_u8.shape:
        return 0.0
    in_b = inner_u8 > 127
    cnt = int(np.count_nonzero(in_b))
    if cnt == 0:
        return 0.0
    # Slight dilation on outer person silhouette covers hands/arms holding a prop
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    out_b = cv2.dilate(outer_u8, k) > 127
    return float(np.count_nonzero(in_b & out_b)) / float(cnt)


def _point_in_box(px: float, py: float, box: List[float]) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def _compute_laplacian_map(rgb: np.ndarray) -> np.ndarray:
    """Compute unsigned Laplacian focus-sharpness map at native full input resolution.

    Computing at native resolution (never downscaled to 512px) is critical: downscaling destroys
    fine in-focus detail (hair/knit texture) while making low-frequency blurred patterns (e.g.
    striped sweaters in background bokeh) appear artificially sharp.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))


def _erode_mask_interior(mask_u8: np.ndarray, min_pixels: int = 32) -> np.ndarray:
    """Erode a binary mask inward to exclude boundary pixels touching sharp foreground occluders."""
    ys, xs = np.where(mask_u8 > 127)
    if ys.size < min_pixels:
        return mask_u8
    min_span = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    er = max(2, min(10, int(round(min_span * 0.12))))
    for r in (er, max(1, er // 2)):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        cand = cv2.erode(mask_u8, k)
        if int(np.count_nonzero(cand > 127)) >= min_pixels:
            return cand
    return mask_u8


def _measure_det_sharpness(
    lap_map: np.ndarray,
    mask_u8: Optional[np.ndarray],
    box: List[float],
    w: int,
    h: int,
) -> Tuple[float, float]:
    """Return (lap90, lapMean) measuring native-resolution optical focus sharpness on mask interior."""
    lh, lw = lap_map.shape[:2]
    vals: np.ndarray
    if mask_u8 is not None and mask_u8.size > 0:
        core_u8 = _erode_mask_interior(mask_u8)
        if core_u8.shape != (lh, lw):
            # Sample inside bbox crop only to avoid full-frame mask resize overhead
            x1 = max(0, int(math.floor(box[0] / max(1.0, float(w)) * lw)))
            y1 = max(0, int(math.floor(box[1] / max(1.0, float(h)) * lh)))
            x2 = min(lw, int(math.ceil(box[2] / max(1.0, float(w)) * lw)))
            y2 = min(lh, int(math.ceil(box[3] / max(1.0, float(h)) * lh)))
            if x2 > x1 and y2 > y1:
                mh, mw = core_u8.shape[:2]
                mx1 = max(0, int(math.floor(box[0] / max(1.0, float(w)) * mw)))
                my1 = max(0, int(math.floor(box[1] / max(1.0, float(h)) * mh)))
                mx2 = min(mw, int(math.ceil(box[2] / max(1.0, float(w)) * mw)))
                my2 = min(mh, int(math.ceil(box[3] / max(1.0, float(h)) * mh)))
                if mx2 > mx1 and my2 > my1:
                    sub_m = cv2.resize(
                        core_u8[my1:my2, mx1:mx2],
                        (x2 - x1, y2 - y1),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    sel = sub_m > 127
                    vals = lap_map[y1:y2, x1:x2][sel] if int(np.count_nonzero(sel)) >= 16 else np.empty(0, np.float32)
                else:
                    vals = np.empty(0, dtype=np.float32)
            else:
                vals = np.empty(0, dtype=np.float32)
        else:
            sel = core_u8 > 127
            vals = lap_map[sel] if int(np.count_nonzero(sel)) >= 16 else np.empty(0, dtype=np.float32)
    else:
        vals = np.empty(0, dtype=np.float32)

    if vals.size < 16:
        x1 = max(0, int(math.floor(box[0] / max(1.0, float(w)) * lw)))
        y1 = max(0, int(math.floor(box[1] / max(1.0, float(h)) * lh)))
        x2 = min(lw, int(math.ceil(box[2] / max(1.0, float(w)) * lw)))
        y2 = min(lh, int(math.ceil(box[3] / max(1.0, float(h)) * lh)))
        if x2 > x1 and y2 > y1:
            vals = lap_map[y1:y2, x1:x2].reshape(-1)
    if vals.size == 0:
        return 0.0, 0.0
    return float(np.percentile(vals, 90)), float(np.mean(vals))


def _person_owns_face(
    person_box: List[float],
    face_boxes_norm: Optional[List[List[float]]],
    w: int,
    h: int,
) -> bool:
    """Check whether any MediaPipe-detected face center lies inside the upper 60% of a person box."""
    if not face_boxes_norm:
        return False
    px1, py1, px2, py2 = person_box
    ph = max(1.0, py2 - py1)
    upper_y2 = py1 + ph * 0.65
    for fb in face_boxes_norm:
        if len(fb) < 4:
            continue
        fcx = (fb[0] + fb[2] * 0.5) * w
        fcy = (fb[1] + fb[3] * 0.5) * h
        if px1 <= fcx <= px2 and py1 <= fcy <= upper_y2:
            return True
    return False


def classify_protagonist_and_clutter(
    dets: List[Dict[str, Any]],
    w: int,
    h: int,
    *,
    face_boxes_norm: Optional[List[List[float]]] = None,
) -> List[Dict[str, Any]]:
    """Classify detections into protagonist, companion, passerby, protected_prop, and clutter.

    v3.2.0 Upgrades:
      - Focus-plane sharpness (`lap90`) + MediaPipe face ownership prevent out-of-focus background
        passersby standing behind the protagonist from being misclassified as companions.
      - Universal held/attached prop protection: any non-person object overlapping a protected
        person (e.g., book held in arms, phone, cup, umbrella) and in the same focus plane is
        automatically protected.
    """
    persons = [d for d in dets if d["cls"] == 0]
    props = [d for d in dets if d["cls"] in PROP_CLASS_IDS]
    others = [d for d in dets if d["cls"] not in ({0} | PROP_CLASS_IDS)]

    # Reference sharpness among detected people (when available)
    person_laps = [float(p["lap90"]) for p in persons if "lap90" in p and float(p["lap90"]) > 0]
    has_sharpness = len(person_laps) > 0
    ref_lap = max(15.0, float(np.percentile(person_laps, 85))) if has_sharpness else 0.0

    def _p_score(d: Dict[str, Any]) -> float:
        b = d["box"]
        cx = (b[0] + b[2]) * 0.5 / max(1.0, float(w))
        cy = (b[1] + b[3]) * 0.5 / max(1.0, float(h))
        center_w = max(0.2, 1.0 - math.hypot(cx - 0.5, cy - 0.55) * 1.1)
        sharp_w = 1.0
        if has_sharpness and "lap90" in d:
            sharp_w = 0.60 + 0.55 * min(1.5, float(d["lap90"]) / max(15.0, ref_lap))
        face_w = 1.45 if _person_owns_face(b, face_boxes_norm, w, h) else 1.0
        return float(d["box_area_ratio"]) * center_w * sharp_w * face_w

    tagged: List[Dict[str, Any]] = []
    protected_people: List[Dict[str, Any]] = []
    primary_lap90: float = 0.0

    if persons:
        persons_sorted = sorted(persons, key=_p_score, reverse=True)
        primary = persons_sorted[0]
        ps0 = _p_score(primary)
        primary_lap90 = float(primary.get("lap90", 0.0))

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
            p_lap90 = float(p.get("lap90", 0.0))
            p_has_face = _person_owns_face(p["box"], face_boxes_norm, w, h)

            geom_companion = (sc >= ps0 * 0.35) or (
                dist < 0.015 and p["box_area_ratio"] >= primary["box_area_ratio"] * 0.18
            )
            # Focus-plane gate: heavily bokeh-blurred person behind protagonist is a passerby, NOT a companion!
            if has_sharpness and primary_lap90 >= 22.0 and "lap90" in p:
                focus_ratio = p_lap90 / max(1.0, primary_lap90)
                in_focus_plane = (focus_ratio >= 0.55) or p_has_face
            else:
                in_focus_plane = True

            is_companion = geom_companion and in_focus_plane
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

    def _is_held_or_attached_prop(obj: Dict[str, Any], is_prop_cls: bool) -> bool:
        if not protected_people:
            return False
        ob = obj["box"]
        ocx = (ob[0] + ob[2]) * 0.5
        ocy = (ob[1] + ob[3]) * 0.5
        obj_lap90 = float(obj.get("lap90", 0.0))
        obj_mask = obj.get("_mask_u8")

        for pp in protected_people:
            pb = pp["box"]
            # 1. Strong spatial overlap / containment (e.g., book held in protagonist's arms!)
            ioa_b = _box_ioa(ob, pb)
            ioa_m = _mask_ioa(obj_mask, pp.get("_mask_u8"))
            center_inside = _point_in_box(ocx, ocy, pb)
            strongly_attached = (ioa_m >= 0.30) or (ioa_b >= 0.45) or (center_inside and ioa_b >= 0.25)

            if strongly_attached:
                if has_sharpness and primary_lap90 >= 22.0 and "lap90" in obj:
                    # Held/carried items sit at or near the protagonist's focal plane
                    if obj_lap90 >= primary_lap90 * 0.42:
                        return True
                else:
                    return True

            # 2. Classic nearby prop classes (umbrella above head, bag at side, pet near feet)
            if is_prop_cls:
                dist = _box_dist_norm(ob, pb, w, h)
                max_dist = 0.06 if obj["cls"] == 25 else 0.025
                if dist < max_dist:
                    if has_sharpness and primary_lap90 >= 22.0 and "lap90" in obj:
                        # Reject severely blurred background handbags belonging to passersby
                        if obj_lap90 >= primary_lap90 * 0.35:
                            return True
                    else:
                        return True
        return False

    for pr in props:
        base_zh = COCO_CLUTTER_CLASSES.get(pr["cls"], (pr["name"], "杂物"))[1]
        if _is_held_or_attached_prop(pr, is_prop_cls=True):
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
        if _is_held_or_attached_prop(ot, is_prop_cls=False):
            tagged.append(
                {
                    **ot,
                    "category": "protected_prop",
                    "protected": True,
                    "recommendedRemove": False,
                    "zhLabel": f"{base_zh}（主角道具）",
                }
            )
        else:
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
    approx = cv2.approxPolyDP(largest, max(0.8, 0.0045 * peri), True)
    pts = approx.reshape(-1, 2)
    if len(pts) > 96:
        step = max(1, len(pts) // 96)
        pts = pts[::step]
    return [[round(float(x) / mw, 4), round(float(y) / mh, 4)] for x, y in pts]


def _infer_yolo_seg_crop(
    sess: Any,
    in_meta: Any,
    crop_rgb: np.ndarray,
    *,
    offset_x: int,
    offset_y: int,
    full_w: int,
    full_h: int,
    out_mw: int,
    out_mh: int,
    min_conf: float,
    iou_thr: float,
    mask_thr: float = 0.42,
) -> List[Dict[str, Any]]:
    """Run YOLO11-seg (800px FP16 or 640px) on a crop/full image and map boxes + masks to full coords."""
    ch, cw = crop_rgb.shape[:2]
    in_name = in_meta.name
    in_shape = getattr(in_meta, "shape", ())
    imgsz = int(in_shape[2]) if len(in_shape) >= 3 and isinstance(in_shape[2], int) and in_shape[2] > 0 else 800
    x_dtype = np.float16 if "float16" in str(getattr(in_meta, "type", "")) else np.float32

    inp, r, pad_x, pad_y = _letterbox_640(crop_rgb, imgsz)
    x = np.ascontiguousarray((inp.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].astype(x_dtype))

    with pro_model_manager.lock_for("clutterseg_pro"):
        out0, out1 = sess.run(None, {in_name: x})

    preds = out0[0].astype(np.float32).T
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:84]
    mask_coeffs = preds[:, 84:116]

    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]
    valid = (confs >= min_conf) & np.isin(cls_ids, list(CLUTTER_CLASS_IDS))
    if not np.any(valid):
        return []

    boxes_xywh = boxes_xywh[valid]
    confs = confs[valid]
    cls_ids = cls_ids[valid]
    mask_coeffs = mask_coeffs[valid]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = np.clip((cx - bw * 0.5 - pad_x) / r, 0.0, float(cw))
    y1 = np.clip((cy - bh * 0.5 - pad_y) / r, 0.0, float(ch))
    x2 = np.clip((cx + bw * 0.5 - pad_x) / r, 0.0, float(cw))
    y2 = np.clip((cy + bh * 0.5 - pad_y) / r, 0.0, float(ch))
    boxes_local = np.stack([x1, y1, x2, y2], axis=1)

    keep = _nms_boxes(boxes_local, confs, iou_thr=iou_thr)
    protos = out1[0].astype(np.float32)  # [32, imgsz/4, imgsz/4]
    mh, mw = protos.shape[1:]
    protos_flat = protos.reshape(32, -1)

    proto_stride = float(imgsz) / float(max(1, mw))
    px1 = max(0, int(round(pad_x / proto_stride)))
    py1 = max(0, int(round(pad_y / proto_stride)))
    px2 = min(mw, int(round((imgsz - pad_x) / proto_stride)))
    py2 = min(mh, int(round((imgsz - pad_y) / proto_stride)))

    dst_x1 = max(0, int(round(offset_x / float(full_w) * out_mw)))
    dst_y1 = max(0, int(round(offset_y / float(full_h) * out_mh)))
    dst_x2 = min(out_mw, int(round((offset_x + cw) / float(full_w) * out_mw)))
    dst_y2 = min(out_mh, int(round((offset_y + ch) / float(full_h) * out_mh)))
    dst_w = max(1, dst_x2 - dst_x1)
    dst_h = max(1, dst_y2 - dst_y1)

    dets: List[Dict[str, Any]] = []
    for i in keep:
        bl = boxes_local[i]
        bw_o, bh_o = float(bl[2] - bl[0]), float(bl[3] - bl[1])
        if bw_o < 4.0 or bh_o < 4.0:
            continue

        fx1 = float(np.clip(bl[0] + offset_x, 0.0, float(full_w)))
        fy1 = float(np.clip(bl[1] + offset_y, 0.0, float(full_h)))
        fx2 = float(np.clip(bl[2] + offset_x, 0.0, float(full_w)))
        fy2 = float(np.clip(bl[3] + offset_y, 0.0, float(full_h)))

        m_logit = (mask_coeffs[i] @ protos_flat).reshape(mh, mw)
        m_sig = 1.0 / (1.0 + np.exp(-np.clip(m_logit, -20.0, 20.0)))
        m_valid = m_sig[py1:py2, px1:px2]
        m_crop = cv2.resize(m_valid.astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)

        inst_u8 = np.zeros((out_mh, out_mw), dtype=np.uint8)
        bx1_m = max(dst_x1, int(math.floor(fx1 / full_w * out_mw)))
        by1_m = max(dst_y1, int(math.floor(fy1 / full_h * out_mh)))
        bx2_m = min(dst_x2, int(math.ceil(fx2 / full_w * out_mw)))
        by2_m = min(dst_y2, int(math.ceil(fy2 / full_h * out_mh)))
        if bx2_m > bx1_m and by2_m > by1_m:
            sub = m_crop[by1_m - dst_y1 : by2_m - dst_y1, bx1_m - dst_x1 : bx2_m - dst_x1]
            inst_u8[by1_m:by2_m, bx1_m:bx2_m] = (sub > mask_thr).astype(np.uint8) * 255

        cid = int(cls_ids[i])
        en_name = COCO_CLUTTER_CLASSES.get(cid, (str(cid), "杂物"))[0]
        dets.append(
            {
                "cls": cid,
                "name": en_name,
                "conf": float(confs[i]),
                "box": [fx1, fy1, fx2, fy2],
                "area_ratio": float(np.count_nonzero(inst_u8)) / float(out_mw * out_mh),
                "box_area_ratio": float(((fx2 - fx1) * (fy2 - fy1)) / max(1.0, float(full_w * full_h))),
                "_mask_u8": inst_u8,
            }
        )
    return dets


def _refine_masks_with_sam21(
    rgb: np.ndarray,
    dets: List[Dict[str, Any]],
    out_mw: int,
    out_mh: int,
) -> bool:
    """Refine YOLO11x-seg box detections into crisp pixel-accurate masks via official SAM 2.1 Small (1024px)."""
    if not dets or not pro_model_manager.is_sam21_active():
        return False

    h, w = rgb.shape[:2]
    serialize = pro_model_manager.serialize_heavy_erase_cuda()
    sess_se = None
    sess_sd = None
    try:
        # Phase 1: SAM 2.1 Small Image Encoder (1024x1024 ImageNet-normalized, runs ONCE per photo)
        im1024 = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        im1024 = np.ascontiguousarray(((im1024 - mean) / std).transpose(2, 0, 1)[None], dtype=np.float32)

        sess_se = pro_model_manager.require_session("sam21_encoder")
        with pro_model_manager.lock_for("sam21_encoder"):
            hr0, hr1, emb = sess_se.run(None, {"image": im1024})

        if serialize:
            sess_se = None
            pro_model_manager.unload_session("sam21_encoder")

        # Phase 2: SAM 2.1 Small Prompt + Mask Decoder (one lightweight box prompt per detection)
        sess_sd = pro_model_manager.require_session("sam21_decoder")
        sx, sy = 1024.0 / float(w), 1024.0 / float(h)
        lbl = np.array([[2, 3]], dtype=np.int64)
        with pro_model_manager.lock_for("sam21_decoder"):
            for d in dets:
                b = d["box"]
                pts = np.array([[[b[0] * sx, b[1] * sy], [b[2] * sx, b[3] * sy]]], dtype=np.float32)
                masks_lo, ious = sess_sd.run(
                    None,
                    {
                        "image_embed": emb,
                        "high_res_feats_0": hr0,
                        "high_res_feats_1": hr1,
                        "point_coords": pts,
                        "point_labels": lbl,
                    },
                )
                bi = int(np.argmax(ious[0]))
                best_iou = float(ious[0, bi])
                m_out = cv2.resize(
                    masks_lo[0, bi].astype(np.float32),
                    (out_mw, out_mh),
                    interpolation=cv2.INTER_LINEAR,
                )
                m_u8 = (m_out > 0.0).astype(np.uint8) * 255
                if np.count_nonzero(m_u8) >= 16:
                    d["_mask_u8"] = m_u8
                    d["area_ratio"] = float(np.count_nonzero(m_u8)) / float(out_mw * out_mh)
                    d["samIou"] = round(best_iou, 3)

        if serialize:
            sess_sd = None
            pro_model_manager.unload_session("sam21_decoder")
        return True
    except Exception as exc:
        logger.warning("SAM 2.1 mask refinement failed, keeping YOLO11x-seg masks: %s", exc)
        return False
    finally:
        sess_se = None
        sess_sd = None
        if serialize:
            pro_model_manager.unload_session("sam21_encoder")
            pro_model_manager.unload_session("sam21_decoder")


def _merge_tiled_detections(
    base_dets: List[Dict[str, Any]],
    tile_dets: List[Dict[str, Any]],
    iou_thr: float = 0.45,
) -> List[Dict[str, Any]]:
    """Merge extra background-tile detections into base whole-image detections without duplicating."""
    merged = list(base_dets)
    for td in tile_dets:
        tb = td["box"]
        t_area = max(1e-6, (tb[2] - tb[0]) * (tb[3] - tb[1]))
        dup = False
        for bd in merged:
            if bd["cls"] != td["cls"]:
                continue
            bb = bd["box"]
            ix1 = max(tb[0], bb[0])
            iy1 = max(tb[1], bb[1])
            ix2 = min(tb[2], bb[2])
            iy2 = min(tb[3], bb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            b_area = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
            iou = inter / (t_area + b_area - inter + 1e-6)
            ioa_t = inter / t_area
            # Never discard a small background passerby whose bbox sits inside a huge foreground protagonist bbox
            if iou >= iou_thr or (ioa_t >= 0.72 and b_area <= t_area * 2.5):
                if td["conf"] >= bd["conf"] * 0.85 and bd.get("_mask_u8") is not None and td.get("_mask_u8") is not None:
                    bd["_mask_u8"] = np.maximum(bd["_mask_u8"], td["_mask_u8"])
                dup = True
                break
        if not dup:
            merged.append(td)
    return merged


def run_clutterseg_detect(
    rgb: np.ndarray,
    *,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
    mask_max_edge: int = 512,
    face_boxes_norm: Optional[List[List[float]]] = None,
    enable_bg_tiling: bool = True,
) -> Dict[str, Any]:
    """Run Official YOLO11x-seg (800px) + SAM 2.1 Small (1024px) with focus-plane gating & prop protection."""
    serialize = pro_model_manager.serialize_heavy_erase_cuda()
    if serialize:
        pro_model_manager.prepare_cuda_headroom(
            keep=("clutterseg_pro",),
            min_free_vram_mb=1600,
            force=True,
        )
    sess = pro_model_manager.require_session("clutterseg_pro")
    h, w = rgb.shape[:2]
    scale_m = min(1.0, float(mask_max_edge) / max(h, w))
    out_mw = max(32, int(round(w * scale_m)))
    out_mh = max(32, int(round(h * scale_m)))

    # Two-tier confidence: internally allow blurred background person recall down to 0.18
    low_passerby_conf = min(conf_thr, 0.18)
    try:
        in_meta = sess.get_inputs()[0]
        raw_dets = _infer_yolo_seg_crop(
            sess,
            in_meta,
            rgb,
            offset_x=0,
            offset_y=0,
            full_w=w,
            full_h=h,
            out_mw=out_mw,
            out_mh=out_mh,
            min_conf=low_passerby_conf,
            iou_thr=iou_thr,
            mask_thr=0.40,
        )

        # Optional targeted lower-half background tiling for small/occluded crowds
        if enable_bg_tiling and max(h, w) >= 560:
            ty0 = int(h * 0.35)
            th_crop = h - ty0
            tw_crop = int(w * 0.60)
            if th_crop >= 160 and tw_crop >= 160:
                tile_specs = [
                    (0, ty0, tw_crop, h),
                    (w - tw_crop, ty0, w, h),
                ]
                extra_dets: List[Dict[str, Any]] = []
                for tx1, ty1, tx2, ty2 in tile_specs:
                    crop = rgb[ty1:ty2, tx1:tx2]
                    td = _infer_yolo_seg_crop(
                        sess,
                        in_meta,
                        crop,
                        offset_x=tx1,
                        offset_y=ty1,
                        full_w=w,
                        full_h=h,
                        out_mw=out_mw,
                        out_mh=out_mh,
                        min_conf=max(0.20, low_passerby_conf),
                        iou_thr=iou_thr,
                        mask_thr=0.40,
                    )
                    for item in td:
                        if item["box_area_ratio"] <= 0.16:
                            extra_dets.append(item)
                if extra_dets:
                    raw_dets = _merge_tiled_detections(raw_dets, extra_dets, iou_thr=iou_thr)
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        raise StrictModelUnavailableError("clutterseg_pro", f"ONNX inference failed: {exc}") from exc
    finally:
        sess = None
        if serialize:
            pro_model_manager.unload_session("clutterseg_pro")

    engine_name = "yolo11x_seg"
    if not raw_dets:
        return {
            "width": w,
            "height": h,
            "engine": engine_name,
            "candidates": [],
            "summary": {"total": 0, "removable": 0, "protected": 0, "passersby": 0, "clutter": 0},
        }

    # Refine all kept detections with official Meta SAM 2.1 Hiera-Small (1024px) for pixel-exact silhouettes
    if _refine_masks_with_sam21(rgb, raw_dets, out_mw, out_mh):
        engine_name = "yolo11x_seg+sam21_small"

    # Measure focus sharpness at native resolution so blurred passersby separate cleanly from sharp subjects
    lap_map = _compute_laplacian_map(rgb)
    for d in raw_dets:
        lap90, lap_mean = _measure_det_sharpness(lap_map, d.get("_mask_u8"), d["box"], w, h)
        d["lap90"] = round(lap90, 2)
        d["lapMean"] = round(lap_mean, 2)

    # Filter out low-confidence non-person detections below `conf_thr`, while keeping blurred background passersby >= 0.18
    prelim_persons = [d for d in raw_dets if d["cls"] == 0 and d["conf"] >= conf_thr]
    max_person_lap = max((d["lap90"] for d in prelim_persons), default=0.0)
    filtered_dets: List[Dict[str, Any]] = []
    for d in raw_dets:
        if d["conf"] >= conf_thr:
            filtered_dets.append(d)
        elif d["cls"] == 0 and d["conf"] >= low_passerby_conf:
            if max_person_lap >= 22.0 and d["lap90"] < max_person_lap * 0.65 and d["box_area_ratio"] < 0.15:
                filtered_dets.append(d)

    if not filtered_dets:
        return {
            "width": w,
            "height": h,
            "engine": engine_name,
            "candidates": [],
            "summary": {"total": 0, "removable": 0, "protected": 0, "passersby": 0, "clutter": 0},
        }

    classified = classify_protagonist_and_clutter(
        filtered_dets,
        w,
        h,
        face_boxes_norm=face_boxes_norm,
    )

    # Build combined protected-subject mask (protagonist + companions + protected props) to prevent erosion
    protected_union = np.zeros((out_mh, out_mw), dtype=np.uint8)
    for d in classified:
        if d["protected"] and d.get("_mask_u8") is not None:
            protected_union = np.maximum(protected_union, d["_mask_u8"])
    has_protected = np.count_nonzero(protected_union) > 0
    if has_protected:
        prot_guard = cv2.dilate(protected_union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    else:
        prot_guard = protected_union

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates: List[Dict[str, Any]] = []
    for d in classified:
        b = d["box"]
        inst_u8 = d["_mask_u8"].copy()
        if d["recommendedRemove"]:
            inst_u8 = cv2.morphologyEx(inst_u8, cv2.MORPH_CLOSE, close_k)
            cnts, _ = cv2.findContours(inst_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(inst_u8, cnts, -1, 255, thickness=cv2.FILLED)
            if has_protected:
                inst_u8 = np.where(prot_guard > 127, 0, inst_u8).astype(np.uint8)
            if np.count_nonzero(inst_u8) < 16:
                continue

        area_ratio = float(np.count_nonzero(inst_u8)) / float(out_mw * out_mh)
        candidates.append(
            {
                "id": f"clutter_{len(candidates) + 1}",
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
                "areaRatio": round(area_ratio, 4),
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
        "engine": engine_name,
        "candidates": candidates,
        "summary": {
            "total": len(candidates),
            "removable": n_removable,
            "protected": len(candidates) - n_removable,
            "passersby": n_passersby,
            "clutter": n_clutter,
        },
    }
