import cv2
import numpy as np

import config
import onnx_models
from onnx_models import ModelError


def _letterbox(img: np.ndarray, target=640, color=114):
    h, w = img.shape[:2]
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (target - nw) // 2
    pad_y = (target - nh) // 2
    canvas = np.full((target, target, 3), color, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y, nw, nh


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _nms(xyxys, scores, iou_thr):
    idx = np.argsort(-scores)
    keep = []
    while idx.size:
        i = int(idx[0])
        keep.append(i)
        if idx.size == 1:
            break
        rest = idx[1:]
        ious = np.array([_iou(xyxys[i], xyxys[j]) for j in rest])
        idx = rest[ious <= iou_thr]
    return keep


def yolo_process(rgb: np.ndarray, compute_masks: bool) -> dict:
    sess = onnx_models.get_yolo_session()
    in_name = sess.get_inputs()[0].name
    padded, scale, pad_x, pad_y, _, _ = _letterbox(rgb, config.YOLO_INPUT)
    blob = (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    outs = sess.run(None, {in_name: blob})
    pred3 = None
    proto = None
    for o in outs:
        o = np.asarray(o)
        if o.ndim == 3:
            pred3 = o
        elif o.ndim == 4:
            proto = o
    if pred3 is None:
        raise ModelError("yolo output layout unexpected: no 3D prediction tensor")
    nc = 80
    total = pred3.shape[1]
    if proto is not None:
        m = int(proto.shape[1])
        if total == 4 + nc + m:
            has_obj = False
        elif total == 4 + 1 + nc + m:
            has_obj = True
        else:
            raise ModelError(f"yolo seg channels mismatch: total={total}, proto_c={m}")
    else:
        m = max(0, total - 4 - nc)
        has_obj = False
    cls_start = 4 + (1 if has_obj else 0)
    pred = pred3[0].T.astype(np.float32)
    boxes = pred[:, :4]
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2
    xyxys = np.stack([x1, y1, x2, y2], axis=1)
    class_scores = pred[:, cls_start:cls_start + nc]
    confs = class_scores.max(axis=1)
    cls_ids = class_scores.argmax(axis=1)
    dynamic_map = np.array([int(c in config.YOLO_DYNAMIC_CLASSES) for c in cls_ids], dtype=bool)
    cand = np.where((confs >= config.YOLO_CONF) & dynamic_map)[0]
    frame_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8) if compute_masks else None
    if cand.size == 0:
        return {"objects": [], "mask": frame_mask, "mask_fallback": False}
    cand_scores = confs[cand]
    cand_boxes = xyxys[cand]
    cand_cls = cls_ids[cand]
    keep = _nms(cand_boxes.tolist(), cand_scores, config.YOLO_IOU)
    objects = []
    fallback = False
    if proto is not None:
        proto0 = np.asarray(proto[0], dtype=np.float32)
        proto_h, proto_w = proto0.shape[1], proto0.shape[2]
    else:
        proto0 = None
        fallback = True
    for ki in keep:
        k = cand[ki]
        cid = int(cand_cls[ki])
        label = config.YOLO_DYNAMIC_CLASSES[cid]
        bx = [float(x) for x in cand_boxes[ki]]
        conf = float(cand_scores[ki])
        ox1 = max(0.0, (bx[0] - pad_x) / scale)
        oy1 = max(0.0, (bx[1] - pad_y) / scale)
        ox2 = min(rgb.shape[1], (bx[2] - pad_x) / scale)
        oy2 = min(rgb.shape[0], (bx[3] - pad_y) / scale)
        objects.append({
            "label": label,
            "conf": round(conf, 4),
            "bbox": [round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)],
        })
        if not compute_masks:
            continue
        if proto0 is None:
            continue
        coeffs = pred[k, cls_start + nc:cls_start + nc + m].astype(np.float32)
        if coeffs.shape[0] != proto0.shape[0]:
            coeffs = coeffs[: proto0.shape[0]]
        raw = proto0.reshape(proto0.shape[0], -1)
        mask160 = (coeffs @ raw).reshape(proto_h, proto_w)
        mask160 = 1.0 / (1.0 + np.exp(-mask160))
        mask640 = cv2.resize(mask160, (config.YOLO_INPUT, config.YOLO_INPUT), interpolation=cv2.INTER_LINEAR)
        body = mask640[pad_y:pad_y + int(rgb.shape[0] * scale), pad_x:pad_x + int(rgb.shape[1] * scale)]
        body = cv2.resize(body, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        frame_mask[body >= 0.5] = 255
    if compute_masks and proto0 is None:
        fallback = True
        for obj in objects:
            x1_, y1_, x2_, y2_ = [int(round(v)) for v in obj["bbox"]]
            cv2.rectangle(frame_mask, (x1_, y1_), (x2_, y2_), 255, thickness=-1)
    return {"objects": objects, "mask": frame_mask, "mask_fallback": fallback}


def _seg_group_counts(seg_map: np.ndarray, id2label: dict) -> dict:
    max_id = max([0] + [int(k) for k in id2label.keys()]) + 1
    lut = np.zeros(max_id, dtype=np.int32)
    group_idx = {g: i for i, g in enumerate(config.SEG_LABEL_GROUPS)}
    for kid, label in id2label.items():
        lname = (label or "").lower()
        for g, keys in config.SEG_LABEL_GROUPS.items():
            if any(k in lname for k in keys):
                lut[int(kid)] = group_idx[g] + 1
                break
    grouped = lut[seg_map]
    h, w = seg_map.shape
    min_area = max(4, (h * w) // 4000)
    names = list(config.SEG_LABEL_GROUPS.keys())
    counts = {g: 0 for g in names}
    for gi in range(len(names)):
        mask = grouped == (gi + 1)
        if not mask.any():
            continue
        mask = mask.astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = 0
        for lab in range(1, num):
            if stats[lab, cv2.CC_STAT_AREA] >= min_area:
                comps += 1
        counts[names[gi]] = comps
    return counts


def seg_process(rgb: np.ndarray) -> dict:
    seg_map = onnx_models.run_seg(rgb, rgb.shape[0], rgb.shape[1])
    id2label = onnx_models.load_seg_labels()
    counts = _seg_group_counts(seg_map, id2label)
    return {"seg_counts": counts}


def aggregate_people_vehicles(frame_objects: list) -> dict:
    from collections import Counter

    active = []
    totals = Counter()
    for dets in frame_objects:
        new_active = []
        for d in dets:
            matched = False
            for ai_ in range(len(active)):
                if active[ai_]["label"] == d["label"] and _iou(active[ai_]["bbox"], d["bbox"]) > 0.5:
                    active.pop(ai_)
                    matched = True
                    break
            if not matched:
                totals[d["label"]] += 1
            new_active.append({"label": d["label"], "bbox": d["bbox"]})
        active = new_active
    vehicle_labels = {"car", "truck", "bus", "bicycle", "motorcycle"}
    return {
        "people": totals.get("person", 0),
        "vehicles": sum(v for k, v in totals.items() if k in vehicle_labels),
    }
