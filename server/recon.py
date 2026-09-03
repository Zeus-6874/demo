import os

import cv2
import numpy as np

POINT_BUDGET = 500_000


def _nearness(depth):
    dmin = float(depth.min())
    dmax = float(depth.max())
    if dmax - dmin < 1e-6:
        return np.full_like(depth, 0.5, dtype=np.float32)
    return ((dmax - depth) / (dmax - dmin)).astype(np.float32)


def _frame_centers(recs, has_gps, duration_s):
    if has_gps:
        es = np.array([r["e"] for r in recs], dtype=float)
        ns = np.array([r["n"] for r in recs], dtype=float)
        us = np.array([r["u"] for r in recs], dtype=float)
        gaps = []
        for i in range(1, len(recs)):
            gaps.append(float(np.hypot(es[i] - es[i - 1], ns[i] - ns[i - 1])))
        gap = float(np.median(gaps)) if gaps else 0.0
        if gap <= 0:
            gap = max(0.1, float(duration_s) / max(1, len(recs)))
        centers = list(zip(es.tolist(), ns.tolist(), us.tolist()))
        return centers, gap, True
    spacing = float(duration_s) / max(1, len(recs))
    centers = [(i * spacing, 0.0, 0.0) for i in range(len(recs))]
    return centers, spacing, False


def write_scan_ply(job_dir: str, kept: list, duration_s: float, has_gps: bool):
    if not kept:
        return None
    recs = [r for r in kept if os.path.exists(r.get("depth_path", ""))]
    if not recs:
        return None
    centers, gap, metric = _frame_centers(recs, has_gps, duration_s)
    gap = max(gap, 0.05)
    relief = max(0.25, gap)
    stride = 2
    while True:
        est = 0
        for r in recs:
            est += ((r["width"] + stride - 1) // stride) * ((r["height"] + stride - 1) // stride)
        if est <= POINT_BUDGET or stride >= 8:
            break
        stride += 1

    per_rec = [((r["width"] + stride - 1) // stride) * ((r["height"] + stride - 1) // stride) for r in recs]
    total = sum(per_rec)

    def basis(i):
        if metric and len(recs) > 1:
            j_prev = max(0, i - 1)
            j_next = min(len(recs) - 1, i + 1)
            de = centers[j_next][0] - centers[j_prev][0]
            dn = centers[j_next][1] - centers[j_prev][1]
            length = float(np.hypot(de, dn))
            tx, tz = (de / length, dn / length) if length > 1e-9 else (1.0, 0.0)
        else:
            tx, tz = 1.0, 0.0
        return tx, tz, tz, -tx

    exports_dir = os.path.join(job_dir, "exports")
    os.makedirs(exports_dir, exist_ok=True)
    out_path = os.path.join(exports_dir, "scan_points.ply")
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {total}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fh.write("end_header\n")
        for i, r in enumerate(recs):
            jpg = cv2.imread(r["jpg_path"], cv2.IMREAD_COLOR)
            depth = np.fromfile(r["depth_path"], dtype="<f4").reshape(r["height"], r["width"])
            if jpg is None or depth.size != r["height"] * r["width"]:
                continue
            near = _nearness(depth)
            cx, cz, cy = centers[i]
            tx, tz, rx, rz = basis(i)
            h, w = depth.shape
            for v in range(0, h, stride):
                vn = v / max(1, h - 1)
                along = (0.5 - vn) * gap
                row_ox = tx * along
                row_oz = tz * along
                jrow = jpg[v]
                nrow = near[v]
                for u in range(0, w, stride):
                    du = (u / max(1, w - 1) - 0.5) * gap
                    x = cx + row_ox + rx * du
                    z = cz + row_oz + rz * du
                    y = cy + float(nrow[u]) * relief
                    b, g, rr = jrow[u]
                    fh.write(f"{x:.4f} {y:.4f} {z:.4f} {int(rr)} {int(g)} {int(b)}\n")
    return "exports/scan_points.ply"
