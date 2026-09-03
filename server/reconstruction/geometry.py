from __future__ import annotations

import os
import struct

import cv2
import numpy as np


def write_ply(path: str, points: np.ndarray, colors: np.ndarray | None = None):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if colors is None:
        colors = np.full((len(points), 3), 180, dtype=np.uint8)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    n = min(len(points), len(colors))
    points, colors = points[:n], colors[:n]
    with open(path, "wb") as f:
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        f.write(header.encode("ascii"))
        for p, c in zip(points, colors):
            f.write(struct.pack("<fffBBB", float(p[0]), float(p[1]), float(p[2]), int(c[0]), int(c[1]), int(c[2])))


def depth_to_points(depth, rgb, pose=None, intrinsics=None, max_points=500_000):
    h, w = depth.shape
    if intrinsics is None:
        fx = fy = max(h, w) * 0.9
        cx, cy = w / 2.0, h / 2.0
    else:
        k = np.asarray(intrinsics, dtype=np.float32)
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if fx <= 0 or fy <= 0:
            fx = fy = max(h, w) * 0.9
            cx, cy = w / 2.0, h / 2.0
    stride = max(1, int(np.ceil(np.sqrt((h * w) / max_points))))
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    good = np.isfinite(z) & (z > 1e-6)
    x = (xx[good] - cx) * z[good] / fx
    y = (yy[good] - cy) * z[good] / fy
    pts = np.stack([x, y, z[good]], axis=1).astype(np.float32)
    cols = rgb[::stride, ::stride][good].astype(np.uint8)
    if pose is not None:
        p = np.asarray(pose, dtype=np.float32)
        if p.shape == (3, 4):
            # DA3 returns OpenCV/Colmap world-to-camera extrinsics.
            r, t = p[:, :3], p[:, 3]
            pts = (pts - t) @ r
        elif p.shape == (4, 4):
            r, t = p[:3, :3], p[:3, 3]
            pts = (pts - t) @ r
    return pts, cols


def fuse_depth_records(records, poses=None, intrinsics=None, max_points=500_000):
    all_p, all_c = [], []
    for i, r in enumerate(records):
        depth = np.fromfile(r["depth_path"], dtype="<f4").reshape(r["height"], r["width"])
        rgb = cv2.cvtColor(cv2.imread(r["jpg_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pose = poses[i] if poses is not None and i < len(poses) else None
        k = intrinsics[i] if intrinsics is not None and np.asarray(intrinsics).ndim == 3 else intrinsics
        p, c = depth_to_points(depth, rgb, pose, k, max_points=max(20_000, max_points // max(1, len(records))))
        all_p.append(p); all_c.append(c)
    if not all_p:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    points = np.concatenate(all_p, axis=0)
    colors = np.concatenate(all_c, axis=0)
    if len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points).astype(np.int64)
        points, colors = points[idx], colors[idx]
    return points, colors


def make_mesh_from_points(points, colors, out_path: str):
    try:
        import open3d as o3d
    except Exception:
        return None
    if len(points) < 30:
        return None
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    pc.colors = o3d.utility.Vector3dVector((colors.astype(np.float64) / 255.0))
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=12, std_ratio=2.0)
    if len(pc.points) < 30:
        return None
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.01, pc.get_max_bound().ptp() * 0.01), max_nn=30))
    try:
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=8)
    except Exception:
        return None
    mesh.compute_vertex_normals()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    o3d.io.write_triangle_mesh(out_path, mesh, write_vertex_colors=True)
    return out_path
