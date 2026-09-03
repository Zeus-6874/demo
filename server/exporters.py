from __future__ import annotations

import os
import shutil
import struct


def copy_artifact(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def pointcloud_to_obj(ply_path: str, obj_path: str):
    # Supports the PLY writer emitted by reconstruction.geometry.
    with open(ply_path, "rb") as f:
        data = f.read()
    marker = b"end_header\n"
    pos = data.find(marker)
    if pos < 0:
        raise ValueError("invalid PLY header")
    header = data[:pos + len(marker)].decode("ascii", errors="ignore")
    n = 0
    for line in header.splitlines():
        if line.startswith("element vertex"):
            n = int(line.split()[-1])
            break
    body = data[pos + len(marker):]
    stride = struct.calcsize("<fffBBB")
    os.makedirs(os.path.dirname(obj_path), exist_ok=True)
    with open(obj_path, "w", encoding="utf-8") as f:
        for i in range(min(n, len(body) // stride)):
            x, y, z, r, g, b = struct.unpack_from("<fffBBB", body, i * stride)
            f.write(f"v {x:.6f} {y:.6f} {z:.6f} {r/255:.6f} {g/255:.6f} {b/255:.6f}\n")
    return obj_path
