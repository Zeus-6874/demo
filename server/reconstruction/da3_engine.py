"""Optional Depth Anything 3 adapter.

DA3 is installed separately because it requires PyTorch/xformers and is much
heavier than the ONNX fallback used by the MVP CPU path.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

import config

_lock = threading.Lock()
_model = None


class DA3Unavailable(RuntimeError):
    pass


def available() -> bool:
    try:
        import depth_anything_3  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _load_model():
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        try:
            import torch
            from depth_anything_3.api import DepthAnything3
        except Exception as exc:
            raise DA3Unavailable(
                "Depth Anything 3 is not installed. Install the DA3 dependency set "
                "or set DF_DEPTH_ENGINE=onnx to use the CPU fallback."
            ) from exc
        model_name = os.environ.get("DF_DA3_MODEL", config.DA3_MODEL)
        device_name = os.environ.get("DF_DA3_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_name)
        try:
            _model = DepthAnything3.from_pretrained(model_name).to(device=device)
            _model.eval()
        except Exception as exc:
            raise DA3Unavailable(f"DA3 model load failed for {model_name}: {exc}") from exc
        return _model


def infer(image_paths: Sequence[str], output_dir: str) -> dict:
    if not image_paths:
        raise DA3Unavailable("DA3 received zero frames")
    model = _load_model()
    try:
        prediction = model.inference(list(map(str, image_paths)))
    except Exception as exc:
        raise DA3Unavailable(f"DA3 inference failed: {exc}") from exc

    depths = np.asarray(prediction.depth, dtype=np.float32)
    if depths.ndim != 3 or depths.shape[0] != len(image_paths):
        raise DA3Unavailable(f"DA3 returned unexpected depth shape: {depths.shape}")
    conf = getattr(prediction, "conf", None)
    conf = np.asarray(conf, dtype=np.float32) if conf is not None else None
    extr = getattr(prediction, "extrinsics", None)
    intr = getattr(prediction, "intrinsics", None)
    extr = np.asarray(extr, dtype=np.float32) if extr is not None else None
    intr = np.asarray(intr, dtype=np.float32) if intr is not None else None

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "camera_poses.npy"), extr if extr is not None else np.empty((0,)))
    np.save(os.path.join(output_dir, "intrinsics.npy"), intr if intr is not None else np.empty((0,)))
    if conf is not None:
        np.save(os.path.join(output_dir, "confidence.npy"), conf)

    depth_paths = []
    for i, depth in enumerate(depths):
        path = os.path.join(output_dir, f"frame_{i:03d}.bin")
        depth.astype("<f4").tofile(path)
        depth_paths.append(path)
    return {
        "engine": "da3",
        "depth_paths": depth_paths,
        "camera_poses": extr.tolist() if extr is not None else None,
        "intrinsics": intr.tolist() if intr is not None else None,
        "confidence": conf.tolist() if conf is not None else None,
        "model": os.environ.get("DF_DA3_MODEL", config.DA3_MODEL),
    }
