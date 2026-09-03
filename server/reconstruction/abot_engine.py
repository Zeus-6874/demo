"""Optional ABot-Recon adapter for long video sequences."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class ABotUnavailable(RuntimeError):
    pass


def available() -> bool:
    try:
        import abot_recon  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def infer(image_paths, output_dir: str) -> dict:
    try:
        from abot_recon import ABotRecon
    except Exception as exc:
        raise ABotUnavailable("ABot-Recon is not installed") from exc
    try:
        import torch
    except Exception as exc:
        raise ABotUnavailable("PyTorch is required for ABot-Recon") from exc

    os.makedirs(output_dir, exist_ok=True)
    checkpoint = os.environ.get("DF_ABOT_CHECKPOINT", "acvlab/ABot-Recon")
    device = os.environ.get("DF_ABOT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = ABotRecon.from_pretrained(
            checkpoint,
            device=device,
            attention_backend=os.environ.get("DF_ABOT_ATTENTION", "auto"),
            max_frames=int(os.environ.get("DF_ABOT_MAX_FRAMES", "22000")),
            loop_closure=os.environ.get("DF_ABOT_LOOP_CLOSURE", "false").lower() == "true",
        )
        result = model.infer(
            [Path(p) for p in image_paths],
            output_local_points=True,
            output_world_points=True,
            output_confidence=True,
            confidence_threshold=0.0,
            loop_closure=False,
        )
    except Exception as exc:
        raise ABotUnavailable(f"ABot-Recon inference failed: {exc}") from exc

    poses = result.camera_poses.detach().cpu().numpy() if result.camera_poses is not None else None
    world = result.world_points.detach().cpu().numpy() if result.world_points is not None else None
    conf = result.confidence.detach().cpu().numpy() if result.confidence is not None else None
    np.save(os.path.join(output_dir, "camera_poses.npy"), poses if poses is not None else np.empty((0,)))
    if conf is not None:
        np.save(os.path.join(output_dir, "confidence.npy"), conf)
    if world is None:
        raise ABotUnavailable("ABot-Recon did not return world points")
    np.save(os.path.join(output_dir, "world_points.npy"), world)
    return {"engine": "abot-recon", "camera_poses": poses, "world_points": world, "confidence": conf}
