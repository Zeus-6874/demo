from __future__ import annotations

import os

import config
import media
import quality


def run(video_path: str, requested: int, gps_continuity: float = 0.0) -> dict:
    info = media.probe_video(video_path)
    count = max(1, min(config.SAMPLE_CAP, config.SAMPLE_MULT * max(1, requested)))
    indices = media.plan_sample(info, count)
    temp_dir = os.path.join(os.path.dirname(video_path), "_preflight_frames")
    os.makedirs(temp_dir, exist_ok=True)
    produced = media.extract_frames(video_path, temp_dir, indices, config.FRAME_WIDTH)
    grays = [media.read_frame_gray_small(os.path.join(temp_dir, x), 256) for x in produced]
    vp_norm, vp_mag = quality.viewpoint_flow(grays)
    _, _, blur, coverage = quality.analyze_frames(grays, min(requested, len(grays)))
    mq = quality.mission_quality(info["duration_s"], vp_norm, blur, coverage, gps_continuity)
    rec = "scan" if mq >= 65 else "volume"
    return {
        "mission_quality": mq,
        "recommendation": rec,
        "checks": {
            "video_ok": True,
            "duration_s": round(info["duration_s"], 2),
            "resolution": f"{info['width']}x{info['height']}",
            "fps": info["fps"],
            "viewpoint_variation": round(vp_norm, 3),
            "viewpoint_flow_mean": round(vp_mag, 4),
            "motion_blur_ratio": round(blur, 3),
            "frame_coverage": round(coverage, 3),
            "sampled_frames": len(produced),
        },
        "warnings": (["low viewpoint variation detected; volume mode recommended"] if vp_norm < 0.15 else [])
        + (["high motion blur detected across frames"] if blur > 0.5 else []),
    }
