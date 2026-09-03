import json
import os
import re
import subprocess

import numpy as np


class MediaError(RuntimeError):
    pass


def _run(cmd: list, err_ctx: str) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise MediaError(f"{err_ctx}: binary not found: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise MediaError(f"{err_ctx}: {tail.strip()}")
    return proc


def probe_video(path: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    proc = _run(cmd, "ffprobe failed")
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        raise MediaError(f"ffprobe returned non-JSON output: {exc}") from exc

    streams = data.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise MediaError("no video stream found in upload (corrupt or not a video file)")
    fmt = data.get("format", {})

    def _num(value):
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", value.strip())
            return float(m.group(1)) if m else None
        return None

    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    dur = _num(vstream.get("duration")) or _num(fmt.get("duration")) or 0.0
    nb_frames = int(vstream["nb_frames"]) if str(vstream.get("nb_frames", "")).lstrip("-").isdigit() else None

    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        rate = vstream.get(key)
        if rate and rate != "0/0":
            try:
                num, den = rate.split("/")
                den = float(den)
                fps = float(num) / den if den else 0.0
            except (ValueError, ZeroDivisionError):
                pass
            if fps:
                break
    if not fps and nb_frames and dur:
        fps = nb_frames / dur

    if width <= 0 or height <= 0 or dur <= 0:
        raise MediaError("ffprobe could not determine video resolution or duration (corrupt file?)")
    codec = vstream.get("codec_name") or "unknown"
    return {
        "duration_s": round(dur, 4),
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "codec": codec,
        "nb_frames": nb_frames,
    }


def _parse_fps_fraction(info: dict) -> float:
    return info["fps"]


def plan_sample(info: dict, sample_count: int):
    dur = info["duration_s"]
    fps = info["fps"]
    nb = info.get("nb_frames")
    if sample_count < 1:
        sample_count = 1
    if dur >= 0.05:
        start = 0.01 * dur
        end = 0.99 * dur
        times = np.linspace(start, end, sample_count) if sample_count > 1 else np.array([0.5 * dur])
    else:
        times = np.linspace(0.0, dur, sample_count) if sample_count > 1 else np.array([0.0])
    indices = []
    for t in times:
        if fps:
            idx = int(round(t * fps))
        elif nb:
            idx = int(round(t / dur * (nb - 1)))
        else:
            idx = int(round(t))
        indices.append(max(0, idx))
    if nb:
        indices = [min(idx, nb - 1) for idx in indices]
    uniq: list[int] = []
    for idx in indices:
        if not uniq or idx != uniq[-1]:
            uniq.append(idx)
    if not uniq:
        uniq = [0]
    return uniq


def extract_frames(video_path: str, frames_dir: str, uniq_indices: list, out_width: int) -> list:
    os.makedirs(frames_dir, exist_ok=True)
    sel_terms = "+".join(f"eq(n\\,{k})" for k in uniq_indices)
    filt = f"select='{sel_terms}',scale={out_width}:-2:flags=lanczos"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_path,
        "-vf", filt,
        "-vsync", "vfr",
        "-start_number", "0",
        "-frames:v", str(len(uniq_indices)),
        "-q:v", "2",
        os.path.join(frames_dir, "frame_%03d.jpg"),
    ]
    _run(cmd, "ffmpeg frame extraction failed")
    produced = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(".jpg"))
    if not produced:
        raise MediaError("ffmpeg produced zero frames from the uploaded video")
    return produced


def frame_size(jpg_path: str) -> tuple:
    import cv2

    img = cv2.imread(jpg_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise MediaError(f"decoded frame unreadable: {jpg_path}")
    h, w = img.shape[:2]
    return w, h


def read_frame_gray_small(jpg_path: str, target_w: int = 256):
    import cv2

    img = cv2.imread(jpg_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > target_w:
        nh = max(2, int(round(h * target_w / w)))
        gray = cv2.resize(gray, (target_w, nh), interpolation=cv2.INTER_AREA)
    return gray


def read_frame_rgb(jpg_path: str):
    import cv2

    img = cv2.imread(jpg_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
