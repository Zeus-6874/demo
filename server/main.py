from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
import media
import preflight
import onnx_models
from job_manager import ensure_job_dir, store_upload, submit_job, store
from reconstruction import da3_engine, abot_engine

app = FastAPI(title="DepthForge Server", version="1.0.0")


class ProcessSettings(BaseModel):
    mode: Literal["scan", "volume", "hero"] = "scan"
    frames: int = Field(default=100, ge=4, le=240)
    enable_gps: bool = True
    enable_ai: bool = True
    enable_mask: bool = True
    enable_confidence: bool = True
    engine: Literal["auto", "da3", "abot-recon", "onnx"] = "auto"


def _json_job(js):
    d = store.to_dict(js)
    d["metrics"] = (js.result or {}).get("metrics", {}) if js.result else {}
    d["times"] = js.times
    return d


@app.get("/api/health")
def health():
    import shutil as _shutil
    return {
        "ffmpeg": _shutil.which("ffmpeg") is not None,
        "ffprobe": _shutil.which("ffprobe") is not None,
        "depth_model": any(onnx_models.model_file_ready(k) for k in config.DEPTH_CHAIN) or da3_engine.available(),
        "yolo_model": onnx_models.model_file_ready("yolo"),
        "seg_model": onnx_models.model_file_ready("seg"),
        "gps_parser": True,
        "da3_available": da3_engine.available(),
        "abot_recon_available": abot_engine.available(),
        "status": "ready" if _shutil.which("ffmpeg") and _shutil.which("ffprobe") else "degraded",
    }


@app.post("/api/preflight")
async def api_preflight(video: UploadFile = File(...), frames: int = Form(100)):
    if frames < 4 or frames > 240:
        raise HTTPException(400, "frames must be between 4 and 240")
    suffix = Path(video.filename or "video.mp4").suffix.lower()
    if suffix not in config.ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"unsupported video type: {suffix}")
    temp = Path(config.DATA_DIR) / "preflight"
    temp.mkdir(parents=True, exist_ok=True)
    path = temp / f"upload_{os.getpid()}_{os.urandom(4).hex()}{suffix}"
    size = 0
    try:
        with path.open("wb") as f:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, "video exceeds upload size limit")
                f.write(chunk)
        return preflight.run(str(path), frames)
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    gps: UploadFile | None = File(None),
    mode: str = Form("scan"),
    frames: int = Form(100),
    enable_gps: bool = Form(True),
    enable_ai: bool = Form(True),
    enable_mask: bool = Form(True),
    enable_confidence: bool = Form(True),
    engine: str = Form("auto"),
):
    suffix = Path(video.filename or "video.mp4").suffix.lower()
    if suffix not in config.ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"unsupported video type: {suffix}")
    if frames < 4 or frames > 240:
        raise HTTPException(400, "frames must be between 4 and 240")
    if mode not in {"scan", "volume", "hero"}:
        raise HTTPException(400, "mode must be scan, volume, or hero")
    if engine not in {"auto", "da3", "abot-recon", "onnx"}:
        raise HTTPException(400, "invalid reconstruction engine")

    # Read the upload once into the job directory.
    js = store.create({"mode": mode, "frames": frames, "enable_gps": enable_gps,
                       "enable_ai": enable_ai, "enable_mask": enable_mask,
                       "enable_confidence": enable_confidence, "engine": engine})
    job_dir = ensure_job_dir(js.id)
    size = 0
    try:
        video_name = os.path.basename(video.filename or "mission.mp4")
        video_path = os.path.join(job_dir, "uploads", video_name)
        with open(video_path, "wb") as f:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, "video exceeds upload size limit")
                f.write(chunk)
        gps_name = None
        if gps is not None:
            gps_name = store_upload(os.path.join(job_dir, "uploads"), await gps.read(), gps.filename or "gps.csv")
        js.params.update({"video_file": os.path.join("uploads", video_name), "gps_file": gps_name})
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    submit_job(job_dir, js.params)
    return {"job_id": js.id, "status": js.status, "status_url": f"/api/jobs/{js.id}"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    js = store.get(job_id)
    if js is None:
        raise HTTPException(404, "job not found")
    return _json_job(js)


@app.get("/api/jobs/{job_id}/frames/{frame_id}")
def get_frame(job_id: str, frame_id: str, kind: str = "jpg"):
    js = store.get(job_id)
    if js is None:
        raise HTTPException(404, "job not found")
    job_dir = ensure_job_dir(job_id)
    try:
        idx = int(frame_id)
    except ValueError:
        raise HTTPException(400, "frame_id must be an integer")
    ext = {"jpg": "jpg", "depth": "bin", "mask": "png", "json": "json"}.get(kind)
    if ext is None:
        raise HTTPException(400, "kind must be jpg, depth, mask, or json")
    path = Path(job_dir) / {"jpg": "frames", "depth": "depth", "mask": "masks", "json": "ai"}[kind] / f"frame_{idx:03d}.{ext}"
    if not path.exists():
        raise HTTPException(404, "frame artifact not found")
    media_type = {"jpg": "image/jpeg", "png": "image/png", "json": "application/json", "bin": "application/octet-stream"}[ext]
    return FileResponse(path, media_type=media_type)


@app.get("/api/jobs/{job_id}/model")
def get_model(job_id: str):
    js = store.get(job_id)
    if js is None:
        raise HTTPException(404, "job not found")
    if not js.result:
        return {"status": js.status, "model": None}
    return js.result.get("model", js.result)


@app.get("/api/jobs/{job_id}/report")
def get_report(job_id: str):
    js = store.get(job_id)
    if js is None:
        raise HTTPException(404, "job not found")
    path = Path(ensure_job_dir(job_id)) / "exports" / "mission_report.json"
    if not path.exists():
        raise HTTPException(404, "report not available")
    return FileResponse(path, media_type="application/json", filename="mission_report.json")


@app.get("/api/jobs/{job_id}/artifact/{path:path}")
def get_artifact(job_id: str, path: str):
    js = store.get(job_id)
    if js is None:
        raise HTTPException(404, "job not found")
    root = Path(ensure_job_dir(job_id)).resolve()
    target = (root / path).resolve()
    if root not in target.parents or not target.exists() or not target.is_file():
        raise HTTPException(404, "artifact not found")
    return FileResponse(target)
