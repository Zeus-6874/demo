import os
import threading

from config import JOBS_DIR
from models import JobStore, JobState
from pipeline import run_pipeline

store = JobStore()
_run_lock = threading.Lock()


def submit_job(job_dir: str, params: dict) -> JobState:
    js = store.create(params)
    t = threading.Thread(target=_worker, args=(js, job_dir), daemon=True)
    t.start()
    return js


def _worker(js: JobState, job_dir: str) -> None:
    with _run_lock:
        js.status = "running"
        try:
            run_pipeline(js, job_dir)
            js.status = "done"
            js.progress = 100
            js.stage = "done"
        except Exception as exc:
            stage = js.stage or "unknown"
            js.status = "error"
            js.error = {"message": str(exc), "stage": stage}
            if hasattr(exc, "details"):
                js.error["message"] = exc.details
        finally:
            now = __import__("time").time()
            if js._stage_start is not None:
                js.times[js.stage] = round(now - js._stage_start, 3)
            js._stage_start = None


def ensure_job_dir(job_id: str) -> str:
    job_dir = os.path.join(JOBS_DIR, job_id)
    for sub in ("uploads", "frames", "depth", "masks", "ai", "gps", "exports"):
        os.makedirs(os.path.join(job_dir, sub), exist_ok=True)
    return job_dir


def store_upload(upload_dir: str, content: bytes, filename: str) -> str:
    safe = os.path.basename(filename).replace(os.sep, "_")
    path = os.path.join(upload_dir, safe)
    with open(path, "wb") as fh:
        fh.write(content)
    return safe
