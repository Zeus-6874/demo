import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class JobState:
    id: str
    status: str = "queued"
    progress: int = 0
    stage: str = ""
    error: Optional[dict] = None
    result: Optional[dict] = None
    created_at: float = field(default_factory=time.time)
    params: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)
    _stage_start: Optional[float] = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}

    def create(self, params: dict) -> JobState:
        js = JobState(id=new_job_id(), params=params)
        self._jobs[js.id] = js
        return js

    def get(self, job_id: str) -> Optional[JobState]:
        return self._jobs.get(job_id)

    def begin_stage(self, js: JobState, stage: str, progress: int) -> None:
        now = time.time()
        if js._stage_start is not None:
            js.times[js.stage] = round(now - js._stage_start, 3)
        js._stage_start = now
        js.stage = stage
        if progress >= js.progress:
            js.progress = progress

    def set_progress(self, js: JobState, progress: int, stage: Optional[str] = None) -> None:
        if stage is not None:
            js.stage = stage
        if progress >= js.progress:
            js.progress = progress

    def finish_stage(self, js: JobState, stage: str) -> None:
        now = time.time()
        if js._stage_start is not None:
            js.times[js.stage] = round(now - js._stage_start, 3)
        js._stage_start = None
        js.stage = stage

    def to_dict(self, js: JobState) -> dict[str, Any]:
        return {
            "id": js.id,
            "status": js.status,
            "progress": js.progress,
            "stage": js.stage,
            "error": js.error,
            "result": js.result,
        }
