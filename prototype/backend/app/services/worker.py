"""One background worker: jobs run one at a time (proposal §3.4.1: the GPU is never shared)."""
from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from app.services import storage

STAGES = {
    "upload": [("detect", "Simulasi kehilangan frame, deteksi"), ("track", "Pelacakan (dua tracker)"),
               ("render", "Render video hasil")],
    "demo": [("track", "Pelacakan (dua tracker) dan metrik"), ("render", "Render video hasil")],
}
WEIGHTS = {"upload": {"detect": 0.6, "track": 0.1, "render": 0.3}, "demo": {"track": 0.3, "render": 0.7}}

_pool = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_ctx = None


def ctx():
    global _ctx
    if _ctx is None:
        from tatrack.proto.pipeline import Ctx
        _ctx = Ctx()
    return _ctx


def get(job_id: str) -> dict | None:
    with _lock:
        j = _jobs.get(job_id)
        return dict(j) if j else None


def _set(job_id: str, **kw) -> None:
    with _lock:
        _jobs[job_id].update(kw)


def _progress(job_id: str, kind: str):
    done = set()

    def cb(stage: str, frac: float):
        w = WEIGHTS[kind]
        order = [s for s, _ in STAGES[kind]]
        base = sum(w[s] for s in order[:order.index(stage)])
        if frac >= 1.0:
            done.add(stage)
        _set(job_id, progress=int(100 * min(base + w[stage] * frac, 0.99)), stage=stage, done=sorted(done))
    return cb


def stages(job: dict) -> list[dict]:
    out = []
    order = [s for s, _ in STAGES[job["kind"]]]
    cur = job.get("stage")
    for s, label in STAGES[job["kind"]]:
        if job["status"] == "done" or s in job.get("done", []):
            out.append({"label": label, "status": "selesai", "state": "done"})
        elif s == cur and job["status"] == "running":
            out.append({"label": label, "status": "berjalan", "state": "running"})
        else:
            out.append({"label": label, "status": "menunggu", "state": "waiting"})
    if cur and job["status"] == "running":
        for o in out[: order.index(cur)]:
            o.update(status="selesai", state="done")
    return out


def submit(kind: str, fn, job_id: str | None = None) -> str:
    job_id = job_id or uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"jobId": job_id, "kind": kind, "status": "queued", "progress": 0, "error": None}

    def run():
        _set(job_id, status="running")
        try:
            fn(ctx(), _progress(job_id, kind))
            _set(job_id, status="done", progress=100)
        except Exception as e:  # reported to the UI as a failed job
            traceback.print_exc()
            _set(job_id, status="failed", error=str(e))
    _pool.submit(run)
    return job_id


def register_done(job_id: str, kind: str) -> None:
    """A job whose result is already on disk (demo cache)."""
    with _lock:
        _jobs[job_id] = {"jobId": job_id, "kind": kind, "status": "done", "progress": 100, "error": None}


def job_dir(job_id: str):
    return storage.job_dir(job_id)
