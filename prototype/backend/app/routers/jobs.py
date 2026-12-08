from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from matplotlib.path import Path as MplPath

from app.schemas.job import DemoRequest, JobRequest
from app.services import storage, worker
from tatrack.config import load_config
from tatrack.data.split import sequences

router = APIRouter(prefix="/api", tags=["jobs"])


def _line_inside(a, b, polygon) -> bool:
    poly = MplPath([(p.x, p.y) for p in polygon])
    pts = [(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)) for t in (0, 0.25, 0.5, 0.75, 1)]
    return bool(poly.contains_points(pts).all())


@router.post("/jobs")
def create_job(req: JobRequest):
    pc = load_config("configs/prototype.yaml")
    meta_p = storage.upload_dir(req.uploadId) / "meta.json"
    if not meta_p.exists():
        raise HTTPException(422, "Unggahan tidak ditemukan.")
    if req.line.a is None or req.line.b is None:
        raise HTTPException(422, "Garis hitung belum lengkap.")
    if (req.line.a.x, req.line.a.y) == (req.line.b.x, req.line.b.y):
        raise HTTPException(422, "Kedua titik garis hitung sama.")
    if any(len(p) < 3 for p in req.ignoreAreas):
        raise HTTPException(422, "Poligon area yang diabaikan butuh minimal tiga titik.")
    if any(_line_inside(req.line.a, req.line.b, p) for p in req.ignoreAreas):
        raise HTTPException(422, "Garis hitung seluruhnya berada di dalam area yang diabaikan.")
    sim = req.simulation
    if sim.pattern not in pc["patterns"]:
        raise HTTPException(422, f"Pola tidak dikenal: {sim.pattern}")
    if pc["patterns"][sim.pattern] != "none" and sim.level not in pc["levels"]:
        raise HTTPException(422, "Pilih tingkat kehilangan.")
    meta = json.loads(meta_p.read_text())
    payload = req.model_dump()

    def run(ctx, progress, job_id_box=[]):
        from pathlib import Path
        from tatrack.proto.pipeline import run_upload
        run_upload(ctx, Path(meta["path"]), meta["fileName"], payload["line"], payload["ignoreAreas"],
                   payload["simulation"], storage.data_dir() / "jobs" / job_id_box[0], progress)

    box: list = []
    job_id = worker.submit("upload", lambda ctx, progress: run(ctx, progress, box))
    box.append(job_id)
    return {"jobId": job_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    j = worker.get(job_id)
    if j is None:
        if (storage.job_dir(job_id) / "result.json").exists():
            kind = "demo" if (storage.data_dir() / "demo" / job_id).exists() else "upload"
            worker.register_done(job_id, kind)
            j = worker.get(job_id)
        else:
            raise HTTPException(404, "Proses tidak ditemukan.")
    status = {"queued": "running"}.get(j["status"], j["status"])
    return {"jobId": job_id, "status": status, "progress": j["progress"], "stages": worker.stages(j),
            "error": j["error"]}


@router.get("/jobs/{job_id}/result")
def result(job_id: str):
    p = storage.job_dir(job_id) / "result.json"
    if not p.exists():
        raise HTTPException(404, "Hasil belum tersedia.")
    return json.loads(p.read_text())


@router.get("/jobs/{job_id}/video")
def video(job_id: str):
    p = storage.job_dir(job_id) / "video.mp4"
    if not p.exists():
        raise HTTPException(404, "Video belum tersedia.")
    return FileResponse(p, media_type="video/mp4")


# ---- validation demo (brief §8) ------------------------------------------------------------

@router.get("/demo/options")
def demo_options():
    dc, sc, pc = (load_config(f"configs/{k}.yaml") for k in ("data", "sim", "prototype"))
    available = worker.ctx().available()
    cached = sorted(p.name for p in (storage.data_dir() / "demo").glob("*") if (p / "result.json").exists())
    return {"sequences": sequences(dc, pc["demo"]["split"]), "patterns": ["none"] + sc["patterns"],
            "levels": list(sc["levels"]), "seeds": sc["seeds"], "configs": available,
            "names": {c: worker.ctx().name(c) for c in available}, "cached": cached,
            "defaultPairs": [p for p in pc["demo"]["default_pairs"] if p[1] in available]}


@router.post("/demo/jobs")
def demo_job(req: DemoRequest):
    from tatrack.proto.pipeline import demo_key, run_demo
    ctx = worker.ctx()
    for c in (req.left, req.right):
        if c not in ctx.available():
            raise HTTPException(422, f"Konfigurasi tidak tersedia: {c}")
    level = None if req.pattern == "none" else req.level
    seed = 0 if req.pattern in ("none", "uniform") else req.seed
    key = demo_key(req.seq, req.pattern, level, seed, req.left, req.right)
    if (storage.demo_dir(key) / "result.json").exists():
        worker.register_done(key, "demo")
        return {"jobId": key, "cached": True}
    if worker.get(key) is None or worker.get(key)["status"] == "failed":
        worker.submit("demo", lambda ctx, progress: run_demo(ctx, req.seq, req.pattern, level, seed, req.left,
                                                             req.right, storage.demo_dir(key), progress), key)
    return {"jobId": key, "cached": False}


@router.get("/reports/{name}")
def report(name: str):
    files = {"rm1": "reports/phase_e/rm1_report.html", "rm2": "reports/phase_f/rm2_report.html"}
    from tatrack.config import resolve
    if name not in files or not resolve(files[name]).exists():
        raise HTTPException(404, "Laporan tidak ditemukan.")
    return FileResponse(resolve(files[name]), media_type="text/html")
