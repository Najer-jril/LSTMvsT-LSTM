from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import av
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.schemas.upload import UploadResponse
from app.services import storage
from tatrack.config import load_config
from tatrack.proto.video import VideoError, probe, validate

router = APIRouter(prefix="/api/uploads", tags=["uploads"])


@router.post("", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    uid = uuid.uuid4().hex[:12]
    d = storage.upload_dir(uid)
    d.mkdir(parents=True, exist_ok=True)
    path = d / ("video" + Path(file.filename or "video.mp4").suffix.lower())
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        info = probe(path)
        validate(info, load_config("configs/prototype.yaml"))
        with av.open(str(path)) as c:
            next(c.decode(video=0)).to_image().save(d / "frame0.jpg", quality=90)
    except (VideoError, StopIteration, av.error.FFmpegError) as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(422, str(e) or "Video tidak valid.")
    meta = {"uploadId": uid, "fileName": file.filename, "path": str(path), "width": info.width,
            "height": info.height, "fps": info.fps, "nFrames": info.n_frames,
            "duration": f"{int(info.duration_s // 60):02d}:{int(info.duration_s % 60):02d}"}
    (d / "meta.json").write_text(json.dumps(meta))
    return UploadResponse(**{k: meta[k] for k in UploadResponse.model_fields})


@router.get("/{upload_id}/frame0")
def frame0(upload_id: str):
    p = storage.upload_dir(upload_id) / "frame0.jpg"
    if not p.exists():
        raise HTTPException(404, "Unggahan tidak ditemukan.")
    return FileResponse(p, media_type="image/jpeg")
