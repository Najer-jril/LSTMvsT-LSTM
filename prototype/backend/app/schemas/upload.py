from __future__ import annotations

from pydantic import BaseModel


class UploadResponse(BaseModel):
    uploadId: str
    fileName: str
    width: int
    height: int
    fps: float
    duration: str
