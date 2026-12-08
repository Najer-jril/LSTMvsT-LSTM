"""Video I/O with PyAV: probe, first frame, frame iteration, H.264 writer (yuv420p, faststart)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int
    duration_s: float


class VideoError(ValueError):
    pass


def probe(path: str | Path) -> VideoInfo:
    try:
        c = av.open(str(path))
    except av.error.FFmpegError as e:
        raise VideoError(f"Berkas tidak dapat dibuka sebagai video: {e}") from e
    with c:
        if not c.streams.video:
            raise VideoError("Berkas tidak memuat stream video.")
        v = c.streams.video[0]
        fps = float(v.average_rate or v.guessed_rate or 0)
        dur = float(v.duration * v.time_base) if v.duration else (c.duration or 0) / 1e6
        n = v.frames or int(round(dur * fps))
        if n <= 0:                                   # count by decoding when the header has no count
            n = sum(1 for _ in c.decode(video=0))
        return VideoInfo(v.width, v.height, fps, n, dur or n / fps)


def validate(info: VideoInfo, cfg: dict) -> None:
    u = cfg["upload"]
    if not (u["fps_min"] <= info.fps <= u["fps_max"]):
        raise VideoError(f"Frame rate {info.fps:.1f} fps di luar {u['fps_min']}–{u['fps_max']} fps.")
    if info.duration_s > u["max_duration_s"]:
        raise VideoError(f"Durasi {info.duration_s:.0f} s melebihi {u['max_duration_s']} s.")


def frames(path: str | Path):
    """Yield BGR frames in order (frame index 1, 2, ...)."""
    with av.open(str(path)) as c:
        for fr in c.decode(video=0):
            yield fr.to_ndarray(format="bgr24")


class Mp4Writer:
    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int, preset: str):
        self.c = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.s = self.c.add_stream("libx264", rate=int(round(fps)))
        self.s.width, self.s.height, self.s.pix_fmt = width - width % 2, height - height % 2, "yuv420p"
        self.s.options = {"crf": str(crf), "preset": preset}

    def write(self, bgr: np.ndarray) -> None:
        bgr = bgr[: self.s.height, : self.s.width]
        for p in self.s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")):
            self.c.mux(p)

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
