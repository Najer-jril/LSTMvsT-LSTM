"""Training windows (H + F frames, fixed stride) and the position scale sigma_n."""
from __future__ import annotations

import numpy as np

from tatrack.data.xml_reader import Segment


def window_starts(length: int, size: int, stride: int) -> np.ndarray:
    if length < size:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, length - size + 1, stride, dtype=np.int64)


def build_windows(segments: list[Segment], H: int, F: int, stride: int) -> np.ndarray:
    """(N, H + F, 2) raw (cx, cy) windows from segments with length >= H + F."""
    size = H + F
    out = []
    for s in segments:
        xy = np.stack([s.cx, s.cy], axis=1)
        for a in window_starts(len(s), size, stride):
            out.append(xy[a:a + size])
    if not out:
        return np.zeros((0, size, 2), dtype=np.float32)
    return np.stack(out).astype(np.float32)


def sigma_n(segments: list[Segment], H: int, stride: int) -> float:
    """Pooled std of x and y over H-frame history windows, relative to their first point.

    Computed from training segments only; one number per H.
    """
    vals = []
    for s in segments:
        xy = np.stack([s.cx, s.cy], axis=1)
        for a in window_starts(len(s), H, stride):
            w = xy[a:a + H]
            vals.append((w - w[0]).ravel())
    if not vals:
        raise ValueError(f"No track of length >= {H}")
    return float(np.concatenate(vals).std())
