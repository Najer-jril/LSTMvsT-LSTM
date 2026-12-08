"""Gap-aware constant velocity (proposal §3.3.5).

Velocity = least-squares slope of position vs frame index over the last w observations;
prediction = last observation + velocity * s for s = 1 .. steps.
"""
from __future__ import annotations

import numpy as np

from tatrack.motion.base import History, MotionModel


def ls_velocity(t: np.ndarray, xy: np.ndarray, w: int) -> np.ndarray:
    t = np.asarray(t[-w:], dtype=float)
    xy = np.asarray(xy[-w:], dtype=float)
    if len(t) < 2:
        return np.zeros(2)
    tc = t - t.mean()
    return (tc[:, None] * (xy - xy.mean(0))).sum(0) / (tc ** 2).sum()


class CVModel(MotionModel):
    def __init__(self, w: int):
        self.w = w

    def predict_batch(self, histories: list[History], steps: int) -> np.ndarray:
        s = np.arange(1, steps + 1, dtype=float)[:, None]
        out = np.empty((len(histories), steps, 2))
        for i, h in enumerate(histories):
            out[i] = h.xy[-1] + s * ls_velocity(h.t, h.xy, self.w)
        return out
