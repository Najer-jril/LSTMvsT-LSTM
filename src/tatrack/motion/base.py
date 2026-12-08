"""Common motion-model interface: predict(history, steps).

A history is the list of observations of one track (frame indices t, positions xy).
Predictions are absolute positions for frames t[-1] + 1 ... t[-1] + steps.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class History:
    t: np.ndarray     # (n,) increasing original frame indices
    xy: np.ndarray    # (n, 2) observed (cx, cy)
    wh: np.ndarray | None = None   # (n, 2) observed box (w, h); needed by the KF


class MotionModel(ABC):
    @abstractmethod
    def predict_batch(self, histories: list[History], steps: int) -> np.ndarray:
        """(B, steps, 2) absolute positions."""

    def predict(self, history: History, steps: int) -> np.ndarray:
        return self.predict_batch([history], steps)[0]
