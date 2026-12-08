"""LSTM / T-LSTM behind the predict(history, steps) interface."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tatrack.motion.base import History, MotionModel
from tatrack.motion.encode import encode_batch, history_grid
from tatrack.motion.nets import MotionNet, to_tensors


class NeuralMotion(MotionModel):
    def __init__(self, net: MotionNet, H: int, F: int, sigma: float, device="cpu"):
        self.net = net.to(device).eval()
        self.H, self.F, self.sigma, self.device = H, F, sigma, device

    def can_predict(self, history: History, steps: int) -> bool:
        """False when the router must use the KF fallback (age < H or steps > F)."""
        age = int(history.t[-1] - history.t[0] + 1)
        return age >= self.H and steps <= self.F

    @torch.no_grad()
    def predict_batch(self, histories: list[History], steps: int) -> np.ndarray:
        if steps > self.F:
            raise ValueError(f"steps={steps} > F={self.F}: use the fallback")
        grids = [history_grid(h.t, h.xy, self.H) for h in histories]
        xy = np.stack([g[0] for g in grids])
        keep = np.stack([g[1] for g in grids])
        enc = encode_batch(xy, keep, self.sigma)
        out = self.net(to_tensors(enc, self.device), steps).cpu().numpy()
        return out * self.sigma + enc["origin"][:, None, :]

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "NeuralMotion":
        from tatrack.motion.nets import MotionNet
        ck = torch.load(path, map_location=device, weights_only=False)
        m = ck["model"]
        net = MotionNet(m["kind"], m["hidden"], m["layers"], m["g"])
        net.load_state_dict(ck["state_dict"])
        return cls(net, m["H"], m["F"], m["sigma"], device)
