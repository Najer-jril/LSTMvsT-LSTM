"""Gap-aware Kalman filter (ByteTrack KalmanFilterXYAH, process noise scaled by q).

Gap-aware: predict runs once per elapsed frame (k + 1 times across a gap of k frames),
update runs at every received observation. Batched over rows: mean (B, 8), cov (B, 8, 8).
"""
from __future__ import annotations

import numpy as np

from tatrack.motion.base import History, MotionModel

NDIM = 4


def chol_solve(S: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve S x = b for batched SPD S (B, n, n), b (B, n, m) via Cholesky.

    Small explicit substitutions: batched np.linalg.solve is very slow with multi-threaded
    OpenBLAS on tiny matrices.
    """
    L = np.linalg.cholesky(S)
    n = S.shape[1]
    y = np.empty_like(b)
    for i in range(n):
        y[:, i] = (b[:, i] - np.einsum("bj,bjm->bm", L[:, i, :i], y[:, :i])) / L[:, i, i, None]
    x = np.empty_like(b)
    for i in reversed(range(n)):
        x[:, i] = (y[:, i] - np.einsum("bj,bjm->bm", L[:, i + 1:, i], x[:, i + 1:])) / L[:, i, i, None]
    return x


class BatchKF:
    def __init__(self, consts: dict):
        self.wp = consts["std_weight_position"]
        self.wv = consts["std_weight_velocity"]
        self.a_pos = consts["aspect_pos_std"]
        self.a_vel = consts["aspect_vel_std"]
        self.a_meas = consts["aspect_meas_std"]
        self.f_pos = consts["init_pos_factor"]
        self.f_vel = consts["init_vel_factor"]
        self.Fm = np.eye(2 * NDIM)
        self.Fm[np.arange(NDIM), NDIM + np.arange(NDIM)] = 1.0
        self.Hm = np.eye(NDIM, 2 * NDIM)

    @staticmethod
    def measurement(xy: np.ndarray, wh: np.ndarray) -> np.ndarray:
        """(cx, cy, a = w / h, h)."""
        return np.concatenate([xy, wh[..., :1] / wh[..., 1:2], wh[..., 1:2]], axis=-1)

    def initiate(self, z: np.ndarray):
        h = z[:, 3]
        mean = np.concatenate([z, np.zeros_like(z)], axis=1)
        std = np.stack([self.f_pos * self.wp * h, self.f_pos * self.wp * h,
                        np.full_like(h, self.a_pos), self.f_pos * self.wp * h,
                        self.f_vel * self.wv * h, self.f_vel * self.wv * h,
                        np.full_like(h, self.a_vel), self.f_vel * self.wv * h], axis=1)
        cov = np.zeros((len(z), 2 * NDIM, 2 * NDIM))
        idx = np.arange(2 * NDIM)
        cov[:, idx, idx] = std ** 2
        return mean, cov

    def predict(self, mean, cov, q):
        h = mean[:, 3]
        std = np.stack([self.wp * h, self.wp * h, np.full_like(h, self.a_pos), self.wp * h,
                        self.wv * h, self.wv * h, np.full_like(h, self.a_vel), self.wv * h], axis=1)
        mean = mean @ self.Fm.T
        cov = self.Fm @ cov @ self.Fm.T
        idx = np.arange(2 * NDIM)
        cov[:, idx, idx] += q[:, None] * std ** 2
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[:, 3]
        r = np.stack([self.wp * h, self.wp * h, np.full_like(h, self.a_meas), self.wp * h], axis=1) ** 2
        S = self.Hm @ cov @ self.Hm.T
        S[:, np.arange(NDIM), np.arange(NDIM)] += r
        PHt = cov @ self.Hm.T                                    # (B, 8, 4)
        K = chol_solve(S, PHt.transpose(0, 2, 1)).transpose(0, 2, 1)
        innov = z - mean @ self.Hm.T
        mean = mean + np.einsum("bij,bj->bi", K, innov)
        cov = cov - K @ S @ K.transpose(0, 2, 1)
        return mean, cov

    def filter_grid(self, z: np.ndarray, obs: np.ndarray, q: np.ndarray):
        """Run rows over a common frame grid.

        z: (B, T, 4) measurements, obs: (B, T) bool, q: (B,). Each row starts at its first
        observation. Returns the posterior mean (B, T, 8) after each frame (NaN before birth).
        """
        B, T, _ = z.shape
        born = np.zeros(B, dtype=bool)
        mean = np.zeros((B, 2 * NDIM))
        cov = np.zeros((B, 2 * NDIM, 2 * NDIM))
        out = np.full((B, T, 2 * NDIM), np.nan)
        for t in range(T):
            o = obs[:, t]
            new = o & ~born
            alive = born.copy()
            if alive.any():
                mean[alive], cov[alive] = self.predict(mean[alive], cov[alive], q[alive])
                upd = alive & o
                if upd.any():
                    mean[upd], cov[upd] = self.update(mean[upd], cov[upd], z[upd, t])
            if new.any():
                mean[new], cov[new] = self.initiate(z[new, t])
                born |= new
            out[born, t] = mean[born]
        return out


def extrapolate(mean: np.ndarray, steps: int) -> np.ndarray:
    """Positions after s = 1 .. steps predicts from posterior means (B, 8) -> (B, steps, 2)."""
    s = np.arange(1, steps + 1, dtype=float)[None, :, None]
    return mean[:, None, :2] + s * mean[:, None, NDIM:NDIM + 2]


class KFModel(MotionModel):
    """Gap-aware KF behind predict(history, steps); filters each history from its birth."""

    def __init__(self, q_scale: float, consts: dict):
        self.q = q_scale
        self.kf = BatchKF(consts)

    def predict_batch(self, histories: list[History], steps: int) -> np.ndarray:
        ends = np.array([h.t[-1] for h in histories])
        starts = np.array([h.t[0] for h in histories])
        T = int((ends - starts).max()) + 1
        B = len(histories)
        z = np.zeros((B, T, 4))
        obs = np.zeros((B, T), dtype=bool)
        for i, h in enumerate(histories):
            col = h.t - h.t[-1] + T - 1          # align every history to end at column T-1
            z[i, col] = self.kf.measurement(h.xy, h.wh)
            obs[i, col] = True
        post = self.kf.filter_grid(z, obs, np.full(B, float(self.q)))
        return extrapolate(post[:, -1], steps)
