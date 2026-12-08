"""History drop augmentation (50:50 random vs Gilbert-Elliott).

Returns keep masks (True = frame observed). First and last history frames are never dropped.
"""
from __future__ import annotations

import numpy as np


def sample_keep(n: int, H: int, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(keep (n, H) bool, is_ge (n,) bool) for n windows."""
    is_ge = rng.random(n) >= cfg["p_random"]
    u = rng.random((n, H))

    keep = np.empty((n, H), dtype=bool)
    # random: drop each frame with p_miss ~ U(a, b) per window
    p_miss = rng.uniform(*cfg["random_p_miss"], size=n)
    keep[~is_ge] = u[~is_ge] >= p_miss[~is_ge, None]

    # Gilbert-Elliott: L ~ U, burst mean ~ U per window; bad state = dropped
    idx = np.flatnonzero(is_ge)
    if len(idx):
        L = rng.uniform(*cfg["ge_L"], size=len(idx))
        b = rng.uniform(*cfg["ge_burst_mean"], size=len(idx))
        r = 1.0 / b
        p = L / (b * (1.0 - L))
        bad = u[idx, 0] < L                      # stationary start
        keep[idx, 0] = ~bad
        for t in range(1, H):
            ut = u[idx, t]
            bad = np.where(bad, ut >= r, ut < p)
            keep[idx, t] = ~bad

    keep[:, 0] = True
    keep[:, -1] = True
    return keep, is_ge
