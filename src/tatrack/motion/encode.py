"""History encoding shared by training and inference (same code path on both sides).

Grid convention: history covers H consecutive frames ending at the last observation.
`xy` is (B, H, 2) positions on that grid, `keep` is (B, H) bool: True where the track
has an observation. Position 0 must hold a valid (possibly forward-filled) value and
the last position is always observed.
"""
from __future__ import annotations

import numpy as np


def encode_batch(xy: np.ndarray, keep: np.ndarray, sigma: float) -> dict[str, np.ndarray]:
    xy = np.asarray(xy, dtype=np.float32)
    keep = np.asarray(keep, dtype=bool).copy()
    B, H, _ = xy.shape
    if not keep[:, -1].all():
        raise ValueError("Last history frame must be observed")
    pos = np.arange(H)
    # forward fill: index of the latest kept position at or before each step (0 if none)
    ff = np.maximum.accumulate(np.where(keep, pos, 0), axis=1)
    filled = np.take_along_axis(xy, ff[..., None], axis=1)
    origin = filled[:, :1, :]
    rel = (filled - origin) / sigma

    lstm_x = np.concatenate([rel, keep[..., None].astype(np.float32)], axis=2)

    # T-LSTM: observations only, left-aligned, with k = frames without observation
    # before each observation (for the first one: frames since window start).
    prev = np.where(keep, pos, -1)
    prev_kept = np.concatenate([np.full((B, 1), -1), np.maximum.accumulate(prev, axis=1)[:, :-1]], 1)
    k_all = pos - prev_kept - 1
    order = np.argsort(~keep, axis=1, kind="stable")       # kept positions first, in order
    valid = np.take_along_axis(keep, order, axis=1)
    t_x = np.take_along_axis(rel, order[..., None], axis=1) * valid[..., None]
    t_k = np.take_along_axis(k_all, order, axis=1) * valid

    return {
        "lstm_x": lstm_x.astype(np.float32),
        "t_x": t_x.astype(np.float32),
        "t_k": t_k.astype(np.float32),
        "t_valid": valid,
        "last": rel[:, -1, :].astype(np.float32),
        "origin": origin[:, 0, :].astype(np.float32),
    }


def history_grid(t: np.ndarray, xy: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid (H, 2) and keep (H,) for one track from its observations (frame t, position xy).

    The grid ends at the last observation. Frames without observation are forward-filled
    from the latest earlier observation (possibly before the window).
    """
    t = np.asarray(t, dtype=np.int64)
    xy = np.asarray(xy, dtype=np.float32)
    t_end = int(t[-1])
    start = t_end - H + 1
    if t[0] > start:
        raise ValueError(f"Track age {t_end - t[0] + 1} < H={H}")
    frames = np.arange(start, t_end + 1)
    idx = np.searchsorted(t, frames, side="right") - 1
    keep = t[idx] == frames
    return xy[idx], keep
