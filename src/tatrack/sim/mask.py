"""Frame-loss masks (proposal §3.3.4).

Mask value 1 = frame received, 0 = frame lost. Index 0 is the first frame of the
(clipped) sequence range and is always received.
"""
from __future__ import annotations

import math
import zlib
from fractions import Fraction

import numpy as np

PATTERN_CODE = {"uniform": 0, "random": 1, "ge": 2}
LEVEL_CODE = {"light": 0, "medium": 1, "heavy": 2}


def seq_rng(cfg: dict, seq: str, pattern: str, level: str, seed: int) -> np.random.Generator:
    """Generator that depends only on (sequence, pattern, level, seed), not on run order."""
    ss = np.random.SeedSequence(
        entropy=cfg["seed_entropy"],
        spawn_key=(zlib.crc32(seq.encode()), PATTERN_CODE[pattern], LEVEL_CODE[level], seed))
    return np.random.default_rng(ss)


def uniform_mask(n: int, fps_out: int, fps_in: int) -> np.ndarray:
    """Received frame j has index floor(j * fps_in / fps_out), computed exactly."""
    step = Fraction(fps_in, fps_out)
    mask = np.zeros(n, dtype=np.uint8)
    j = 0
    while (i := math.floor(j * step)) < n:
        mask[i] = 1
        j += 1
    return mask


def random_mask(n: int, L: float, rng: np.random.Generator) -> np.ndarray:
    """Each frame lost independently with probability L."""
    return (rng.random(n) >= L).astype(np.uint8)


def ge_params(L: float, burst_mean: float) -> tuple[float, float]:
    """Gilbert-Elliott transition probabilities (p: good->bad, r: bad->good)."""
    r = 1.0 / burst_mean
    p = L / (burst_mean * (1.0 - L))
    return p, r


def ge_mask(n: int, L: float, burst_mean: float, rng: np.random.Generator) -> np.ndarray:
    """Two-state Markov loss: bad state = frame lost. Initial state from stationary law."""
    p, r = ge_params(L, burst_mean)
    u = rng.random(n)
    mask = np.empty(n, dtype=np.uint8)
    bad = u[0] < p / (p + r)        # stationary P(bad) = L
    mask[0] = 0 if bad else 1
    for i in range(1, n):
        bad = (u[i] >= r) if bad else (u[i] < p)
        mask[i] = 0 if bad else 1
    return mask


def make_mask(cfg: dict, seq: str, n: int, pattern: str, level: str, seed: int) -> np.ndarray:
    lv = cfg["levels"][level]
    if pattern == "uniform":
        mask = uniform_mask(n, lv["uniform_fps"], cfg["fps"])
    elif pattern == "random":
        mask = random_mask(n, lv["random_L"], seq_rng(cfg, seq, pattern, level, seed))
    elif pattern == "ge":
        mask = ge_mask(n, lv["ge_L"], lv["ge_burst_mean"], seq_rng(cfg, seq, pattern, level, seed))
    else:
        raise ValueError(f"Unknown pattern '{pattern}'")
    if cfg["first_frame_always_received"]:
        mask[0] = 1
    return mask


def target_loss(cfg: dict, pattern: str, level: str) -> float:
    lv = cfg["levels"][level]
    if pattern == "uniform":
        return 1.0 - lv["uniform_fps"] / cfg["fps"]
    return lv[f"{pattern}_L"]


def target_burst(cfg: dict, pattern: str, level: str) -> float:
    """Expected mean gap length (consecutive lost frames)."""
    lv = cfg["levels"][level]
    if pattern == "uniform":
        return cfg["fps"] / lv["uniform_fps"] - 1.0
    if pattern == "random":
        return 1.0 / (1.0 - lv["random_L"])
    return float(lv["ge_burst_mean"])


def gap_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of runs of 0 in the mask."""
    m = np.concatenate([[1], np.asarray(mask, dtype=np.int8), [1]])
    d = np.diff(m)
    starts = np.flatnonzero(d == -1)
    ends = np.flatnonzero(d == 1)
    return ends - starts
