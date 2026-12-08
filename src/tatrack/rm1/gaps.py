"""Gap extraction for RM1.

A gap is a maximal run of masked frames (mask 0) inside one GT segment, bounded by the
last received observation t_l and the received frame t_l + k + 1 (GT present). Runs at
the start or end of a segment are not gaps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tatrack.data.xml_reader import Segment


@dataclass
class Gap:
    seg: int          # index into the sequence's segment list
    t_l: int          # last received frame before the gap (original index)
    k: int            # number of lost frames
    age: int          # t_l - first received frame of the segment + 1
    linear: bool | None   # None when the label cannot be computed (needs t_l - 1)


def received(seg: Segment, mask: np.ndarray, first_frame: int) -> np.ndarray:
    """Bool per segment frame: True if the frame is received by the mask."""
    return mask[seg.frames - first_frame].astype(bool)


def segment_gaps(seg_idx: int, seg: Segment, rec: np.ndarray, tol: float) -> list[Gap]:
    if not rec.any():
        return []
    first_rec = int(np.argmax(rec))
    m = np.concatenate([[1], rec.astype(np.int8), [1]])
    d = np.diff(m)
    starts = np.flatnonzero(d == -1)       # index of first lost frame
    ends = np.flatnonzero(d == 1)          # index after last lost frame
    out = []
    for s, e in zip(starts, ends):
        if s == 0 or e >= len(seg):        # no observation before, or no GT frame after
            continue
        if s <= first_rec:                 # track not born yet
            continue
        il = s - 1
        k = int(e - s)
        out.append(Gap(seg_idx, int(seg.frames[il]), k, int(il - first_rec + 1),
                       _linear(seg, il, k, tol)))
    return out


def _linear(seg: Segment, il: int, k: int, tol: float) -> bool | None:
    """All second differences at frames il .. il+k within tol (needs il-1 and il+k+1)."""
    if il < 1:
        return None
    sl = slice(il - 1, il + k + 2)
    ax = np.diff(seg.cx[sl], 2)
    ay = np.diff(seg.cy[sl], 2)
    return bool(np.all(np.abs(ax) <= tol) and np.all(np.abs(ay) <= tol))


def sequence_gaps(segments: list[Segment], mask: np.ndarray, first_frame: int,
                  tol: float) -> list[Gap]:
    gaps = []
    for i, s in enumerate(segments):
        gaps.extend(segment_gaps(i, s, received(s, mask, first_frame), tol))
    return gaps


def in_common_set(g: Gap, cfg: dict) -> bool:
    c = cfg["common_gap_set"]
    return g.age >= c["min_age"] and g.k + 1 <= c["max_k_plus_1"]
