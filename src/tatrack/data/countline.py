"""Counting line from GT: one horizontal line per sequence (brief §7).

A vehicle crosses row y between consecutive frames t, t+1 when its center moves
from one side (cy < y) to the other (cy >= y). The crossing point x is linearly
interpolated; crossings inside ignored regions are skipped when configured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tatrack.data.xml_reader import Segment, in_regions


@dataclass
class CountLine:
    y: int
    n_vehicles: int          # unique vehicle IDs crossing the line
    candidates: np.ndarray   # searched rows
    counts: np.ndarray       # unique vehicle IDs crossing each candidate row


def _step_crossings(seg: Segment, rows: np.ndarray, regions: np.ndarray,
                    exclude_ignored: bool):
    """Yield (frame_after_crossing, row) for every valid crossing of any row in rows."""
    rows_set_min, rows_set_max = rows[0], rows[-1]
    for i in range(len(seg) - 1):
        y0, y1 = seg.cy[i], seg.cy[i + 1]
        lo, hi = min(y0, y1), max(y0, y1)
        if hi < rows_set_min or lo >= rows_set_max:
            continue
        hit = rows[(rows > lo) & (rows <= hi)]
        if len(hit) == 0:
            continue
        t = (hit - y0) / (y1 - y0)
        x = seg.cx[i] + t * (seg.cx[i + 1] - seg.cx[i])
        if exclude_ignored:
            ok = ~in_regions(x, hit, regions)
            hit = hit[ok]
        for r in hit:
            yield int(seg.frames[i + 1]), int(r)


def candidate_rows(img_h: int, cfg: dict) -> np.ndarray:
    lo = math.ceil(cfg["y_min_frac"] * img_h)
    hi = math.floor(cfg["y_max_frac"] * img_h)
    return np.arange(lo, hi + 1, cfg["row_step_px"], dtype=float)


def select_line(segments: list[Segment], img_h: int, regions: np.ndarray,
                cfg: dict) -> CountLine:
    rows = candidate_rows(img_h, cfg)
    row_index = {int(r): i for i, r in enumerate(rows)}
    crossed: dict[int, set[int]] = {}
    for seg in segments:
        ids = crossed.setdefault(seg.vehicle_id, set())
        for _, r in _step_crossings(seg, rows, regions, cfg["exclude_ignored"]):
            ids.add(r)
    counts = np.zeros(len(rows), dtype=int)
    for rs in crossed.values():
        for r in rs:
            counts[row_index[r]] += 1
    mid = (rows[0] + rows[-1]) / 2.0
    # Highest count; tie-break: closest to middle of range, then smaller y.
    order = sorted(range(len(rows)), key=lambda i: (-counts[i], abs(rows[i] - mid), rows[i]))
    best = order[0]
    return CountLine(int(rows[best]), int(counts[best]), rows, counts)


def first_crossing_ages(segments: list[Segment], line_y: int, regions: np.ndarray,
                        exclude_ignored: bool) -> dict[int, int]:
    """Per vehicle ID: segment age (frames since segment start) at its first crossing."""
    row = np.array([float(line_y)])
    first: dict[int, tuple[int, int]] = {}
    for seg in segments:
        for frame, _ in _step_crossings(seg, row, regions, exclude_ignored):
            age = frame - int(seg.frames[0])
            if seg.vehicle_id not in first or frame < first[seg.vehicle_id][0]:
                first[seg.vehicle_id] = (frame, age)
            break
    return {vid: age for vid, (_, age) in first.items()}
