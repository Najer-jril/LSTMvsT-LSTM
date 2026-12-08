"""Run one tracker configuration over one sequence under one frame-loss mask (RM2).

Per D-A13 the sequence is split into contiguous annotated blocks; the tracker is reset per
block, the counting line is one per sequence and counts are summed over blocks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tatrack.data.xml_reader import Segment, in_regions
from tatrack.track.tracker import GapByteTracker

ID_BLOCK = 1_000_000          # global id = block index * ID_BLOCK + tracker id


def crosses(p0, p1, y: float, regions: np.ndarray, exclude_ignored: bool) -> bool:
    """Same rule as the GT counting line: side change of cy w.r.t. y, x interpolated."""
    (x0, y0), (x1, y1) = p0, p1
    if not ((y0 < y <= y1) or (y1 < y <= y0)):
        return False
    x = x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return not (exclude_ignored and in_regions(np.array([x]), np.array([y]), regions)[0])


class Zones:
    """Ignored areas: (N, 4) rectangles (UA-DETRAC) and/or polygons [(n, 2), ...] (prototype)."""

    def __init__(self, rects: np.ndarray | None = None, polygons: list | None = None):
        from matplotlib.path import Path as MplPath
        self.rects = np.zeros((0, 4)) if rects is None else np.asarray(rects, dtype=float).reshape(-1, 4)
        self.polys = [MplPath(np.asarray(p, dtype=float)) for p in (polygons or []) if len(p) >= 3]

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        inside = in_regions(x, y, self.rects)
        for poly in self.polys:
            inside |= poly.contains_points(np.stack([x, y], 1))
        return inside


def segment_crosses(p0, p1, a, b, zones: Zones | None) -> bool:
    """Point moves from one side of line A-B to the other, through the A-B segment.

    Same side rule as the horizontal GT line (side < 0 vs >= 0)."""
    a, b, p0, p1 = (np.asarray(v, dtype=float) for v in (a, b, p0, p1))
    d = b - a
    s0 = d[0] * (p0[1] - a[1]) - d[1] * (p0[0] - a[0])
    s1 = d[0] * (p1[1] - a[1]) - d[1] * (p1[0] - a[0])
    if (s0 < 0) == (s1 < 0):
        return False
    t = s0 / (s0 - s1)                            # intersection along p0 -> p1
    q = p0 + t * (p1 - p0)
    u = np.dot(q - a, d) / np.dot(d, d)           # position along A -> B
    if not (0.0 <= u <= 1.0):
        return False
    return not (zones is not None and zones.contains(q[0], q[1])[0])


def gt_count(segments: list[Segment], y: float, regions: np.ndarray, exclude_ignored: bool) -> int:
    """C: GT vehicle IDs crossing the line (all GT frames, independent of the mask)."""
    ids = set()
    for s in segments:
        for i in range(len(s) - 1):
            if crosses((s.cx[i], s.cy[i]), (s.cx[i + 1], s.cy[i + 1]), y, regions, exclude_ignored):
                ids.add(s.vehicle_id)
                break
    return len(ids)


@dataclass
class SeqResult:
    outputs: np.ndarray                      # (M, 6) frame, id, x1, y1, x2, y2 (received frames only)
    counts: list[dict] = field(default_factory=list)   # id, frame, via_fill, reconnected
    handlers: dict = field(default_factory=dict)        # handler -> number of predict calls
    log: list = field(default_factory=list)

    @property
    def c_hat(self) -> int:
        return len(self.counts)


def run_sequence(dets: np.ndarray, mask: np.ndarray, first: int, blocks: list[tuple[int, int]],
                 line_y, regions, *, config: str, track_cfg: dict, kf_consts: dict,
                 kf_q: float, model=None, exclude_ignored: bool = True, log: bool = False,
                 recorder=None) -> SeqResult:
    """line_y: horizontal line y (RM2, UA-DETRAC) or ((ax, ay), (bx, by)) (prototype).
    regions: (N, 4) rectangles or a Zones object. recorder(event) is called after every
    received frame with the outputs, observations, fills and new counts (for rendering)."""
    if isinstance(line_y, (int, float, np.floating)):
        cross = lambda p0, p1: crosses(p0, p1, float(line_y), np.asarray(regions), exclude_ignored)
    else:
        zones = regions if isinstance(regions, Zones) else Zones(rects=regions)
        la, lb = line_y
        cross = lambda p0, p1: segment_crosses(p0, p1, la, lb, zones if exclude_ignored else None)
    by_frame = {}
    if len(dets):
        order = np.argsort(dets[:, 0], kind="stable")
        d = dets[order]
        frames, starts = np.unique(d[:, 0].astype(int), return_index=True)
        for f, a, b in zip(frames, starts, list(starts[1:]) + [len(d)]):
            by_frame[int(f)] = d[a:b, 1:6]
    empty = np.zeros((0, 5), dtype=np.float32)
    outputs, counts, handlers, logs = [], [], {}, []
    for bi, (a, b) in enumerate(blocks):
        tr = GapByteTracker(track_cfg["bytetrack"], config, track_cfg["max_lost_frames"], kf_consts,
                            kf_q, model)
        if log:
            tr.log = []
        last_pt: dict[int, tuple] = {}       # track id -> (frame, x, y, is_fill)
        counted: dict[int, dict] = {}
        tracks_by_id = {}
        for f in range(a, b + 1):
            if not mask[f - first]:
                continue
            out = tr.step(by_frame.get(f, empty), f)
            for r in out:
                outputs.append((f, bi * ID_BLOCK + int(r[4]), *r[:4]))
            out = np.asarray([(bi * ID_BLOCK + int(r[4]), *r[:4]) for r in out]).reshape(-1, 5)
            pool = tr.tracked_stracks + tr.lost_stracks
            for t in pool:
                tracks_by_id[t.track_id] = t
                if t.handler is not None and t.pred_frame == f:
                    handlers[t.handler] = handlers.get(t.handler, 0) + 1
            # counting path: fills (masked frames) first, then this frame's observation
            new_pts: dict[int, list] = {tid: [(fr, x, y, True) for fr, x, y in fl]
                                        for tid, fl in tr.last_fills.items()}
            for t in tr.tracked_stracks:
                if t.matched_frames and t.matched_frames[-1] == f:
                    x, y = t.obs_xy[-1]
                    new_pts.setdefault(t.track_id, []).append((f, float(x), float(y), False))
            new_counts = []
            for tid, pts in new_pts.items():
                t = tracks_by_id.get(tid)
                for p in pts:
                    prev = last_pt.get(tid)
                    last_pt[tid] = p
                    if prev is None or tid in counted or t is None or not t.is_activated:
                        continue
                    if cross(prev[1:3], p[1:3]):
                        counted[tid] = {"id": bi * ID_BLOCK + tid, "frame": p[0],
                                        "via_fill": bool(prev[3] or p[3])}
                        new_counts.append(bi * ID_BLOCK + tid)
            if recorder is not None:
                recorder({"frame": f, "block": bi, "outputs": out,
                          "points": {bi * ID_BLOCK + tid: pts for tid, pts in new_pts.items()},
                          "new_counts": new_counts, "n_counted": len(counts) + len(counted),
                          "handlers": {bi * ID_BLOCK + t.track_id: t.handler for t in pool}})
        for tid, c in counted.items():
            t = tracks_by_id[tid]
            c["reconnected"] = (not c["via_fill"]) or any(m > c["frame"] for m in t.matched_frames)
            counts.append(c)
        if log:
            logs.extend(tr.log)
    arr = np.asarray(outputs, dtype=np.float64).reshape(-1, 6)
    return SeqResult(arr, counts, handlers, logs)
