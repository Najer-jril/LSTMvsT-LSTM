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
                 line_y: float, regions: np.ndarray, *, config: str, track_cfg: dict, kf_consts: dict,
                 kf_q: float, model=None, exclude_ignored: bool = True, log: bool = False) -> SeqResult:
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
            for tid, pts in new_pts.items():
                t = tracks_by_id.get(tid)
                for p in pts:
                    prev = last_pt.get(tid)
                    last_pt[tid] = p
                    if prev is None or tid in counted or t is None or not t.is_activated:
                        continue
                    if crosses(prev[1:3], p[1:3], line_y, regions, exclude_ignored):
                        counted[tid] = {"id": bi * ID_BLOCK + tid, "frame": p[0],
                                        "via_fill": bool(prev[3] or p[3])}
        for tid, c in counted.items():
            t = tracks_by_id[tid]
            c["reconnected"] = (not c["via_fill"]) or any(m > c["frame"] for m in t.matched_frames)
            counts.append(c)
        if log:
            logs.extend(tr.log)
    arr = np.asarray(outputs, dtype=np.float64).reshape(-1, 6)
    return SeqResult(arr, counts, handlers, logs)
