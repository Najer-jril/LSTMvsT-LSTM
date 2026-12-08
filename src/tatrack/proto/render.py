"""Two-panel video rendering (proposal §3.4.1): boxes, ids, trajectories (solid), fill positions
(dashed), counting line, hatched ignored areas, vehicle counter and a lost-frame marker.
On a lost frame both panels hold the last received frame."""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np


def bgr(hexcol: str) -> tuple[int, int, int]:
    h = hexcol.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


class SideTrack:
    """Per-frame drawing state of one tracker, rebuilt from run_sequence recorder events."""

    def __init__(self, events: list[dict], counts: list[dict], trail_points: int,
                 switches: list[dict] | None = None, switch_frames: int = 0):
        self.by_frame = {e["frame"]: e for e in events}
        self.switch_at = defaultdict(dict)        # frame -> {new_id: old_id}
        for sw in switches or []:
            self.switch_at[sw["frame"]][sw["new_id"]] = sw["old_id"]
        self.switch_frames = switch_frames
        self.active_sw: dict[int, tuple[int, int]] = {}   # new_id -> (old_id, until_frame)
        self.n_switch = 0
        self.fills = defaultdict(dict)            # frame -> {gid: (x, y)}
        for e in events:
            for gid, pts in e["points"].items():
                for fr, x, y, is_fill in pts:
                    if is_fill:
                        self.fills[fr][gid] = (x, y)
        self.count_frames = sorted(c["frame"] for c in counts)
        self.trail_points = trail_points
        self.trails = defaultdict(lambda: deque(maxlen=trail_points))
        self.gap_paths: dict = {}                 # gid -> list of points during the current gap

    def advance(self, f: int, received: bool):
        """Update trails; return (boxes, gap_paths, n_counted) for frame f."""
        boxes = []
        if received:
            self.gap_paths = {}
            e = self.by_frame.get(f)
            if e is not None:
                for gid, pts in e["points"].items():
                    for fr, x, y, is_fill in pts:
                        if not is_fill:
                            self.trails[gid].append((x, y))
                boxes = [(int(r[0]), r[1:5]) for r in e["outputs"]]
        else:
            for gid, p in self.fills.get(f, {}).items():
                if gid not in self.gap_paths:
                    start = self.trails[gid][-1] if self.trails[gid] else p
                    self.gap_paths[gid] = [start]
                self.gap_paths[gid].append(p)
        for new, old in self.switch_at.get(f, {}).items():
            self.active_sw[new] = (old, f + self.switch_frames)
            self.n_switch += 1
        self.active_sw = {k: v for k, v in self.active_sw.items() if v[1] >= f}
        n = int(np.searchsorted(self.count_frames, f, side="right"))
        return boxes, self.gap_paths, n


def _dashed(img, pts, color, thick, dash):
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        d = float(np.hypot(x1 - x0, y1 - y0))
        n = max(int(d // dash), 1)
        for i in range(0, n, 2):
            a, b = i / n, min((i + 1) / n, 1.0)
            cv2.line(img, (int(x0 + a * (x1 - x0)), int(y0 + a * (y1 - y0))),
                     (int(x0 + b * (x1 - x0)), int(y0 + b * (y1 - y0))), color, thick, cv2.LINE_AA)


def _zones(img, rects, polys, color, step):
    over = img.copy()
    mask = np.zeros(img.shape[:2], np.uint8)
    for l, t, w, h in rects:
        cv2.rectangle(mask, (int(l), int(t)), (int(l + w), int(t + h)), 255, -1)
    for p in polys:
        cv2.fillPoly(mask, [np.asarray(p, np.int32)], 255)
    hatch = np.zeros_like(mask)
    H, W = mask.shape
    for c in range(-H, W, step):
        cv2.line(hatch, (c, H), (c + H, 0), 255, 1)
    sel = (mask > 0) & (hatch > 0)
    over[sel] = color
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    over[edge] = color
    return cv2.addWeighted(over, 0.8, img, 0.2, 0) if sel.any() else img


def draw_panel(img, rc, title, boxes, gap_paths, n, received, line, rects, polys, trails,
               switches: dict | None = None, n_switch: int | None = None):
    scale = rc["panel_scale"]
    out = img.copy()
    if not received:
        out = (out * rc["lost_dim"]).astype(np.uint8)
    out = _zones(out, rects, polys, bgr(rc["zone_color"]), rc["hatch_step_px"])
    (ax, ay), (bx, by) = line
    cv2.line(out, (int(ax), int(ay)), (int(bx), int(by)), bgr(rc["line_color"]), 2, cv2.LINE_AA)
    cols = [bgr(c) for c in rc["id_colors"]]
    col = lambda gid: cols[gid % len(cols)]
    shown = {gid for gid, _ in boxes} | set(gap_paths)          # only tracks visible in this frame
    for gid, pts in trails.items():
        if gid in shown and len(pts) > 1:
            cv2.polylines(out, [np.asarray(pts, np.int32)], False, col(gid), 2, cv2.LINE_AA)
    for gid, pts in gap_paths.items():
        _dashed(out, pts, col(gid), 2, rc["dash_px"])
        x, y = pts[-1]
        cv2.circle(out, (int(x), int(y)), 4, col(gid), -1, cv2.LINE_AA)
    switches = switches or {}
    for gid, (x1, y1, x2, y2) in boxes:
        c = col(gid)
        if gid in switches:                           # ID switch: "#old -> #new" in a highlight frame
            sc = bgr(rc["switch_color"])
            cv2.rectangle(out, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), sc, 4)
            label = f"#{switches[gid][0] % 1_000_000} -> #{gid % 1_000_000}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, rc["font_scale"] * 1.4, 2)
            lx = int(min(max(x1 - 3, 0), out.shape[1] - tw - 13))     # keep the label inside the frame
            ly = int(max(y1 - 3, th + 11))
            cv2.rectangle(out, (lx, ly - th - 11), (lx + tw + 13, ly), sc, -1)
            cv2.putText(out, label, (lx + 6, ly - 6), cv2.FONT_HERSHEY_SIMPLEX, rc["font_scale"] * 1.4,
                        (255, 255, 255), 2, cv2.LINE_AA)
            continue
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), c, rc["box_thickness"])
        label = f"ID {gid % 1_000_000}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, rc["font_scale"], 1)
        cv2.rectangle(out, (int(x1), int(y1) - th - 6), (int(x1) + tw + 6, int(y1)), c, -1)
        cv2.putText(out, label, (int(x1) + 3, int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, rc["font_scale"],
                    (255, 255, 255), 1, cv2.LINE_AA)
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    head = np.full((rc["header_px"], out.shape[1], 3), 25, np.uint8)
    cv2.putText(head, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (239, 239, 239), 1, cv2.LINE_AA)
    txt = f"Terhitung: {n}" if n_switch is None else f"Ganti ID: {n_switch}   Terhitung: {n}"
    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(head, txt, (out.shape[1] - tw - 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (239, 239, 239), 2, cv2.LINE_AA)
    if not received:
        cv2.rectangle(out, (0, 0), (170, 28), bgr(rc["lost_color"]), -1)
        cv2.putText(out, "FRAME HILANG", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([head, out])


def render(frame_iter, first: int, n_frames: int, mask: np.ndarray, sides: list[tuple[str, SideTrack]],
           line, rects, polys, rc: dict, writer, progress=None) -> None:
    """frame_iter yields BGR frames for original indices first .. first + n_frames - 1."""
    held = None
    for i, img in enumerate(frame_iter):
        if i >= n_frames:
            break
        f = first + i
        received = bool(mask[i])
        if received or held is None:
            held = img
        panels = []
        for title, st in sides:
            boxes, gaps, n = st.advance(f, received)
            sw = {k: v for k, v in st.active_sw.items()} if st.switch_frames else None
            panels.append(draw_panel(held, rc, title, boxes, gaps, n, received, line, rects, polys, st.trails,
                                     sw, st.n_switch if st.switch_frames else None))
        sep = np.full((panels[0].shape[0], 4, 3), 11, np.uint8)
        writer.write(np.hstack([panels[0], sep, panels[1]]))
        if progress and i % 50 == 0:
            progress(i / n_frames)
