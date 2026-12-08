"""RM2 metrics: TrackEval CLEAR + Identity (IoU 0.5, received frames only) and counting errors."""
from __future__ import annotations

import numpy as np

from tatrack.data.xml_reader import Segment, in_regions

_CLEAR = _ID = None


def _metrics(threshold: float):
    global _CLEAR, _ID
    if _CLEAR is None:
        from trackeval.metrics import CLEAR, Identity
        cfg = {"THRESHOLD": threshold, "PRINT_CONFIG": False}
        _CLEAR, _ID = CLEAR(cfg), Identity(cfg)
    return _CLEAR, _ID


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (n, 4) and b (m, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def gt_by_frame(segments: list[Segment]) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """frame -> (vehicle ids, xyxy boxes, ignored flags)."""
    rows: dict[int, list] = {}
    for s in segments:
        for i, f in enumerate(s.frames):
            rows.setdefault(int(f), []).append(
                (s.vehicle_id, s.cx[i] - s.w[i] / 2, s.cy[i] - s.h[i] / 2, s.cx[i] + s.w[i] / 2,
                 s.cy[i] + s.h[i] / 2, s.ignored[i]))
    return {f: (np.array([r[0] for r in v]), np.array([r[1:5] for r in v], dtype=float),
                np.array([r[5] for r in v], dtype=bool)) for f, v in rows.items()}


def tracking_metrics(outputs: np.ndarray, gt: dict, eval_frames: list[int], regions: np.ndarray,
                     threshold: float, drop_ignored: bool) -> dict:
    """outputs: (M, 6) frame, id, x1, y1, x2, y2."""
    clear, ident = _metrics(threshold)
    by_f = {}
    for r in outputs:
        by_f.setdefault(int(r[0]), []).append(r)
    gmap, tmap = {}, {}
    gt_ids, tr_ids, sims = [], [], []
    for f in eval_frames:
        gi, gb, gign = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0, bool)))
        keep = ~gign if drop_ignored else np.ones(len(gi), bool)
        gi, gb = gi[keep], gb[keep]
        tr = np.array(by_f.get(f, []), dtype=float).reshape(-1, 6)
        if drop_ignored and len(tr):
            c = (tr[:, 2:4] + tr[:, 4:6]) / 2
            tr = tr[~in_regions(c[:, 0], c[:, 1], regions)]
        gt_ids.append(np.array([gmap.setdefault(int(v), len(gmap)) for v in gi], dtype=int))
        tr_ids.append(np.array([tmap.setdefault(int(v), len(tmap)) for v in tr[:, 1]], dtype=int))
        sims.append(iou(gb, tr[:, 2:6]))
    data = {"num_timesteps": len(eval_frames), "num_gt_ids": len(gmap), "num_tracker_ids": len(tmap),
            "num_gt_dets": int(sum(len(x) for x in gt_ids)),
            "num_tracker_dets": int(sum(len(x) for x in tr_ids)),
            "gt_ids": gt_ids, "tracker_ids": tr_ids, "similarity_scores": sims}
    c, i = clear.eval_sequence(data), ident.eval_sequence(data)
    return {"IDF1": float(i["IDF1"]), "IDP": float(i["IDP"]), "IDR": float(i["IDR"]),
            "IDSW": int(c["IDSW"]), "Frag": int(c["Frag"]), "MOTA": float(c["MOTA"]),
            "n_gt_dets": data["num_gt_dets"], "n_tr_dets": data["num_tracker_dets"]}


def count_metrics(c_true: int, counts: list[dict]) -> dict:
    """Main counting metrics (proposal §3.3.6/§3.5.2: fill positions count) + count origin."""
    c_hat = len(counts)
    fill = [c for c in counts if c["via_fill"]]
    never = sum(not c["reconnected"] for c in fill)
    return add_deferred({"C": c_true, "C_hat": c_hat, "dC": c_hat - c_true,
                         "E_pct": 100.0 * abs(c_hat - c_true) / c_true if c_true else np.nan,
                         "n_count_obs": c_hat - len(fill), "n_count_fill": len(fill),
                         "n_count_fill_reconnected": len(fill) - never,
                         "n_count_fill_never_reconnected": never})


def add_deferred(r):
    """Sensitivity analysis "deferred count" (TD-005 audit proposal), no rerun needed:
    a count triggered by fill positions on a track that is never re-associated is dropped.

    Works on a dict (one run) or a DataFrame with C, C_hat, n_count_fill_never_reconnected.
    """
    r["C_hat_deferred"] = r["C_hat"] - r["n_count_fill_never_reconnected"]
    r["dC_deferred"] = r["C_hat_deferred"] - r["C"]
    if isinstance(r, dict):
        r["E_pct_deferred"] = 100.0 * abs(r["dC_deferred"]) / r["C"] if r["C"] else np.nan
    else:
        r["E_pct_deferred"] = (100.0 * r["dC_deferred"].abs() / r["C"]).where(r["C"] > 0)
        if "n_count_obs" not in r:
            r["n_count_obs"] = r["C_hat"] - r["n_count_fill"]
            r["n_count_fill_reconnected"] = r["n_count_fill"] - r["n_count_fill_never_reconnected"]
    return r


def id_switch_events(outputs: np.ndarray, gt: dict, eval_frames: list[int], regions: np.ndarray,
                     threshold: float, drop_ignored: bool) -> list[dict]:
    """Frame-level ID switches as in TrackEval CLEAR: GT-tracker matching per frame (Hungarian on IoU,
    previous matches preferred), a switch when a GT id is matched to a different tracker id than at its
    last match. Returns [{frame, gt_id, old_id, new_id}]; len() equals CLEAR IDSW."""
    from scipy.optimize import linear_sum_assignment
    by_f = {}
    for r in outputs:
        by_f.setdefault(int(r[0]), []).append(r)
    prev_match: dict[int, int] = {}       # gt id -> tracker id at the previous frame (if matched)
    last_match: dict[int, int] = {}       # gt id -> tracker id at its last match
    events = []
    for f in eval_frames:
        gi, gb, gign = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0, bool)))
        keep = ~gign if drop_ignored else np.ones(len(gi), bool)
        gi, gb = gi[keep], gb[keep]
        tr = np.array(by_f.get(f, []), dtype=float).reshape(-1, 6)
        if drop_ignored and len(tr):
            c = (tr[:, 2:4] + tr[:, 4:6]) / 2
            tr = tr[~in_regions(c[:, 0], c[:, 1], regions)]
        cur = {}
        if len(gi) and len(tr):
            sim = iou(gb, tr[:, 2:6])
            tids = tr[:, 1].astype(int)
            score = sim.copy()
            for a, g in enumerate(gi):
                if int(g) in prev_match:
                    score[a, tids == prev_match[int(g)]] += 1000.0
            score[sim < threshold - np.finfo(float).eps] = 0
            rows, cols = linear_sum_assignment(-score)
            for a, b in zip(rows, cols):
                if sim[a, b] >= threshold - np.finfo(float).eps:
                    cur[int(gi[a])] = int(tids[b])
        for g, t in cur.items():
            if g in last_match and last_match[g] != t:
                events.append({"frame": f, "gt_id": g, "old_id": last_match[g], "new_id": t})
            last_match[g] = t
        prev_match = cur
    return events
