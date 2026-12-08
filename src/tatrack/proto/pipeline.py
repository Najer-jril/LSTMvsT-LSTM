"""Prototype pipeline (proposal §3.4.1, brief §8). The tracker, models, mask and counting all come
from tatrack (track/, motion/, sim/); nothing here re-implements them.

- run_upload: uploaded video, user line + ignored polygons, simulated loss; two trackers
  (ByteTrack default vs ByteTrack + selected model). No ground truth: qualitative only.
- run_demo:   UA-DETRAC validation sequence with cached detections and GT metrics, any two
  configurations side by side; numbers identical to the RM2 evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from tatrack.config import load_config, resolve
from tatrack.data.countline import select_line
from tatrack.data.frames import annotated_blocks, clipped_range
from tatrack.data.split import xml_path
from tatrack.data.xml_reader import image_size, read_sequence
from tatrack.proto.render import SideTrack, render
from tatrack.proto.video import Mp4Writer, frames, probe
from tatrack.rm2.metrics import count_metrics, gt_by_frame, id_switch_events, tracking_metrics
from tatrack.sim.mask import gap_lengths, make_mask
from tatrack.track.detect import load_detections, load_detector
from tatrack.track.run import Zones, gt_count, run_sequence


class Ctx:
    """Configs and models, loaded once per process."""

    def __init__(self, device: str = "cpu", device_det: str = "mps"):
        self.device_det = device_det
        names = ("data", "sim", "track", "motion", "detector", "selected", "prototype")
        self.cfg = {k: load_config(f"configs/{k}.yaml") for k in names}
        self.device = device
        self.models = self._models()
        self._detector = None

    def _models(self) -> dict:
        sel, pc = self.cfg["selected"], self.cfg["prototype"]
        models = {}
        if "cv" in sel:
            from tatrack.motion.cv import CVModel
            from tatrack.rm2.run import _Router
            models["cv"] = _Router(CVModel(sel["cv"]["w"]), H=2, F=10 ** 9)
        from tatrack.motion.neural import NeuralMotion
        for kind in ("lstm", "tlstm"):
            p = resolve(pc["runs_dir"]) / sel.get(kind, {}).get("run", "-") / "best.pt"
            if kind in sel and p.exists():
                models[kind] = NeuralMotion.load(p, self.device)
        return models

    @property
    def detector(self):
        if self._detector is None:
            self._detector = load_detector(self.cfg["detector"])
        return self._detector

    def available(self) -> list[str]:
        return ["default", "kf"] + [c for c in ("cv", "lstm", "tlstm") if c in self.models]

    def name(self, config: str) -> str:
        n = self.cfg["prototype"]["names"][config]
        if config in ("lstm", "tlstm"):
            s = self.cfg["selected"][config]
            n += f" (H{s['H']}/F{s['F']}{'/' + s['g'] if config == 'tlstm' else ''})"
        return n

    def track(self, config, dets, mask, first, blocks, line, zones, exclude_ignored=True):
        events = []
        res = run_sequence(dets, mask, first, blocks, line, zones, config=config, track_cfg=self.cfg["track"],
                           kf_consts=self.cfg["motion"]["kf"]["bytetrack"],
                           kf_q=float(self.cfg["selected"]["kf"]["q_scale"]),
                           model=self.models.get(config), exclude_ignored=exclude_ignored,
                           recorder=events.append)
        return res, events


def make_sim_mask(ctx: Ctx, name: str, n: int, pattern: str, level: str | None, seed: int) -> np.ndarray:
    if pattern == "none":
        return np.ones(n, dtype=np.uint8)
    return make_mask(ctx.cfg["sim"], name, n, pattern, level, int(seed))


def gap_summary(mask: np.ndarray, bins: list) -> dict:
    m = np.concatenate([[1], mask.astype(np.int8), [1]])
    d = np.diff(m)
    starts, ends = np.flatnonzero(d == -1), np.flatnonzero(d == 1)
    gaps = [{"start": int(a), "length": int(b - a)} for a, b in zip(starts, ends)]
    k = gap_lengths(mask)
    hist = []
    for lo, hi in bins:
        sel = (k >= lo) if hi is None else ((k >= lo) & (k <= hi))
        hist.append({"label": f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi else f">{lo - 1}"), "count": int(sel.sum())})
    lost = int((mask == 0).sum())
    return {"gaps": gaps, "summary": {"lossRate": lost / len(mask), "meanGap": lost / len(gaps) if gaps else 0.0,
                                      "gapCount": len(gaps), "longestGap": int(k.max()) if len(k) else 0,
                                      "histogram": hist}}


def _fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def _sides(ctx, left, right, res_l, ev_l, res_r, ev_r, sw_l=None, sw_r=None):
    rc = ctx.cfg["prototype"]["render"]
    tp, nf = rc["trail_points"], (rc["switch_label_frames"] if sw_l is not None else 0)
    return [(ctx.name(left), SideTrack(ev_l, res_l.counts, tp, sw_l, nf)),
            (ctx.name(right), SideTrack(ev_r, res_r.counts, tp, sw_r, nf))]


def _writer(out_mp4, w, h, fps, rc):
    pw = int(round(w * rc["panel_scale"]))
    ph = int(round(h * rc["panel_scale"])) + rc["header_px"]
    return Mp4Writer(out_mp4, 2 * pw + 4, ph, fps, rc["crf"], rc["preset"])


# ---- uploaded video ------------------------------------------------------------------------

def run_upload(ctx: Ctx, video: Path, file_name: str, line: dict, areas: list, sim: dict, out_dir: Path,
               progress=lambda stage, frac: None) -> dict:
    pc, rc = ctx.cfg["prototype"], ctx.cfg["prototype"]["render"]
    info = probe(video)
    pattern = pc["patterns"][sim["pattern"]]
    level = pc["levels"].get(sim.get("level")) if pattern != "none" else None
    seed = int(sim.get("seed", 0))
    n = info.n_frames
    mask = make_sim_mask(ctx, file_name, n, pattern, level, seed)
    polys = [[(p["x"], p["y"]) for p in a] for a in areas]
    zones = Zones(polygons=polys)
    det_cfg = ctx.cfg["detector"]
    rows, batch, idx = [], [], []

    def flush():
        res = ctx.detector.predict(batch, conf=det_cfg["conf_min"], iou=det_cfg["iou_nms"], max_det=det_cfg["max_det"],
                                   imgsz=det_cfg["imgsz"], device=ctx.device_det, verbose=False)
        for f, r in zip(idx, res):
            b = r.boxes
            if len(b):
                xyxy, conf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
                c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
                keep = ~zones.contains(c[:, 0], c[:, 1])      # UA-DETRAC ignored-region rule
                rows.append(np.hstack([np.full((keep.sum(), 1), f), xyxy[keep], conf[keep, None]]))
        batch.clear()
        idx.clear()

    for i, img in enumerate(frames(video)):
        if i >= n:
            break
        if mask[i]:
            batch.append(img)
            idx.append(i + 1)
            if len(batch) == 16:
                flush()
        if i % 25 == 0:
            progress("detect", i / n)
    if batch:
        flush()
    dets = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, 6), np.float32)
    progress("detect", 1.0)
    chosen = ctx.cfg["selected"].get("prototype_panel", {}).get("config", pc["right_model"])
    right = chosen if chosen in ctx.models else "kf"
    ln = ((line["a"]["x"], line["a"]["y"]), (line["b"]["x"], line["b"]["y"]))
    blocks = [(1, n)]
    res_l, ev_l = ctx.track("default", dets, mask, 1, blocks, ln, zones)
    progress("track", 0.5)
    res_r, ev_r = ctx.track(right, dets, mask, 1, blocks, ln, zones)
    progress("track", 1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    w = _writer(out_dir / "video.mp4", info.width, info.height, info.fps, rc)
    render(frames(video), 1, n, mask, _sides(ctx, "default", right, res_l, ev_l, res_r, ev_r), ln, [], polys, rc, w,
           progress=lambda fr: progress("render", fr))
    w.close()
    progress("render", 1.0)
    gs = gap_summary(mask, pc["gap_hist_bins"])
    result = {"file": {"name": file_name, "width": info.width, "height": info.height, "fps": info.fps,
                       "duration": _fmt(info.duration_s)},
              "config": {"pattern": sim["pattern"], "level": sim.get("level"), "seed": seed, "ignoreAreas": areas},
              "totalFrames": n, **gs, "line": line,
              "counts": {"baseline": res_l.c_hat, "lstm": res_r.c_hat},
              "models": {"left": ctx.name("default"), "right": ctx.name(right), "rightConfig": right},
              "note": "Video unggahan tidak memiliki ground truth: selisih jumlah kendaraan hanya perbedaan kedua tracker."}
    (out_dir / "result.json").write_text(json.dumps(result))
    return result


# ---- UA-DETRAC validation demo ----------------------------------------------------------------

def demo_key(seq, pattern, level, seed, left, right) -> str:
    return f"{seq}_{pattern}_{level or 'none'}_s{seed}_{left}_vs_{right}"


def run_demo(ctx: Ctx, seq_name: str, pattern: str, level: str | None, seed: int, left: str, right: str,
             out_dir: Path, progress=lambda stage, frac: None) -> dict:
    dc, pc, rc = ctx.cfg["data"], ctx.cfg["prototype"], ctx.cfg["prototype"]["render"]
    if seq_name not in dc["split"][pc["demo"]["split"]]:
        raise ValueError(f"{seq_name} is not a {pc['demo']['split']} sequence")
    ig = dc["ignored_region"]
    seq = read_sequence(xml_path(dc, seq_name), flag_rule=ig["flag_rule"], drop_flagged=ig["drop_flagged"])
    first, last = clipped_range(seq, dc["frame_coverage"])
    T = last - first + 1
    images = resolve(dc["paths"]["images_dir"]) / seq_name
    W, H = image_size(resolve(dc["paths"]["images_dir"]), seq_name)
    ly = float(select_line(seq.segments, H, seq.ignored_regions, dc["count_line"]).y)
    blocks = annotated_blocks(seq, dc["frame_coverage"])
    mask = make_sim_mask(ctx, seq_name, T, pattern, level, seed)
    dets = load_detections(ctx.cfg["detector"], seq_name)
    exclude = dc["count_line"]["exclude_ignored"]
    out = {}
    for side, cfg in (("left", left), ("right", right)):
        out[side] = ctx.track(cfg, dets, mask, first, blocks, ly, seq.ignored_regions, exclude)
        progress("track", 0.5 if side == "left" else 1.0)
    gt = gt_by_frame(seq.segments)
    C = gt_count(seq.segments, ly, seq.ignored_regions, exclude)
    ev = ctx.cfg["track"]["eval"]
    eval_frames = [f for a, b in blocks for f in range(a, b + 1) if mask[f - first]]
    metrics, switches = {}, {}
    for side, (res, _) in out.items():
        tm = tracking_metrics(res.outputs, gt, eval_frames, seq.ignored_regions, ev["iou_threshold"],
                              ev["ignored_center_inside"])
        metrics[side] = {**tm, **count_metrics(C, res.counts)}
        switches[side] = id_switch_events(res.outputs, gt, eval_frames, seq.ignored_regions,
                                          ev["iou_threshold"], ev["ignored_center_inside"])
    out_dir.mkdir(parents=True, exist_ok=True)
    w = _writer(out_dir / "video.mp4", W, H, dc["video"]["fps"], rc)
    imgs = (cv2.imread(str(images / f"img{f:05d}.jpg")) for f in range(first, last + 1))
    (rl, el_), (rr, er) = out["left"], out["right"]
    render(imgs, first, T, mask, _sides(ctx, left, right, rl, el_, rr, er, switches["left"], switches["right"]),
           ((0, ly), (W, ly)),
           seq.ignored_regions, [], rc, w, progress=lambda fr: progress("render", fr))
    w.close()
    gs = gap_summary(mask, pc["gap_hist_bins"])
    result = {"seq": seq_name, "pattern": pattern, "level": level, "seed": seed,
              "file": {"name": f"{seq_name}.mp4", "width": W, "height": H, "fps": dc["video"]["fps"],
                       "duration": _fmt(T / dc["video"]["fps"])},
              "totalFrames": T, "firstFrame": first, **gs, "lineY": ly, "C": C,
              "models": {"left": ctx.name(left), "right": ctx.name(right), "leftConfig": left, "rightConfig": right},
              "counts": {"baseline": metrics["left"]["C_hat"], "lstm": metrics["right"]["C_hat"]},
              "metrics": metrics, "switches": switches, "label": "Validasi — hasil awal"}
    (out_dir / "result.json").write_text(json.dumps(result, default=float))
    return result
