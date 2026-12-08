"""RM2: run the 5 tracker configurations on cached validation detections.

Conditions: no loss (L = 0) + 9 pattern x level conditions x seeds (uniform once).
Models come from configs/selected.yaml (CV w, KF q, LSTM / T-LSTM runs).

Usage:
    python -m tatrack.rm2.run --runs <runs_dir> --workers 8 --out reports/phase_f
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.countline import select_line
from tatrack.data.frames import annotated_blocks, clipped_range
from tatrack.data.split import sequences, xml_path
from tatrack.data.xml_reader import image_size, read_sequence
from tatrack.rm1.evaluate import conditions
from tatrack.rm2.metrics import add_deferred, count_metrics, gt_by_frame, tracking_metrics
from tatrack.sim.mask import make_mask
from tatrack.track.detect import load_detections
from tatrack.track.run import gt_count, run_sequence

NO_LOSS = ("none", "none", 0)
_W: dict = {}


def _init(paths: dict, runs: str | None, device: str) -> None:
    import torch
    torch.set_num_threads(1)
    dc, sc, tc, mc, det, sel = (load_config(paths[k]) for k in
                                ("data", "sim", "track", "motion", "detector", "selected"))
    ig = dc["ignored_region"]
    seqs = {}
    for name in sequences(dc, "val"):
        seq = read_sequence(xml_path(dc, name), flag_rule=ig["flag_rule"], drop_flagged=ig["drop_flagged"])
        first, last = clipped_range(seq, dc["frame_coverage"])
        _, img_h = image_size(resolve(dc["paths"]["images_dir"]), name)
        line = select_line(seq.segments, img_h, seq.ignored_regions, dc["count_line"])
        seqs[name] = {"seq": seq, "first": first, "T": last - first + 1,
                      "blocks": annotated_blocks(seq, dc["frame_coverage"]), "line_y": float(line.y),
                      "C": gt_count(seq.segments, line.y, seq.ignored_regions, dc["count_line"]["exclude_ignored"]),
                      "gt": gt_by_frame(seq.segments), "dets": load_detections(det, name)}
    models = {}
    if "cv" in sel:
        from tatrack.motion.cv import CVModel
        models["cv"] = _Router(CVModel(sel["cv"]["w"]), H=2, F=10 ** 9)
    if runs:
        from tatrack.motion.neural import NeuralMotion
        for kind in ("lstm", "tlstm"):
            if kind in sel:
                models[kind] = NeuralMotion.load(Path(runs) / sel[kind]["run"] / "best.pt", device)
    _W.update(dc=dc, sc=sc, tc=tc, mc=mc, sel=sel, seqs=seqs, models=models)


class _Router:
    """Gives CV the same can_predict interface as the neural models (CV needs >= 2 observations)."""

    def __init__(self, model, H: int, F: int):
        self.model, self.H, self.F = model, H, F

    def can_predict(self, h, steps):
        return len(h.t) >= self.H and steps <= self.F

    def predict_batch(self, hs, steps):
        return self.model.predict_batch(hs, steps)


def _task(task: tuple) -> dict:
    config, pattern, level, seed, name = task
    W = _W
    s = W["seqs"][name]
    if pattern == "none":
        mask = np.ones(s["T"], dtype=np.uint8)
    else:
        mask = make_mask(W["sc"], name, s["T"], pattern, level, seed)
    regions = s["seq"].ignored_regions
    res = run_sequence(s["dets"], mask, s["first"], s["blocks"], s["line_y"], regions, config=config,
                       track_cfg=W["tc"], kf_consts=W["mc"]["kf"]["bytetrack"],
                       kf_q=float(W["sel"]["kf"]["q_scale"]), model=W["models"].get(config),
                       exclude_ignored=W["dc"]["count_line"]["exclude_ignored"])
    eval_frames = [f for a, b in s["blocks"] for f in range(a, b + 1) if mask[f - s["first"]]]
    ev = W["tc"]["eval"]
    tm = tracking_metrics(res.outputs, s["gt"], eval_frames, regions, ev["iou_threshold"],
                          ev["ignored_center_inside"])
    return {"config": config, "pattern": pattern, "level": level, "seed": seed, "seq": name,
            "n_blocks": len(s["blocks"]), **tm, **count_metrics(s["C"], res.counts),
            **{f"pred_{k}": v for k, v in res.handlers.items()}}


def tasks(configs, sim_cfg, seq_names):
    conds = [NO_LOSS] + [(p, lv, cs) for p, lv, s, cs in conditions(sim_cfg) if not (p == "uniform" and s != cs)]
    return [(c, p, lv, s, n) for c in configs for p, lv, s in conds for n in seq_names]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", help="Training runs folder (needed for lstm / tlstm)")
    ap.add_argument("--configs", nargs="+", help="Subset of configs (default: all available)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="reports/phase_f")
    for k in ("data", "sim", "track", "motion", "detector", "selected"):
        ap.add_argument(f"--{k}", default=f"configs/{k}.yaml")
    args = ap.parse_args(argv)
    paths = {k: getattr(args, k) for k in ("data", "sim", "track", "motion", "detector", "selected")}
    tc, sel, sc, dc = (load_config(paths[k]) for k in ("track", "selected", "sim", "data"))
    available = [c for c in tc["configs"] if c in ("default", "kf") or c in sel and (c == "cv" or args.runs)]
    configs = args.configs or available
    missing = [c for c in configs if c not in available]
    if missing:
        ap.error(f"configs not available (selected.yaml / --runs): {missing}")
    todo = tasks(configs, sc, sequences(dc, "val"))
    print(f"{len(todo)} tracker runs, configs={configs}, workers={args.workers}", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(paths, args.runs, args.device)) as ex:
        for i, r in enumerate(ex.map(_task, todo, chunksize=4)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)}", flush=True)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    prev = out / "rm2_results.csv"
    if args.configs and prev.exists():          # keep rows of configurations not rerun
        old = pd.read_csv(prev)
        df = pd.concat([old[~old["config"].isin(configs)], df], ignore_index=True)
    df.to_csv(prev, index=False)
    runinfo.save(out / "run_rm2", list(paths.values()))
    print(f"Wrote {out / 'rm2_results.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
