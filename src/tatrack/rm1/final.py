"""Per-gap pass for the selected models (CV, KF, LSTM, T-LSTM) + linear interpolation.

Writes per-gap errors, per-step errors and gallery examples for the RM1 report.

Usage:
    python -m tatrack.rm1.final --runs <runs_dir> --out reports/phase_e
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.motion.kf import BatchKF
from tatrack.rm1.evaluate import (errors, iterate, kf_posteriors, observed_history, predict_cv,
                                  predict_interp, predict_kf)

MODELS = ("lstm", "tlstm", "cv", "kf", "interp")


def predict_all(sel, neural, sd, gs, mask, rec, kf, S, bs):
    """{model: (pred (G, S, 2), handler (G,))} for every selected model."""
    hists = [observed_history(sd, g, rec) for g in gs.gaps]
    post = kf_posteriors(sd, mask, [sel["kf"]["q_scale"]], kf)
    kf_pred = predict_kf(post, sd, gs, 0, 1, S)
    G = len(gs.gaps)
    out = {"cv": (predict_cv(hists, sel["cv"]["w"], S), np.full(G, "model")),
           "kf": (kf_pred, np.full(G, "model")),
           "interp": (predict_interp(sd, gs, S), np.full(G, "model"))}
    for kind, m in neural.items():
        use = (gs.k + 1) <= m.F
        pred = kf_pred.copy()
        idx = np.flatnonzero(use)
        for a in range(0, len(idx), bs):
            j = idx[a:a + bs]
            pred[j, :m.F] = m.predict_batch([hists[i] for i in j], m.F)
            pred[j, m.F:] = np.nan
        out[kind] = (pred, np.where(use, "model", "fallback_F"))
    return out


def _crop_jpeg(img_path: Path, pts: np.ndarray, margin: int, min_size: int, quality: int):
    from PIL import Image
    with Image.open(img_path) as im:
        W, H = im.size
        lo = np.nanmin(pts, 0) - margin
        hi = np.nanmax(pts, 0) + margin
        c, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, min_size / 2)
        x0, y0 = (max(int(v), 0) for v in c - half)
        x1, y1 = min(int(c[0] + half[0]), W), min(int(c[1] + half[1]), H)
        buf = io.BytesIO()
        im.crop((x0, y0, x1, y1)).convert("RGB").save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode(), [x0, y0, x1 - x0, y1 - y0]


def pick_gallery(rows: pd.DataFrame, gc: dict) -> dict[str, int]:
    """Row index (into the GE-heavy seed-0 per-gap table of one model) per example type."""
    r = rows
    pick = {}
    cand = {
        "lurus": r[(r.turn_deg <= gc["straight_max_turn_deg"]) & (r.disp_h >= gc["straight_min_disp_h"])
                   & (r.k >= gc["straight_min_k"])],
        "belok": r[r.disp_h >= gc["straight_min_disp_h"]],
        "berhenti": r[r.disp_h < gc["stopped_max_disp_h"]],
        "celah pendek": r[r.k <= gc["short_gap_max_k"]],
        "celah panjang": r[r.k >= gc["long_gap_min_k"]],
    }
    used = set()
    for name, c in cand.items():
        c = c[~c.gid.isin(used)]
        if name == "belok":
            c = c.sort_values("turn_deg", ascending=False)
        elif name == "celah panjang":
            c = c.sort_values("k", ascending=False)
        else:
            c = c.sort_values("age", ascending=False)
        if len(c):
            pick[name] = int(c.iloc[0].gid)
            used.add(pick[name])
    return pick


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", help="Training runs folder; without it only CV/KF/interp are run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="reports/phase_e")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--sim", default="configs/sim.yaml")
    ap.add_argument("--rm1", default="configs/rm1.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    ap.add_argument("--selected", default="configs/selected.yaml")
    args = ap.parse_args(argv)
    dc, sc, rc, mc, sel = (load_config(p) for p in
                           (args.data, args.sim, args.rm1, args.motion, args.selected))
    S = rc["common_gap_set"]["max_k_plus_1"]
    bs = rc["neural_batch_size"]
    gc = rc["gallery"]
    kf = BatchKF(mc["kf"]["bytetrack"])
    neural = {}
    if args.runs:
        from tatrack.motion.neural import NeuralMotion
        for kind in ("lstm", "tlstm"):
            if kind in sel:
                neural[kind] = NeuralMotion.load(Path(args.runs) / sel[kind]["run"] / "best.pt",
                                                 args.device)

    rows, steps, gallery_src = [], {}, {}
    seen = set()
    gid = 0
    for p, lv, seed, cseed, sd, gaps, gs, mask, rec in iterate(dc, sc, rc):
        if (p, lv, cseed, sd.name) in seen or not len(gs.gaps):
            continue
        seen.add((p, lv, cseed, sd.name))
        preds = predict_all(sel, neural, sd, gs, mask, rec, kf, S, bs)
        disp = np.linalg.norm(gs.gt[np.arange(len(gs.k)), gs.k] - np.array(
            [[sd.segments[g.seg].cx[g.t_l - sd.segments[g.seg].frames[0]],
              sd.segments[g.seg].cy[g.t_l - sd.segments[g.seg].frames[0]]] for g in gs.gaps]), axis=1)
        h0 = gs.h[np.arange(len(gs.k)), 0]
        base = pd.DataFrame({
            "pattern": p, "level": lv, "seed": cseed, "seq": sd.name,
            "vehicle": [sd.segments[g.seg].vehicle_id for g in gs.gaps],
            "t_l": [g.t_l for g in gs.gaps], "k": gs.k, "age": gs.age, "linear": gs.linear,
            "disp_h": disp / h0, "gid": np.arange(gid, gid + len(gs.k))})
        gid += len(gs.k)
        is_gallery = (p, lv, cseed) == (gc["pattern"], gc["level"], gc["seed"])
        for name, (pred, handler) in preds.items():
            e = errors(pred, gs)
            df = base.assign(model=name, handler=handler, ade_n=e["ade_n"], fde_n=e["fde_n"],
                             ade_px=e["ade_px"], fde_px=e["fde_px"])
            rows.append(df)
            sn = e["step_n"]
            key = (name, p, lv)
            s_sum, s_cnt = steps.get(key, (np.zeros(S), np.zeros(S)))
            steps[key] = (s_sum + np.nansum(sn, 0), s_cnt + np.isfinite(sn).sum(0))
            if is_gallery:
                gallery_src.setdefault(sd.name, {"sd": sd, "gs": gs, "rec": rec, "preds": {}})
                gallery_src[sd.name]["preds"][name] = pred

    per_gap = pd.concat(rows, ignore_index=True)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_gap.to_csv(out / "rm1_per_gap.csv.gz", index=False)
    srows = []
    for (name, p, lv), (s_sum, s_cnt) in steps.items():
        for i in range(S):
            if s_cnt[i]:
                srows.append({"model": name, "pattern": p, "level": lv, "step": i + 1,
                              "err_n": s_sum[i] / s_cnt[i], "n": int(s_cnt[i])})
    pd.DataFrame(srows).to_csv(out / "rm1_steps.csv", index=False)

    # gallery: pick examples from the gallery condition, crop the image at t_l + k + 1
    g_rows = per_gap[(per_gap.pattern == gc["pattern"]) & (per_gap.level == gc["level"])
                     & (per_gap.seed == gc["seed"]) & (per_gap.model == "kf")].copy()
    gal = []
    if len(g_rows):
        for name, g in pick_gallery(_with_turn(g_rows, gallery_src, gc["turn_lookback_frames"]), gc).items():
            r = g_rows[g_rows.gid == g].iloc[0]
            src = gallery_src[r.seq]
            i = int(np.flatnonzero([(x.t_l == r.t_l and src["sd"].segments[x.seg].vehicle_id == r.vehicle)
                                    for x in src["gs"].gaps])[0])
            gap = src["gs"].gaps[i]
            seg = src["sd"].segments[gap.seg]
            il = int(gap.t_l - seg.frames[0])
            a = max(0, il - gc["history_frames_shown"] + 1)
            b = il + gap.k + 2
            gt = np.stack([seg.cx[a:b], seg.cy[a:b]], 1)
            rec = src["rec"][gap.seg][a:b]
            pr = {m: src["preds"][m][i, :gap.k + 1].tolist() for m in src["preds"]}
            allpts = np.concatenate([gt] + [np.asarray(v) for v in pr.values()])
            img = resolve(dc["paths"]["images_dir"]) / r.seq / f"img{int(gap.t_l + gap.k + 1):05d}.jpg"
            if img.exists():
                b64, box = _crop_jpeg(img, allpts, gc["crop_margin_px"], gc["min_crop_px"], gc["jpeg_quality"])
            else:                          # images not available (e.g. Colab without DETRAC-Images)
                lo = np.nanmin(allpts, 0) - gc["crop_margin_px"]
                b64, box = None, [int(lo[0]), int(lo[1]),
                                  *(int(v) for v in np.maximum(np.nanmax(allpts, 0) + gc["crop_margin_px"] - lo,
                                                               gc["min_crop_px"]))]
            gal.append({"type": name, "seq": r.seq, "vehicle": int(r.vehicle), "t_l": int(gap.t_l),
                        "k": int(gap.k), "gt": gt.tolist(), "received": rec.astype(int).tolist(),
                        "gap_start": int(il - a + 1), "pred": pr, "crop": box, "jpeg": b64,
                        "ade_n": {m: float(per_gap[(per_gap.gid == g) & (per_gap.model == m)].ade_n.iloc[0])
                                  for m in pr}})
    (out / "rm1_gallery.json").write_text(json.dumps(gal))
    runinfo.save(out / "run_final", [args.data, args.sim, args.rm1, args.motion, args.selected])
    print(f"Wrote per-gap ({len(per_gap)} rows), steps, gallery ({len(gal)} examples) to {out}")


def _with_turn(rows: pd.DataFrame, src: dict, lookback: int) -> pd.DataFrame:
    """Heading change (degrees) between GT velocity before and after each gap."""
    turn = []
    for r in rows.itertuples():
        s = src[r.seq]
        i = next(j for j, x in enumerate(s["gs"].gaps)
                 if x.t_l == r.t_l and s["sd"].segments[x.seg].vehicle_id == r.vehicle)
        gap = s["gs"].gaps[i]
        seg = s["sd"].segments[gap.seg]
        il = int(gap.t_l - seg.frames[0])
        e = min(il + gap.k + 1, len(seg) - 1)
        v0 = np.array([seg.cx[il] - seg.cx[max(il - lookback, 0)], seg.cy[il] - seg.cy[max(il - lookback, 0)]])
        v1 = np.array([seg.cx[e] - seg.cx[il], seg.cy[e] - seg.cy[il]])
        n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
        turn.append(0.0 if n0 == 0 or n1 == 0 else
                    float(np.degrees(np.arccos(np.clip(v0 @ v1 / (n0 * n1), -1, 1)))))
    return rows.assign(turn_deg=turn)


if __name__ == "__main__":
    main()
