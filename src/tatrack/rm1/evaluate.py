"""RM1 gap evaluation on validation (brief §6).

Stage "baselines": CV (w grid), KF (q grid) and linear interpolation.
Stage "neural":    every trained LSTM / T-LSTM run (best.pt), as deployed: gaps with
                   k + 1 > F go to the KF fallback with the selected q.

Usage:
    python -m tatrack.rm1.evaluate --stage baselines --out reports/phase_e
    python -m tatrack.rm1.evaluate --stage neural --runs <runs_dir> --out reports/phase_e
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.frames import clipped_range
from tatrack.data.split import sequences, xml_path
from tatrack.data.xml_reader import Segment, read_sequence
from tatrack.motion.base import History
from tatrack.motion.cv import ls_velocity
from tatrack.motion.kf import BatchKF, extrapolate
from tatrack.rm1.gaps import Gap, in_common_set, received, sequence_gaps
from tatrack.sim.mask import make_mask

HANDLERS = ("model", "fallback_H", "fallback_F")


@dataclass
class SeqData:
    name: str
    segments: list[Segment]
    first: int
    T: int


@dataclass
class GapSet:
    """Gaps of one (sequence, mask) with GT targets padded to max_k_plus_1 steps."""
    gaps: list[Gap]
    k: np.ndarray        # (G,)
    age: np.ndarray
    linear: np.ndarray   # (G,) float: 1 linear, 0 turn, nan unknown
    gt: np.ndarray       # (G, S, 2) GT positions at t_l + 1 .. t_l + S (nan past k + 1)
    h: np.ndarray        # (G, S) GT box height


def load_split(data_cfg: dict, split: str) -> list[SeqData]:
    if split == "test":
        raise PermissionError("RM1 selection never reads the test split")
    ig = data_cfg["ignored_region"]
    out = []
    for name in sequences(data_cfg, split):
        seq = read_sequence(xml_path(data_cfg, name), flag_rule=ig["flag_rule"],
                            drop_flagged=ig["drop_flagged"])
        a, b = clipped_range(seq, data_cfg["frame_coverage"])
        out.append(SeqData(name, seq.segments, a, b - a + 1))
    return out


def conditions(sim_cfg: dict):
    """(pattern, level, seed, compute_seed): uniform masks are seed-independent."""
    for p in sim_cfg["patterns"]:
        for lv in sim_cfg["levels"]:
            for s in sim_cfg["seeds"]:
                yield p, lv, s, (sim_cfg["seeds"][0] if p == "uniform" else s)


def build_gapset(sd: SeqData, gaps: list[Gap], S: int) -> GapSet:
    G = len(gaps)
    gt = np.full((G, S, 2), np.nan)
    h = np.full((G, S), np.nan)
    for i, g in enumerate(gaps):
        seg = sd.segments[g.seg]
        il = int(g.t_l - seg.frames[0])
        n = g.k + 1
        gt[i, :n, 0] = seg.cx[il + 1:il + 1 + n]
        gt[i, :n, 1] = seg.cy[il + 1:il + 1 + n]
        h[i, :n] = seg.h[il + 1:il + 1 + n]
    lin = np.array([np.nan if g.linear is None else float(g.linear) for g in gaps])
    return GapSet(gaps, np.array([g.k for g in gaps]), np.array([g.age for g in gaps]), lin, gt, h)


def errors(pred: np.ndarray, gs: GapSet) -> dict[str, np.ndarray]:
    """Per-gap ADE/FDE (normalized by GT height, and in pixels); per-step normalized error."""
    e = np.linalg.norm(pred - gs.gt, axis=-1)           # (G, S), nan past k + 1
    en = e / gs.h
    G = len(gs.k)
    idx = np.arange(G)
    S = e.shape[1]
    inside = np.arange(S)[None, :] < gs.k[:, None]      # steps 1 .. k
    ade_n = np.where(inside, en, 0).sum(1) / gs.k
    ade_px = np.where(inside, e, 0).sum(1) / gs.k
    return {"ade_n": ade_n, "fde_n": en[idx, gs.k], "ade_px": ade_px, "fde_px": e[idx, gs.k],
            "step_n": en}


# ---- predictors ---------------------------------------------------------------------

def observed_history(sd: SeqData, g: Gap, rec_cache: dict) -> History:
    seg = sd.segments[g.seg]
    rec = rec_cache[g.seg]
    il = int(g.t_l - seg.frames[0])
    sel = np.flatnonzero(rec[:il + 1])
    return History(seg.frames[sel], np.stack([seg.cx[sel], seg.cy[sel]], 1),
                   np.stack([seg.w[sel], seg.h[sel]], 1))


def predict_cv(hists: list[History], w: int, S: int) -> np.ndarray:
    s = np.arange(1, S + 1, dtype=float)[:, None]
    return np.stack([h.xy[-1] + s * ls_velocity(h.t, h.xy, w) for h in hists])


def predict_interp(sd: SeqData, gs: GapSet, S: int) -> np.ndarray:
    out = np.full((len(gs.gaps), S, 2), np.nan)
    for i, g in enumerate(gs.gaps):
        seg = sd.segments[g.seg]
        il = int(g.t_l - seg.frames[0])
        p0 = np.array([seg.cx[il], seg.cy[il]])
        p1 = np.array([seg.cx[il + g.k + 1], seg.cy[il + g.k + 1]])
        a = np.arange(1, g.k + 2)[:, None] / (g.k + 1)
        out[i, :g.k + 1] = p0 + a * (p1 - p0)
    return out


def kf_posteriors(sd: SeqData, mask: np.ndarray, qs: list[float], kf: BatchKF) -> np.ndarray:
    """Posterior mean (n_seg * n_q, T, 8) of every segment for every q over the sequence grid."""
    nS, nQ = len(sd.segments), len(qs)
    z = np.zeros((nS, sd.T, 4))
    obs = np.zeros((nS, sd.T), dtype=bool)
    for i, seg in enumerate(sd.segments):
        col = seg.frames - sd.first
        rec = received(seg, mask, sd.first)
        z[i, col] = kf.measurement(np.stack([seg.cx, seg.cy], 1), np.stack([seg.w, seg.h], 1))
        obs[i, col] = rec
    z = np.repeat(z, nQ, axis=0)
    obs = np.repeat(obs, nQ, axis=0)
    q = np.tile(np.asarray(qs, dtype=float), nS)
    return kf.filter_grid(z, obs, q)


def predict_kf(post: np.ndarray, sd: SeqData, gs: GapSet, qi: int, nQ: int, S: int) -> np.ndarray:
    rows = np.array([g.seg * nQ + qi for g in gs.gaps])
    cols = np.array([g.t_l - sd.first for g in gs.gaps])
    return extrapolate(post[rows, cols], S)


# ---- aggregation ----------------------------------------------------------------------

def k_bin_labels(k: np.ndarray, bins: list) -> np.ndarray:
    out = np.empty(len(k), dtype=object)
    for lo, hi in bins:
        sel = (k >= lo) if hi is None else ((k >= lo) & (k <= hi))
        out[sel] = f"{lo}-{hi}" if hi is not None else f">{lo - 1}"
    return out


def summarize(err: dict, gs: GapSet, kbins: list, key: dict, handler: np.ndarray | None) -> dict:
    row = dict(key)
    row["n"] = int(len(gs.k))
    for m in ("ade_n", "fde_n", "ade_px", "fde_px"):
        row[m] = float(np.median(err[m])) if len(gs.k) else np.nan
    for lab, val in (("linear", 1.0), ("turn", 0.0)):
        sel = gs.linear == val
        row[f"n_{lab}"] = int(sel.sum())
        row[f"ade_n_{lab}"] = float(np.median(err["ade_n"][sel])) if sel.any() else np.nan
    kb = k_bin_labels(gs.k, kbins)
    for lo, hi in kbins:
        b = f"{lo}-{hi}" if hi is not None else f">{lo - 1}"
        sel = kb == b
        row[f"n_k{b}"] = int(sel.sum())
        row[f"ade_n_k{b}"] = float(np.median(err["ade_n"][sel])) if sel.any() else np.nan
    if handler is not None:
        for hd in HANDLERS:
            row[f"n_{hd}"] = int((handler == hd).sum())
    return row


def handler_counts(gaps: list[Gap], H: int, F: int, max_k1: int) -> dict[str, int]:
    """Who handles each gap (all gaps with k + 1 <= max_k1, any age), as deployed."""
    c = dict.fromkeys(HANDLERS, 0)
    for g in gaps:
        if g.k + 1 > max_k1:
            continue
        if g.age < H:
            c["fallback_H"] += 1
        elif g.k + 1 > F:
            c["fallback_F"] += 1
        else:
            c["model"] += 1
    return c


# ---- stages ---------------------------------------------------------------------------

def iterate(data_cfg, sim_cfg, rm1_cfg):
    """Yield (pattern, level, seed, SeqData, all gaps, common GapSet, mask, rec_cache)."""
    S = rm1_cfg["common_gap_set"]["max_k_plus_1"]
    tol = rm1_cfg["linear_label"]["accel_zero_tol_px"]
    seqs = load_split(data_cfg, rm1_cfg["split"])
    for p, lv, seed, cseed in conditions(sim_cfg):
        for sd in seqs:
            mask = make_mask(sim_cfg, sd.name, sd.T, p, lv, cseed)
            gaps = sequence_gaps(sd.segments, mask, sd.first, tol)
            common = [g for g in gaps if in_common_set(g, rm1_cfg)]
            rec = {i: received(s, mask, sd.first) for i, s in enumerate(sd.segments)}
            yield p, lv, seed, cseed, sd, gaps, build_gapset(sd, common, S), mask, rec


def run_baselines(data_cfg, sim_cfg, rm1_cfg, motion_cfg) -> pd.DataFrame:
    S = rm1_cfg["common_gap_set"]["max_k_plus_1"]
    kbins = rm1_cfg["k_bins"]
    ws, qs = motion_cfg["cv"]["w_grid"], motion_cfg["kf"]["q_scale_grid"]
    kf = BatchKF(motion_cfg["kf"]["bytetrack"])
    rows, cache = [], {}
    for p, lv, seed, cseed, sd, gaps, gs, mask, rec in iterate(data_cfg, sim_cfg, rm1_cfg):
        ck = (p, lv, cseed, sd.name)
        if ck not in cache:                 # uniform: identical for every seed
            out = []
            if len(gs.gaps):
                hists = [observed_history(sd, g, rec) for g in gs.gaps]
                cands = {f"cv_w{w}": predict_cv(hists, w, S) for w in ws}
                post = kf_posteriors(sd, mask, qs, kf)
                for qi, q in enumerate(qs):
                    cands[f"kf_q{q:g}"] = predict_kf(post, sd, gs, qi, len(qs), S)
                cands["interp"] = predict_interp(sd, gs, S)
                for name, pred in cands.items():
                    out.append(summarize(errors(pred, gs), gs, kbins, {"cand": name}, None))
            cache[ck] = out
        for r in cache[ck]:
            rows.append({"pattern": p, "level": lv, "seed": seed, "seq": sd.name, **r})
    return pd.DataFrame(rows)


def find_runs(runs_dir: Path) -> list[Path]:
    return sorted(p.parent for p in runs_dir.glob("*/best.pt"))


def run_neural(data_cfg, sim_cfg, rm1_cfg, motion_cfg, runs_dir: Path, kf_q: float,
               device: str, skip: set[str] = frozenset()) -> tuple[pd.DataFrame, pd.DataFrame]:
    from tatrack.motion.neural import NeuralMotion
    S = rm1_cfg["common_gap_set"]["max_k_plus_1"]
    kbins = rm1_cfg["k_bins"]
    bs = rm1_cfg["neural_batch_size"]
    kf = BatchKF(motion_cfg["kf"]["bytetrack"])
    models = {p.name: NeuralMotion.load(p / "best.pt", device) for p in find_runs(runs_dir)
              if p.name not in skip}
    if not models:
        return pd.DataFrame(), pd.DataFrame()
    rows, hrows, cache = [], [], {}
    for p, lv, seed, cseed, sd, gaps, gs, mask, rec in iterate(data_cfg, sim_cfg, rm1_cfg):
        ck = (p, lv, cseed, sd.name)
        if ck not in cache:
            out, hout = [], []
            hists = [observed_history(sd, g, rec) for g in gs.gaps]
            fb = None
            if len(gs.gaps):
                post = kf_posteriors(sd, mask, [kf_q], kf)
                fb = predict_kf(post, sd, gs, 0, 1, S)
            for name, m in models.items():
                hout.append({"cand": name, **handler_counts(gaps, m.H, m.F, S)})
                if not len(gs.gaps):
                    continue
                use = (gs.k + 1) <= m.F                     # age >= 75 >= H in the common set
                pred = fb.copy()
                idx = np.flatnonzero(use)
                for a in range(0, len(idx), bs):
                    j = idx[a:a + bs]
                    pred[j, :m.F] = m.predict_batch([hists[i] for i in j], m.F)
                    pred[j, m.F:] = np.nan
                handler = np.where(use, "model", "fallback_F")
                out.append(summarize(errors(pred, gs), gs, kbins, {"cand": name}, handler))
            cache[ck] = (out, hout)
        out, hout = cache[ck]
        key = {"pattern": p, "level": lv, "seed": seed, "seq": sd.name}
        rows += [{**key, **r} for r in out]
        hrows += [{**key, **r} for r in hout]
    return pd.DataFrame(rows), pd.DataFrame(hrows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stage", choices=["baselines", "neural"], required=True)
    ap.add_argument("--runs", help="Training runs folder (neural stage)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="reports/phase_e")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--sim", default="configs/sim.yaml")
    ap.add_argument("--rm1", default="configs/rm1.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    ap.add_argument("--selected", default="configs/selected.yaml")
    ap.add_argument("--incremental", action="store_true",
                    help="Neural stage: reuse rows of runs whose best.pt hash and KF q are unchanged")
    args = ap.parse_args(argv)
    dc, sc, rc, mc = (load_config(p) for p in (args.data, args.sim, args.rm1, args.motion))
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = [args.data, args.sim, args.rm1, args.motion]
    if args.stage == "baselines":
        df = run_baselines(dc, sc, rc, mc)
        df.to_csv(out / "rm1_baselines.csv", index=False)
        runinfo.save(out / "run_baselines", cfgs)
        print(f"Wrote {out / 'rm1_baselines.csv'} ({len(df)} rows)")
    else:
        if not args.runs:
            ap.error("--runs is required for the neural stage")
        sel = load_config(args.selected)
        q = sel["kf"]["q_scale"]
        from tatrack.data.split import sha256_file
        runs = {p.name: sha256_file(p / "best.pt") for p in find_runs(Path(args.runs))}
        if not runs:
            ap.error(f"No */best.pt under {args.runs}")
        man_p = out / "run_neural" / "models.json"
        old = json.loads(man_p.read_text()) if args.incremental and man_p.exists() else {}
        same_q = old.get("_kf_q_scale") == q
        skip = {n for n, h in runs.items() if same_q and old.get(n) == h} if args.incremental else set()
        print(f"evaluating {len(runs) - len(skip)} runs, reusing {len(skip)}", flush=True)
        df, hd = run_neural(dc, sc, rc, mc, Path(args.runs), q, args.device, skip)
        if skip:
            keep = lambda d: d[d["cand"].isin(skip)]
            df = pd.concat([keep(pd.read_csv(out / "rm1_neural.csv")), df], ignore_index=True)
            hd = pd.concat([keep(pd.read_csv(out / "rm1_handlers.csv")), hd], ignore_index=True)
        df.to_csv(out / "rm1_neural.csv", index=False)
        hd.to_csv(out / "rm1_handlers.csv", index=False)
        runinfo.save(out / "run_neural", cfgs + [args.selected])
        (out / "run_neural" / "fallback.json").write_text(json.dumps({"kf_q_scale": q}))
        man_p.write_text(json.dumps({"_kf_q_scale": q, **runs}, indent=1))   # best.pt hash per evaluated run
        print(f"Wrote {out / 'rm1_neural.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
