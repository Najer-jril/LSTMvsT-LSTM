"""RM1 report: one self-contained interactive HTML file (charts 1-7, brief §6.1).

Usage:
    python -m tatrack.rm1.report --results reports/phase_e --out reports/phase_e/rm1_report.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack.config import REPO_ROOT, load_config, resolve
from tatrack.rm1.evaluate import k_bin_labels
from tatrack.rm1.select import RUN_RE

TEMPLATE = Path(__file__).resolve().parents[1] / "viz" / "rm1_report.html"


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def seq_values(df: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    """Median per (by, seed, seq) -> mean over seeds -> one value per (by, seq)."""
    med = df.groupby(by + ["seed", "seq"], as_index=False)[metric].median()
    return med.groupby(by + ["seq"], as_index=False)[metric].mean()


def scoreboard(pg: pd.DataFrame, q: list[float]) -> list[dict]:
    out = []
    for metric in ("ade_n", "fde_n"):
        sv = seq_values(pg, ["model", "pattern", "level"], metric)
        g = sv.groupby(["model", "pattern", "level"])[metric]
        agg = pd.DataFrame({"mean": g.mean(), "lo": g.quantile(q[0]), "hi": g.quantile(q[1]),
                            "n_seq": g.count()}).reset_index()
        for r in agg.itertuples():
            out.append({"metric": metric, "model": r.model, "pattern": r.pattern, "level": r.level,
                        "mean": _f(r.mean), "lo": _f(r.lo), "hi": _f(r.hi), "n_seq": int(r.n_seq)})
    return out


def by_group(pg: pd.DataFrame, col: str) -> list[dict]:
    sv = seq_values(pg, ["model", "pattern", "level", col], "ade_n")
    val = sv.groupby(["model", "pattern", "level", col])["ade_n"].mean()
    n = pg.groupby(["model", "pattern", "level", col]).size()
    return [{"model": m, "pattern": p, "level": lv, "group": str(gr), "ade_n": _f(v),
             "n": int(n.get((m, p, lv, gr), 0))} for (m, p, lv, gr), v in val.items()]


def heatmap(neural: pd.DataFrame) -> list[dict]:
    sv = seq_values(neural.rename(columns={"cand": "run"}), ["run", "pattern", "level"], "ade_n")
    cond = sv.groupby(["run", "pattern", "level"])["ade_n"].mean().reset_index()
    out = []
    for r in cond.itertuples():
        m = RUN_RE.match(r.run)
        out.append({"run": r.run, "kind": m["kind"], "g": m["g"], "H": int(m["H"]), "F": int(m["F"]),
                    "pattern": r.pattern, "level": r.level, "ade_n": _f(r.ade_n)})
    return out


def hf_compare(neural: pd.DataFrame) -> list[dict]:
    """Per (H, F): mean ADE_n per variant (seed mean per pattern/level/seq, then mean, as select.py),
    relative difference vs LSTM and paired win rate over the pattern x level x seq cells."""
    cell = neural.groupby(["cand", "pattern", "level", "seq"])["ade_n"].mean().unstack("cand")
    out = []
    for c in cell.columns:
        m = RUN_RE.match(c)
        if not m or m["kind"] != "lstm":
            continue
        H, F = int(m["H"]), int(m["F"])
        L = cell[c].dropna()
        row = {"H": H, "F": F, "n_cells": int(len(L)), "lstm": _f(L.mean())}
        for g in ("log", "inv"):
            t = f"tlstm_{g}_H{H}_F{F}"
            if t not in cell:
                continue
            pair = pd.concat([L, cell[t]], axis=1, join="inner").dropna()
            row[g] = _f(pair[t].mean())
            row[f"{g}_rel"] = _f(pair[t].mean() / pair[c].mean() - 1)
            row[f"{g}_win"] = _f((pair[t] < pair[c]).mean())
        out.append(row)
    return sorted(out, key=lambda r: (r["H"], r["F"]))


def handlers(hd: pd.DataFrame) -> list[dict]:
    s = hd.groupby(["cand", "pattern", "level"])[["model", "fallback_H", "fallback_F"]].sum().reset_index()
    return [{"run": r.cand, "pattern": r.pattern, "level": r.level, "model": int(r.model),
             "fallback_H": int(r.fallback_H), "fallback_F": int(r.fallback_F)} for r in s.itertuples()]


def build(results: Path, rm1_cfg: dict, sim_cfg: dict, viz: dict, selected: dict) -> dict:
    pg = pd.read_csv(results / "rm1_per_gap.csv.gz")
    pg["kbin"] = k_bin_labels(pg["k"].to_numpy(), rm1_cfg["k_bins"])
    pg["lab"] = np.where(pg["linear"] == 1, "linear", np.where(pg["linear"] == 0, "turn", "na"))
    data = {
        "label": rm1_cfg["report"]["label"],
        "min_step_gaps": rm1_cfg["report"]["min_step_gaps"],
        "patterns": sim_cfg["patterns"], "levels": list(sim_cfg["levels"]),
        "kbins": [f"{lo}-{hi}" if hi is not None else f">{lo - 1}" for lo, hi in rm1_cfg["k_bins"]],
        "viz": viz, "selected": selected,
        "models_present": sorted(pg["model"].unique().tolist()),
        "scoreboard": scoreboard(pg, rm1_cfg["report"]["interval_quantiles"]),
        "kbin": by_group(pg, "kbin"),
        "linear": by_group(pg[pg["lab"] != "na"], "lab"),
        "steps": pd.read_csv(results / "rm1_steps.csv").to_dict("records"),
        "gallery": json.loads((results / "rm1_gallery.json").read_text()),
        "heatmap": [], "handlers": [], "hf": [],
    }
    if (results / "rm1_neural.csv").exists():
        nd = pd.read_csv(results / "rm1_neural.csv")
        data["heatmap"] = heatmap(nd)
        data["hf"] = hf_compare(nd)
    if (results / "rm1_handlers.csv").exists():
        data["handlers"] = handlers(pd.read_csv(results / "rm1_handlers.csv"))
    data["training"], data["training_summary"] = [], []
    tdir = results.parent / "phase_d"
    if (tdir / "training_histories.csv").exists():
        th = pd.read_csv(tdir / "training_histories.csv")
        data["training"] = json.loads(th[["run", "kind", "g", "H", "F", "epoch", "val_ade_px"]].to_json(orient="records"))
        data["training_summary"] = json.loads(pd.read_csv(tdir / "training_summary.csv").to_json(orient="records"))
    return data


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="reports/phase_e")
    ap.add_argument("--out", default="reports/phase_e/rm1_report.html")
    ap.add_argument("--rm1", default="configs/rm1.yaml")
    ap.add_argument("--sim", default="configs/sim.yaml")
    ap.add_argument("--viz", default="configs/viz.yaml")
    ap.add_argument("--selected", default="configs/selected.yaml")
    args = ap.parse_args(argv)
    data = build(resolve(args.results), load_config(args.rm1), load_config(args.sim),
                 load_config(args.viz), load_config(args.selected))
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, allow_nan=False).replace("</", "<\\/"))
    out = resolve(args.out)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
