"""RM2 report: one self-contained interactive HTML file (brief §7.1).

Main result (proposal §3.3.6 / §3.5.2: fill positions count) next to the sensitivity
analysis "deferred count" (TD-005 audit: fill-triggered counts of never re-associated
tracks dropped). The sensitivity variant is not part of the statistical tests.

Usage:
    python -m tatrack.rm2.report --results reports/phase_f --out reports/phase_f/rm2_report.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tatrack.config import load_config, resolve
from tatrack.rm2.metrics import add_deferred

TEMPLATE = Path(__file__).resolve().parents[1] / "viz" / "rm2_report.html"
SUM_COLS = ["IDSW", "Frag", "dC", "dC_deferred", "C", "C_hat", "C_hat_deferred",
            "n_count_obs", "n_count_fill_reconnected", "n_count_fill_never_reconnected",
            "pred_model", "pred_fallback_H", "pred_fallback_F", "pred_kf"]
MEAN_COLS = ["IDF1", "MOTA", "E_pct", "E_pct_deferred"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per sequence, then sum (counts, switches) or mean (rates) over sequences."""
    df = add_deferred(df.copy())
    for c in ("pred_model", "pred_fallback_H", "pred_fallback_F", "pred_kf"):
        df[c] = df[c].fillna(0) if c in df else 0
    per_seq = df.groupby(["config", "pattern", "level", "seq"], as_index=False)[SUM_COLS + MEAN_COLS].mean()
    g = per_seq.groupby(["config", "pattern", "level"])
    out = pd.concat([g[SUM_COLS].sum(), g[MEAN_COLS].mean(), g.size().rename("n_seq")], axis=1).reset_index()
    tot = out[["pred_model", "pred_fallback_H", "pred_fallback_F"]].sum(axis=1)
    for c in ("model", "fallback_H", "fallback_F"):
        out[f"pct_{c}"] = (100.0 * out[f"pred_{c}"] / tot).where(tot > 0)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="reports/phase_f")
    ap.add_argument("--out", default="reports/phase_f/rm2_report.html")
    ap.add_argument("--viz", default="configs/viz.yaml")
    ap.add_argument("--sim", default="configs/sim.yaml")
    ap.add_argument("--rm1", default="configs/rm1.yaml")
    ap.add_argument("--selected", default="configs/selected.yaml")
    args = ap.parse_args(argv)
    res = resolve(args.results)
    raw = pd.read_csv(res / "rm2_results.csv")
    agg = aggregate(raw)
    sim = load_config(args.sim)
    data = {"label": load_config(args.rm1)["report"]["label"], "viz": load_config(args.viz),
            "selected": load_config(args.selected),
            "conds": [["none", "none"]] + [[p, lv] for p in sim["patterns"] for lv in sim["levels"]],
            "configs_present": sorted(agg["config"].unique().tolist()),
            "seqs": sorted(raw["seq"].unique().tolist()),
            "rows": json.loads(agg.to_json(orient="records"))}
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data).replace("</", "<\\/"))
    out = resolve(args.out)
    out.write_text(html, encoding="utf-8")
    agg.to_csv(res / "rm2_summary.csv", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
