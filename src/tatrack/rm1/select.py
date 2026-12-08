"""Model selection on validation (brief §6): ADE_n, aggregated as
median per sequence -> mean over seeds -> mean over sequences and conditions.

Writes configs/selected.yaml (commit it and copy it to Drive).

Usage:
    python -m tatrack.rm1.select --results reports/phase_e
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

from tatrack.config import load_config, resolve

RUN_RE = re.compile(r"^(?P<kind>lstm|tlstm)(?:_(?P<g>log|inv))?_H(?P<H>\d+)_F(?P<F>\d+)$")


def aggregate(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Score per candidate. Sequence medians with no gap (NaN) are left out of the means."""
    per_seed = df.groupby(["cand", "pattern", "level", "seq"], as_index=False)[metric].mean()
    out = per_seed.groupby("cand")[metric].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": metric, "count": "n_cells"}).sort_values(metric)


def _best(scores: pd.DataFrame, pattern: str, metric: str) -> pd.Series:
    sub = scores[scores["cand"].str.match(pattern)]
    if sub.empty:
        raise ValueError(f"No candidate matches {pattern}")
    return sub.sort_values(metric).iloc[0]


def select(results: Path, sel_cfg: dict, motion_cfg: dict) -> dict:
    metric = sel_cfg["metric"]
    base = pd.read_csv(results / "rm1_baselines.csv")
    scores = aggregate(base, metric)
    cv = _best(scores, r"^cv_w", metric)
    kf = _best(scores, r"^kf_q", metric)
    out = {
        "metric": metric, "split": sel_cfg["split"],
        "cv": {"w": int(cv["cand"][4:]), metric: float(cv[metric])},
        "kf": {"q_scale": float(kf["cand"][4:]), metric: float(kf[metric])},
        "interp_reference": {metric: float(scores.loc[scores.cand == "interp", metric].iloc[0])},
        "notes": [],
    }
    grid = motion_cfg["grid"]
    nf = results / "rm1_neural.csv"
    if nf.exists():
        ns = aggregate(pd.read_csv(nf), metric)
        parsed = ns["cand"].str.extract(RUN_RE)
        ns = pd.concat([ns, parsed], axis=1)
        for kind in ("lstm", "tlstm"):
            sub = ns[ns["kind"] == kind]
            if sub.empty:
                out["notes"].append(f"{kind}: belum ada run yang dievaluasi")
                continue
            b = sub.sort_values(metric).iloc[0]
            entry = {"run": b["cand"], "H": int(b["H"]), "F": int(b["F"]), metric: float(b[metric])}
            if kind == "tlstm":
                entry["g"] = b["g"]
            out[kind] = entry
            expected = len(grid["H"]) * len(grid["F"]) * (
                len(motion_cfg["lstm"]["tlstm_g"]) if kind == "tlstm" else 1)
            if len(sub) < expected:
                missing = expected - len(sub)
                gs = sorted(sub["g"].dropna().unique()) if kind == "tlstm" else []
                out["notes"].append(f"{kind}: seleksi atas {len(sub)}/{expected} run "
                                    f"({missing} belum ada{'; g yang dievaluasi: ' + ','.join(gs) if gs else ''})")
        scores = pd.concat([scores, ns[["cand", metric, "n_cells"]]])
    else:
        out["notes"].append("LSTM/T-LSTM belum dievaluasi (menunggu pelatihan)")
    scores.sort_values(metric).to_csv(results / "selection_scores.csv", index=False)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="reports/phase_e")
    ap.add_argument("--select", default="configs/select.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    ap.add_argument("--out", default="configs/selected.yaml")
    args = ap.parse_args(argv)
    sel = select(resolve(args.results), load_config(args.select), load_config(args.motion))
    header = ("# Selected on VALIDATION only (brief §6). Written by tatrack.rm1.select; do not edit.\n"
              "# Commit this file and copy it to Drive.\n")
    resolve(args.out).write_text(header + yaml.safe_dump(sel, sort_keys=False, allow_unicode=True))
    print(yaml.safe_dump(sel, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
