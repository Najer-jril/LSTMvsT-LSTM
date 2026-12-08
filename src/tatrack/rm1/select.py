"""Model selection on validation (brief §6): ADE_n, aggregated as
median per sequence -> mean over seeds -> mean over sequences and conditions.

Writes configs/selected.yaml (commit it and copy it to Drive).

Usage:
    python -m tatrack.rm1.select --results reports/phase_e
"""
from __future__ import annotations

import argparse
import json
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


def pick_family(sub: pd.DataFrame, metric: str, tie: dict) -> dict:
    """Best run of one family, then the tie rule: H75/F75 wins if within rel_tol of the best."""
    sub = sub.sort_values(metric)
    best = sub.iloc[0]
    ref = sub[(sub["H"].astype(int) == tie["reference"]["H"]) & (sub["F"].astype(int) == tie["reference"]["F"])]
    out = {"best_run": best["cand"], f"best_{metric}": float(best[metric])}
    chosen, applied = best, False
    if len(ref):
        r = ref.iloc[0]                       # sorted: the better g at H75/F75 for T-LSTM
        rel = (float(r[metric]) - float(best[metric])) / float(best[metric])
        out.update({"reference_run": r["cand"], f"reference_{metric}": float(r[metric]), "rel_diff": rel})
        if r["cand"] != best["cand"] and rel < tie["rel_tol"]:
            chosen, applied = r, True
    else:
        out["reference_run"] = None
    out.update({"run": chosen["cand"], "H": int(chosen["H"]), "F": int(chosen["F"]),
                metric: float(chosen[metric]), "tie_rule_applied": applied})
    if isinstance(chosen.get("g"), str):
        out["g"] = chosen["g"]
    return out


def coverage(results: Path, sel_cfg: dict, stats_path: Path) -> dict:
    """Per H: % RM1 val gaps (k+1 <= 75, any age) with age >= H; % GT line crossings with age >= H."""
    out = {}
    hf = results / "rm1_handlers.csv"
    hd = pd.read_csv(hf) if hf.exists() else None
    if hd is not None:
        hd = pd.concat([hd, hd["cand"].str.extract(RUN_RE)], axis=1)
    stats = json.loads(stats_path.read_text())["val"]["count_line_age"] if stats_path.exists() else None
    for H in sel_cfg["coverage_H"]:
        row = {}
        if hd is not None and (hd["H"].astype(int) == H).any():
            first = hd[hd["H"].astype(int) == H]["cand"].iloc[0]       # identical for every run with this H
            d = hd[hd["cand"] == first]
            tot = d[["model", "fallback_H", "fallback_F"]].to_numpy().sum()
            row["gaps_pct"] = float(100.0 * (1 - d["fallback_H"].sum() / tot)) if tot else None
        if stats and str(H) in stats["pct_age_below"]:
            row["crossings_pct"] = float(100.0 - stats["pct_age_below"][str(H)])
        out[H] = row
    return out


def select(results: Path, sel_cfg: dict, motion_cfg: dict,
           stats_path: Path | None = None) -> dict:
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
        for kind in sel_cfg.get("families", ["lstm", "tlstm"]):
            sub = ns[ns["kind"] == kind]
            if sub.empty:
                out["notes"].append(f"{kind}: belum ada run yang dievaluasi")
                continue
            out[kind] = pick_family(sub, metric, sel_cfg["tie_rule"])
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
    if "coverage_H" in sel_cfg:
        out["coverage"] = coverage(results, sel_cfg, stats_path or resolve("reports/phase_a/data_stats.json"))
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
