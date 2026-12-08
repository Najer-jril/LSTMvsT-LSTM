"""Collect per-epoch training histories and run summaries (Phase D) into one small CSV pair.

Usage:
    python -m tatrack.train.collect --runs runs --out reports/phase_d
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tatrack.config import load_config, resolve
from tatrack.rm1.select import RUN_RE


def collect(runs: Path, max_epochs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist, summ = [], []
    for d in sorted(p for p in runs.iterdir() if (p / "history.csv").exists()):
        m = RUN_RE.match(d.name)
        if not m:
            continue
        h = pd.read_csv(d / "history.csv")
        key = {"run": d.name, "kind": m["kind"], "g": m["g"], "H": int(m["H"]), "F": int(m["F"])}
        hist.append(h.assign(**key))
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        best = h.loc[h["val_ade_px"].idxmin()]
        summ.append({**key, "epochs": int(h["epoch"].max()), "best_epoch": int(best["epoch"]),
                     "best_val_ade_px": float(best["val_ade_px"]),
                     "stop": "early_stop" if st.get("early_stopped") else (
                         "max_epochs" if h["epoch"].max() >= max_epochs else "unfinished"),
                     "sec_per_epoch": float(h["sec"].mean()),
                     "train_hours": float(h["sec"].sum() / 3600)})
    return pd.concat(hist, ignore_index=True), pd.DataFrame(summ)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="reports/phase_d")
    ap.add_argument("--motion", default="configs/motion.yaml")
    args = ap.parse_args(argv)
    h, s = collect(resolve(args.runs), load_config(args.motion)["train"]["max_epochs"])
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h.to_csv(out / "training_histories.csv", index=False)
    s.to_csv(out / "training_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
