"""Status of all planned training runs, and a best-ADE summary.

Usage:
    python -m tatrack.train.status --runs <drive>/runs              # progress table
    python -m tatrack.train.status --runs <drive>/runs --summary    # best val ADE per run (+ CSV)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from tatrack.config import load_config
from tatrack.train.launch import LAUNCHER_FILE, planned_runs, read_status


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def collect(root: Path, mc: dict) -> list[dict]:
    lf = root / LAUNCHER_FILE
    running = json.loads(lf.read_text())["running"] if lf.exists() else {}
    rows = []
    for r in planned_runs(mc):
        st = read_status(root / r["name"]) or {}
        if r["name"] in running and _alive(running[r["name"]]):
            state = "running"
        elif st.get("early_stopped"):
            state = "early-stopped"
        elif st.get("finished"):
            state = "max-epochs"
        elif st:
            state = "stopped"          # has progress but no live process: relaunch resumes it
        else:
            state = "pending"
        rows.append({"run": r["name"], "kind": r["kind"] + (f"-{r['g']}" if r["g"] else ""),
                     "H": r["H"], "F": r["F"], "state": state,
                     "epoch": st.get("epoch", 0), "best_val_ade_px": st.get("best_val_ade_px"),
                     "best_epoch": st.get("best_epoch"), "sec_per_epoch": st.get("sec_per_epoch"),
                     "updated": st.get("updated", "")})
    return rows


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--motion", default="configs/motion.yaml")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.runs)
    rows = collect(root, load_config(args.motion))
    if args.summary:
        print("Validation, preliminary result. Best val ADE (px, over F steps) per run.\n")
        print(f"{'model':<10} {'H':>3} {'F':>3} {'best ADE px':>12} {'epoch':>6}  state")
        for r in sorted(rows, key=lambda r: (r["kind"], r["best_val_ade_px"] or float("inf"))):
            print(f"{r['kind']:<10} {r['H']:>3} {r['F']:>3} {_fmt(r['best_val_ade_px']):>12} "
                  f"{_fmt(r['best_epoch']):>6}  {r['state']}")
        with open(root / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {root / 'summary.csv'}")
        return
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print(" ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"{'run':<22} {'state':<14} {'epoch':>5} {'best ADE':>9} {'s/epoch':>8}  updated")
    for r in rows:
        print(f"{r['run']:<22} {r['state']:<14} {r['epoch']:>5} {_fmt(r['best_val_ade_px']):>9} "
              f"{_fmt(r['sec_per_epoch'], 1):>8}  {r['updated']}")


if __name__ == "__main__":
    main()
