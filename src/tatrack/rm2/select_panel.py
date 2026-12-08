"""Pick the prototype right-panel model from RM2 (rule fixed in configs/select.yaml prototype_panel).

Usage:
    python -m tatrack.rm2.select_panel --results reports/phase_f
"""
from __future__ import annotations

import argparse

import pandas as pd
import yaml

from tatrack.config import load_config, resolve


def panel_scores(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    excl = {tuple(c) for c in rule["exclude_conditions"]}
    df = df[df["config"].isin(rule["candidates"])]
    df = df[[(p, lv) not in excl for p, lv in zip(df["pattern"], df["level"])]]
    per_seq = df.groupby(["config", "pattern", "level", "seq"], as_index=False)[[rule["metric"], rule["tie_break"]]].mean()
    per_cond = per_seq.groupby(["config", "pattern", "level"]).agg(
        m=(rule["metric"], "mean"), t=(rule["tie_break"], "sum")).reset_index()
    out = per_cond.groupby("config").agg(metric=("m", "mean"), tie=("t", "sum"), n_conditions=("m", "size"))
    return out.reset_index()


def choose(scores: pd.DataFrame, rule: dict) -> dict:
    s = scores.sort_values("metric", ascending=False).reset_index(drop=True)
    best = s.iloc[0]
    tie = len(s) > 1 and (best["metric"] - s.iloc[1]["metric"]) < rule["tie_idf1"]
    if tie:
        best = s.sort_values("tie").iloc[0]
    return {"config": str(best["config"]), "tie_break_applied": bool(tie),
            rule["metric"]: {r.config: float(r.metric) for r in s.itertuples()},
            f"{rule['tie_break']}_total": {r.config: float(r.tie) for r in s.itertuples()},
            "n_conditions": int(s["n_conditions"].min())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="reports/phase_f")
    ap.add_argument("--select", default="configs/select.yaml")
    ap.add_argument("--selected", default="configs/selected.yaml")
    args = ap.parse_args(argv)
    rule = load_config(args.select)["prototype_panel"]
    df = pd.read_csv(resolve(args.results) / "rm2_results.csv")
    missing = [c for c in rule["candidates"] if c not in set(df["config"])]
    if missing:
        raise SystemExit(f"RM2 results missing for {missing}")
    res = choose(panel_scores(df, rule), rule)
    p = resolve(args.selected)
    text = p.read_text()
    head = "".join(l for l in text.splitlines(True) if l.startswith("#"))
    sel = yaml.safe_load(text)
    sel["prototype_panel"] = res
    p.write_text(head + yaml.safe_dump(sel, sort_keys=False, allow_unicode=True))
    print(yaml.safe_dump({"prototype_panel": res}, sort_keys=False))


if __name__ == "__main__":
    main()
