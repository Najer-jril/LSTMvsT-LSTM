"""Precompute demo results (video + metrics) so the presentation only plays them back.

Usage:
    python -m tatrack.proto.precompute [--force]
"""
from __future__ import annotations

import argparse

from tatrack.config import resolve
from tatrack.proto.pipeline import Ctx, demo_key, run_demo


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ctx = Ctx()
    pc = ctx.cfg["prototype"]
    pre = pc["demo"]["precompute"]
    avail = ctx.available()
    root = resolve(pc["data_dir"]) / "demo"
    todo = [(s, p, lv, seed, l, r) for s in pre["sequences"] for p, lv, seed in pre["conditions"]
            for l, r in pre["pairs"] if l in avail and r in avail]
    skipped = [pr for pr in pre["pairs"] if not (pr[0] in avail and pr[1] in avail)]
    if skipped:
        print(f"skipped pairs (model not available): {skipped}")
    for i, (s, p, lv, seed, l, r) in enumerate(todo):
        key = demo_key(s, p, lv, seed, l, r)
        if (root / key / "result.json").exists() and not args.force:
            continue
        res = run_demo(ctx, s, p, lv, seed, l, r, root / key)
        m = res["metrics"]
        print(f"[{i + 1}/{len(todo)}] {key}: IDSW {m['left']['IDSW']} vs {m['right']['IDSW']}, "
              f"C_hat {m['left']['C_hat']} vs {m['right']['C_hat']} (C {res['C']})", flush=True)


if __name__ == "__main__":
    main()
