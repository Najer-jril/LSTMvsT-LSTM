"""Precompute demo results (video + metrics) so the presentation only plays them back.

Usage:
    python -m tatrack.proto.precompute [--force]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from tatrack.config import resolve
from tatrack.proto.pipeline import Ctx, demo_key, run_demo

_CTX = None


def _one(job):
    global _CTX
    if _CTX is None:
        import torch
        torch.set_num_threads(1)
        _CTX = Ctx()
    s, p, lv, seed, l, r, out = job
    res = run_demo(_CTX, s, p, lv, seed, l, r, out)
    m = res["metrics"]
    return (f"{out.name}: IDSW {m['left']['IDSW']} vs {m['right']['IDSW']}, "
            f"C_hat {m['left']['C_hat']} vs {m['right']['C_hat']} (C {res['C']})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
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
    jobs = [(s, p, lv, seed, l, r, root / demo_key(s, p, lv, seed, l, r)) for s, p, lv, seed, l, r in todo]
    jobs = [j for j in jobs if args.force or not (j[-1] / "result.json").exists()]
    print(f"{len(jobs)} of {len(todo)} to compute, workers={args.workers}", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, line in enumerate(ex.map(_one, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {line}", flush=True)


if __name__ == "__main__":
    main()
