"""Speed test: a few epochs per model variant, prints seconds per epoch.

Usage:
    python -m tatrack.train.speed --out /content/speed_test
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tatrack.config import load_config
from tatrack.train.device import pick_device
from tatrack.train.launch import parse_variant
from tatrack.train.loop import run_name, train


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="Scratch folder (deleted and rewritten)")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    args = ap.parse_args(argv)
    mc, dc = load_config(args.motion), load_config(args.data)
    sc = mc["speed_test"]
    print(f"device: {pick_device(mc['train']['device'])}", flush=True)
    rows = []
    for v in sc["variants"]:
        kind, g = parse_variant(v)
        out = Path(args.out) / run_name(kind, g, sc["H"], sc["F"])
        shutil.rmtree(out, ignore_errors=True)
        st = train(kind, g, sc["H"], sc["F"], out, resume=False, data_cfg=dc, motion_cfg=mc,
                   config_paths=[args.data, args.motion], max_epochs=sc["epochs"])
        rows.append((v, [h["sec"] for h in st["history"]]))
    print(f"\nH{sc['H']}/F{sc['F']}, {sc['epochs']} epochs, batch {mc['train']['batch_size']}")
    print(f"{'variant':<10} " + " ".join(f"{'ep' + str(i + 1) + ' s':>8}" for i in range(sc["epochs"]))
          + f" {'est. 100 ep (h)':>16}")
    for v, secs in rows:
        est = secs[-1] * mc["train"]["max_epochs"] / 3600
        print(f"{v:<10} " + " ".join(f"{s:>8.1f}" for s in secs) + f" {est:>16.2f}")


if __name__ == "__main__":
    main()
