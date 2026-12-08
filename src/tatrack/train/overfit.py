"""Overfit one fixed batch: the model must drive its training loss close to zero.

Usage:
    python -m tatrack.train.overfit --out reports/phase_c
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.windows import build_windows, sigma_n
from tatrack.motion.augment import sample_keep
from tatrack.motion.nets import build_net, to_tensors
from tatrack.train.data import load_segments, make_batch
from tatrack.train.device import pick_device


def overfit_one(kind, g, H, F, segments, motion_cfg, device) -> dict:
    oc = motion_cfg["overfit_check"]
    rng = np.random.default_rng(oc["seed"])
    torch.manual_seed(oc["seed"])
    sigma = sigma_n(segments, H, motion_cfg["window_stride"])
    win = build_windows(segments, H, F, motion_cfg["window_stride"])
    win = win[rng.choice(len(win), oc["batch_size"], replace=False)]
    keep, _ = sample_keep(len(win), H, motion_cfg["augment"], rng)
    enc, tgt = make_batch(win, keep, H, sigma)
    batch, tgt = to_tensors(enc, device), torch.as_tensor(tgt, device=device)

    net = build_net(kind, motion_cfg, g).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=oc["lr"])
    losses = []
    for _ in range(oc["steps"]):
        loss = torch.mean((net(batch, F) - tgt) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), motion_cfg["train"]["grad_clip"])
        opt.step()
        losses.append(loss.item())
    ratio = losses[-1] / losses[0]
    return {"kind": kind, "g": g, "H": H, "F": F, "initial": losses[0], "final": losses[-1],
            "ratio": ratio, "pass": ratio <= oc["max_final_ratio"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    ap.add_argument("--out", default="reports/phase_c")
    args = ap.parse_args(argv)
    data_cfg, mc = load_config(args.data), load_config(args.motion)
    device = pick_device(mc["train"]["device"])
    segs = load_segments(data_cfg, "train")
    oc = mc["overfit_check"]
    variants = [("lstm", None)] + [("tlstm", g) for g in mc["lstm"]["tlstm_g"]]
    rows = [overfit_one(k, g, H, F, segs, mc, device)
            for k, g in variants for H in oc["H"] for F in oc["F"]]
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overfit.json").write_text(json.dumps(rows, indent=2))
    lines = ["# Overfit satu batch", "",
             f"Batch {oc['batch_size']} jendela latih (augmentasi tetap), {oc['steps']} langkah Adam "
             f"lr {oc['lr']}, perangkat {device}. Lulus kalau loss akhir ≤ {oc['max_final_ratio']} × loss awal.", "",
             "| Model | H | F | MSE awal | MSE akhir | Rasio | Lulus |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        name = r["kind"] + (f"-{r['g']}" if r["g"] else "")
        lines.append(f"| {name} | {r['H']} | {r['F']} | {r['initial']:.4f} | {r['final']:.6f} | "
                     f"{r['ratio']:.5f} | {'ya' if r['pass'] else '**TIDAK**'} |")
    (out / "overfit.md").write_text("\n".join(lines) + "\n")
    runinfo.save(out, [args.data, args.motion])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
