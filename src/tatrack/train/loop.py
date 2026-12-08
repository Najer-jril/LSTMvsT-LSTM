"""Train one LSTM / T-LSTM run.

Usage:
    python -m tatrack.train.loop --kind lstm --H 25 --F 25 --out runs/lstm_H25_F25 [--resume]
    python -m tatrack.train.loop --kind tlstm --g log --H 75 --F 75 --out <drive>/tlstm_log_H75_F75

Checkpoints last.pt and best.pt are written every epoch (--resume continues from last.pt).
Early stopping and best.pt use validation ADE in pixels over F steps (Table 3.8).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from tatrack import runinfo
from tatrack.config import load_config
from tatrack.motion.augment import sample_keep
from tatrack.motion.nets import build_net, to_tensors
from tatrack.train.data import WindowData, make_batch
from tatrack.train.device import pick_device


def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, epoch]))


def run_name(kind: str, g: str | None, H: int, F: int) -> str:
    return f"{kind}{'_' + g if g else ''}_H{H}_F{F}"


def _save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def evaluate(net, windows, keep, H, F, sigma, bs, device) -> dict[str, float]:
    """Validation MSE (normalized) and ADE in pixels over F steps (denormalized)."""
    net.eval()
    mse_sum, ade_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for a in range(0, len(windows), bs):
            enc, tgt = make_batch(windows[a:a + bs], keep[a:a + bs], H, sigma)
            pred = net(to_tensors(enc, device), F)
            diff = pred - torch.as_tensor(tgt, device=device)
            mse_sum += torch.mean(diff ** 2, dim=(1, 2)).sum().item()
            ade_sum += (torch.linalg.norm(diff, dim=-1).mean(dim=1) * sigma).sum().item()
            n += len(tgt)
    n = max(n, 1)
    return {"val_mse": mse_sum / n, "val_ade_px": ade_sum / n}


def early_stop_step(state: dict, val_ade: float, epoch: int, patience: int) -> bool:
    """Update best/patience on validation ADE. Returns True if this epoch is the new best."""
    improved = val_ade < state["best_val_ade"]
    if improved:
        state["best_val_ade"], state["best_epoch"], state["bad_epochs"] = val_ade, epoch, 0
    else:
        state["bad_epochs"] += 1
    if state["bad_epochs"] >= patience:
        state["finished"] = True
    return improved


HISTORY_FIELDS = ["epoch", "train_mse", "val_mse", "val_ade_px", "sec"]


def train(kind: str, g: str | None, H: int, F: int, out: Path, *, resume: bool,
          data_cfg: dict, motion_cfg: dict, config_paths: list[str],
          max_epochs: int | None = None, limit: int | None = None) -> dict:
    tc, ac = motion_cfg["train"], motion_cfg["augment"]
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(tc["device"])
    torch.manual_seed(tc["seed"])

    data = WindowData(data_cfg, motion_cfg, H, F)
    tr, va = data.train, data.val
    if limit:
        tr, va = tr[:limit], va[:limit]
    val_keep, _ = sample_keep(len(va), H, ac, np.random.default_rng(tc["val_mask_seed"]))

    net = build_net(kind, motion_cfg, g).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=tc["lr"])
    meta = {"kind": kind, "g": g, "H": H, "F": F, "sigma": data.sigma,
            "hidden": motion_cfg["lstm"]["hidden"], "layers": motion_cfg["lstm"]["encoder_layers"],
            "n_train_windows": int(len(tr)), "n_val_windows": int(len(va))}
    state = {"epoch": 0, "best_val_ade": float("inf"), "best_epoch": 0, "bad_epochs": 0,
             "finished": False, "history": []}

    last_path, best_path = out / "last.pt", out / "best.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["model"] != meta:
            raise RuntimeError(f"Resume mismatch: {ck['model']} != {meta}")
        net.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
    else:
        runinfo.save(out, config_paths)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    epochs = max_epochs or tc["max_epochs"]
    bs = tc["batch_size"]
    while not state["finished"] and state["epoch"] < epochs:
        t0 = time.perf_counter()
        ep = state["epoch"]
        rng = epoch_rng(tc["seed"], ep)
        perm = rng.permutation(len(tr))
        keep, _ = sample_keep(len(tr), H, ac, rng)
        net.train()
        tot, n = 0.0, 0
        for a in range(0, len(tr), bs):
            idx = perm[a:a + bs]
            enc, tgt = make_batch(tr[idx], keep[idx], H, data.sigma)
            pred = net(to_tensors(enc, device), F)
            loss = torch.mean((pred - torch.as_tensor(tgt, device=device)) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tc["grad_clip"])
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        val = evaluate(net, va, val_keep, H, F, data.sigma, bs, device)
        state["epoch"] = ep + 1
        improved = early_stop_step(state, val["val_ade_px"], ep + 1, tc["early_stop_patience"])
        sec = time.perf_counter() - t0
        state["history"].append({"epoch": ep + 1, "train_mse": tot / n, **val, "sec": sec})
        ck = {"model": meta, "state_dict": net.state_dict(), "optimizer": opt.state_dict(),
              "state": state}
        if improved:
            _save(ck, best_path)
        _save(ck, last_path)
        _write_status(out, meta, state, epochs)
        print(f"epoch {ep + 1} train_mse {tot / n:.5f} val_mse {val['val_mse']:.5f} "
              f"val_ade_px {val['val_ade_px']:.3f} {sec:.1f}s{' *' if improved else ''}", flush=True)

    _write_status(out, meta, state, epochs)
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        w.writerows(state["history"])
    return state


def _write_status(out: Path, meta: dict, state: dict, max_epochs: int) -> None:
    hist = state["history"]
    status = {
        "run": out.name, **{k: meta[k] for k in ("kind", "g", "H", "F")},
        "epoch": state["epoch"], "max_epochs": max_epochs,
        "finished": state["finished"] or state["epoch"] >= max_epochs,
        "early_stopped": state["finished"],
        "best_val_ade_px": state["best_val_ade"] if hist else None,
        "best_epoch": state["best_epoch"],
        "last_val_ade_px": hist[-1]["val_ade_px"] if hist else None,
        "sec_per_epoch": float(np.mean([h["sec"] for h in hist])) if hist else None,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "status.json").write_text(json.dumps(status, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--kind", choices=["lstm", "tlstm"], required=True)
    ap.add_argument("--g", choices=["log", "inv"])
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--F", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-epochs", type=int, help="Override max_epochs (speed test only)")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    args = ap.parse_args(argv)
    if (args.kind == "tlstm") != (args.g is not None):
        ap.error("--g is required for tlstm and not allowed for lstm")
    mc = load_config(args.motion)
    if args.H not in mc["grid"]["H"] or args.F not in mc["grid"]["F"]:
        ap.error("H/F not in configs/motion.yaml grid")
    train(args.kind, args.g, args.H, args.F, Path(args.out), resume=args.resume,
          data_cfg=load_config(args.data), motion_cfg=mc, config_paths=[args.data, args.motion],
          max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
