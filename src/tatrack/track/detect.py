"""Run YOLO26n once per sequence on every frame and cache raw detections (conf >= conf_min).

Usage:
    python -m tatrack.track.detect --split val [--device mps]

Output per sequence: <cache_dir>/<seq>.npz with det (N, 6) = frame, x1, y1, x2, y2, conf
(frame = original 1-based index) and a meta.json with the weight hash and versions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.split import FINAL_TEST_FLAG, sequences, sha256_file


def load_detector(det_cfg: dict):
    from ultralytics import YOLO, __version__
    if __version__ != det_cfg["ultralytics_version"]:
        raise RuntimeError(f"ultralytics {__version__} != pinned {det_cfg['ultralytics_version']}")
    w = resolve(det_cfg["weights"])
    digest = sha256_file(w)
    if digest != det_cfg["weights_sha256"]:
        raise RuntimeError(f"Detector weight hash mismatch: {digest}")
    return YOLO(str(w))


def frame_images(images_dir: Path, seq: str, base: int) -> list[tuple[int, Path]]:
    files = sorted((images_dir / seq).glob("*.jpg"))
    return [(base + i, f) for i, f in enumerate(files)]


def detect_sequence(model, imgs, det_cfg: dict, device: str, batch: int) -> np.ndarray:
    out = []
    for a in range(0, len(imgs), batch):
        chunk = imgs[a:a + batch]
        res = model.predict([str(p) for _, p in chunk], conf=det_cfg["conf_min"], iou=det_cfg["iou_nms"],
                            max_det=det_cfg["max_det"], imgsz=det_cfg["imgsz"], device=device,
                            verbose=False)
        for (frame, _), r in zip(chunk, res):
            b = r.boxes
            if len(b):
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy()[:, None]
                out.append(np.hstack([np.full((len(b), 1), frame), xyxy, conf]))
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, 6), np.float32)


def load_detections(det_cfg: dict, seq: str) -> np.ndarray:
    p = resolve(det_cfg["cache_dir"]) / f"{seq}.npz"
    with np.load(p) as z:
        if str(z["weights_sha256"]) != det_cfg["weights_sha256"]:
            raise RuntimeError(f"{p} was made with other detector weights")
        return z["det"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--detector", default="configs/detector.yaml")
    ap.add_argument(FINAL_TEST_FLAG, dest="confirm_final_test", action="store_true")
    args = ap.parse_args(argv)
    dc, det = load_config(args.data), load_config(args.detector)
    if args.split not in det["cache_splits"] and not args.confirm_final_test:
        ap.error(f"split '{args.split}' not in detector cache_splits")
    model = load_detector(det)
    out = resolve(det["cache_dir"])
    out.mkdir(parents=True, exist_ok=True)
    images = resolve(dc["paths"]["images_dir"])
    for seq in sequences(dc, args.split, confirm_final_test=args.confirm_final_test):
        imgs = frame_images(images, seq, dc["video"]["frame_index_base"])
        d = detect_sequence(model, imgs, det, args.device, args.batch)
        np.savez_compressed(out / f"{seq}.npz", det=d, weights_sha256=det["weights_sha256"],
                            conf_min=det["conf_min"])
        print(f"{seq}: {len(imgs)} frames, {len(d)} detections", flush=True)
    runinfo.save(out / f"run_{args.split}", [args.data, args.detector])
    (out / f"run_{args.split}" / "meta.json").write_text(json.dumps(
        {"weights": det["weights"], "weights_sha256": det["weights_sha256"], "device": args.device}))


if __name__ == "__main__":
    main()
