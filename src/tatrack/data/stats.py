"""Dataset statistics recomputed with the detector split (audit TD-001).

Usage:
    python -m tatrack.data.stats --config configs/data.yaml --out reports/phase_a
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.countline import first_crossing_ages, select_line
from tatrack.data.frames import annotated_blocks
from tatrack.data.split import FINAL_TEST_FLAG, sequences, xml_path
from tatrack.data.xml_reader import (Segment, frame_runs, frame_coverage, image_size, num_frames,
                                     read_sequence)


def n_windows(length: int | np.ndarray, H: int, F: int, stride: int) -> np.ndarray:
    """Number of H+F training windows (stride `stride`) in a track of given length."""
    length = np.asarray(length)
    need = H + F
    return np.where(length >= need, (length - need) // stride + 1, 0)


def zero_accel_runs(seg: Segment, tol: float) -> tuple[int, int, list[int]]:
    """(steps with zero acceleration, total acceleration steps, run lengths of zero steps)."""
    if len(seg) < 3:
        return 0, 0, []
    ax = np.diff(seg.cx, 2)
    ay = np.diff(seg.cy, 2)
    zero = (np.abs(ax) <= tol) & (np.abs(ay) <= tol)
    runs, cur = [], 0
    for z in zero:
        if z:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return int(zero.sum()), int(len(zero)), runs


def split_stats(cfg: dict, split: str, confirm_final_test: bool = False) -> dict:
    st = cfg["stats"]
    ig = cfg["ignored_region"]
    images_dir = resolve(cfg["paths"]["images_dir"])
    lengths, ages = [], []
    n_boxes = n_flagged = 0
    zero_steps = accel_steps = 0
    zero_runs: list[int] = []
    per_seq = []
    for seq_name in sequences(cfg, split, confirm_final_test=confirm_final_test):
        seq = read_sequence(xml_path(cfg, seq_name, confirm_final_test=confirm_final_test),
                            flag_rule=ig["flag_rule"], drop_flagged=ig["drop_flagged"])
        img_w, img_h = image_size(images_dir, seq_name)
        line = select_line(seq.segments, img_h, seq.ignored_regions, cfg["count_line"])
        seq_ages = first_crossing_ages(seq.segments, line.y, seq.ignored_regions,
                                       cfg["count_line"]["exclude_ignored"])
        ages.extend(seq_ages.values())
        seq_len = [len(s) for s in seq.segments]
        lengths.extend(seq_len)
        for s in seq.segments:
            n_boxes += len(s)
            n_flagged += int(s.ignored.sum())
            z, a, r = zero_accel_runs(s, st["accel_zero_tol_px"])
            zero_steps += z
            accel_steps += a
            zero_runs.extend(r)
        cov = frame_coverage(seq, num_frames(images_dir, seq_name), cfg["video"]["frame_index_base"])
        per_seq.append({
            "seq": seq_name, "weather": seq.weather,
            "coverage": {
                "xml_range": [cov.xml_first, cov.xml_last],
                "a_outside_xml": {"n": int(len(cov.outside_xml)), "runs": frame_runs(cov.outside_xml)},
                "b_empty_in_xml": {"n": int(len(cov.empty_in_xml)), "runs": frame_runs(cov.empty_in_xml)},
                "c_missing_mid": {"n": int(len(cov.missing_mid)), "runs": frame_runs(cov.missing_mid)},
                "rm2_blocks": annotated_blocks(seq, cfg["frame_coverage"]),
            },
            "image_wh": [img_w, img_h],
            "n_frames_images": num_frames(images_dir, seq_name),
            "n_frames_annotated": int(len(seq.annotated_frames)),
            "n_vehicles": len({s.vehicle_id for s in seq.segments}),
            "n_segments": len(seq.segments),
            "median_len": float(np.median(seq_len)) if seq_len else None,
            "count_line_y": line.y,
            "count_line_vehicles": line.n_vehicles,
        })

    L = np.array(lengths)
    A = np.array(ages)
    out = {
        "n_sequences": len(per_seq),
        "n_segments": int(len(L)),
        "n_boxes": n_boxes,
        "pct_boxes_ignored_flag": 100.0 * n_flagged / n_boxes if n_boxes else None,
        "length": {
            "mean": float(L.mean()),
            "percentiles": {str(p): float(np.percentile(L, p)) for p in st["length_percentiles"]},
            "pct_below": {str(t): float(100.0 * (L < t).mean()) for t in st["length_thresholds"]},
            "hist": {
                f"[{a},{b})": int(((L >= a) & (L < b)).sum())
                for a, b in zip(st["length_hist_bins"][:-1], st["length_hist_bins"][1:])
            },
        },
        "hf": {},
        "count_line_age": {
            "n_crossing_vehicles": int(len(A)),
            "pct_age_below": {str(t): float(100.0 * (A < t).mean()) if len(A) else None
                              for t in st["age_thresholds"]},
        },
        "zero_accel": {
            "tol_px": st["accel_zero_tol_px"],
            "pct_steps": 100.0 * zero_steps / accel_steps if accel_steps else None,
            "median_run": float(np.median(zero_runs)) if zero_runs else None,
        },
        "per_sequence": per_seq,
    }
    for H in st["H"]:
        for F in st["F"]:
            out["hf"][f"H{H}_F{F}"] = {
                "pct_tracks_ge_HF": float(100.0 * (L >= H + F).mean()),
                "n_windows": int(n_windows(L, H, F, st["window_stride"]).sum()),
            }
    return out


def to_markdown(stats: dict, cfg: dict) -> str:
    st = cfg["stats"]
    splits = list(stats)
    lines = ["# Statistik data (dihitung ulang dengan split detektor)", "",
             f"Split: {', '.join(splits)}. Data uji tidak dibaca.", ""]

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(stats[s]) for s in splits) + " |"

    hdr = "| | " + " | ".join(splits) + " |"
    sep = "|---|" + "---|" * len(splits)
    lines += ["## Ringkasan", "", hdr, sep,
              row("Sekuens", lambda d: str(d["n_sequences"])),
              row("Segmen track", lambda d: str(d["n_segments"])),
              row("Kotak", lambda d: str(d["n_boxes"])),
              row("Kotak bertanda ignored (%)", lambda d: f"{d['pct_boxes_ignored_flag']:.1f}"),
              row("Rata-rata panjang track", lambda d: f"{d['length']['mean']:.1f}")]
    for p in st["length_percentiles"]:
        lines.append(row(f"Persentil {p} panjang", lambda d, p=p: f"{d['length']['percentiles'][str(p)]:.0f}"))
    for t in st["length_thresholds"]:
        lines.append(row(f"Track < {t} frame (%)", lambda d, t=t: f"{d['length']['pct_below'][str(t)]:.1f}"))
    lines += ["", "## Sebaran panjang track (jumlah segmen)", "", hdr, sep]
    for b in next(iter(stats.values()))["length"]["hist"]:
        lines.append(row(b, lambda d, b=b: str(d["length"]["hist"][b])))
    lines += ["", "## Konfigurasi H/F: persen track >= H+F dan jumlah jendela latih "
              f"(geser {st['window_stride']})", "",
              "| H | F | " + " | ".join(f"{s} % >= H+F | {s} jendela" for s in splits) + " |",
              "|---|---|" + "---|---|" * len(splits)]
    for H in st["H"]:
        for F in st["F"]:
            k = f"H{H}_F{F}"
            lines.append(f"| {H} | {F} | " + " | ".join(
                f"{stats[s]['hf'][k]['pct_tracks_ge_HF']:.1f} | {stats[s]['hf'][k]['n_windows']}"
                for s in splits) + " |")
    lines += ["", "## Umur track saat melintasi garis hitung", "", hdr, sep,
              row("Kendaraan melintas", lambda d: str(d["count_line_age"]["n_crossing_vehicles"]))]
    for t in st["age_thresholds"]:
        lines.append(row(f"Umur < {t} frame (%)",
                         lambda d, t=t: f"{d['count_line_age']['pct_age_below'][str(t)]:.1f}"))
    lines += ["", "## Percepatan nol (indikasi GT terinterpolasi linear)", "", hdr, sep,
              row(f"Langkah percepatan nol (%, tol {st['accel_zero_tol_px']} px)",
                  lambda d: f"{d['zero_accel']['pct_steps']:.1f}"),
              row("Median panjang rangkaian (langkah)",
                  lambda d: f"{d['zero_accel']['median_run']:.0f}")]
    lines += ["", "## Per sekuens", "",
              "| Split | Sekuens | Cuaca | Frame citra | Frame beranotasi | Kendaraan | "
              "Segmen | Median panjang | Garis hitung y | Kendaraan melintas |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s in splits:
        for p in stats[s]["per_sequence"]:
            lines.append(f"| {s} | {p['seq']} | {p['weather']} | {p['n_frames_images']} | "
                         f"{p['n_frames_annotated']} | {p['n_vehicles']} | {p['n_segments']} | "
                         f"{p['median_len']:.0f} | {p['count_line_y']} | {p['count_line_vehicles']} |")
    return "\n".join(lines) + "\n"


def coverage_markdown(stats: dict) -> str:
    lines = ["# Frame tanpa anotasi per sekuens", "",
             "a = di luar rentang XML (dipotong di semua tahap); "
             "b = ada di XML tanpa target (tetap dipakai); "
             "c = hilang di tengah rentang XML (RM1: bukan observasi GT; "
             "RM2: sekuens dipecah jadi segmen beranotasi kontigu, tracker di-reset per segmen).", "",
             "| Split | Sekuens | Frame citra | Rentang XML | a | b | c | Rentang c | Segmen RM2 |",
             "|---|---|---|---|---|---|---|---|---|"]
    totals = {}
    for split, d in stats.items():
        t = totals.setdefault(split, [0, 0, 0, 0])
        for p in d["per_sequence"]:
            c = p["coverage"]
            n = [c["a_outside_xml"]["n"], c["b_empty_in_xml"]["n"], c["c_missing_mid"]["n"]]
            t[0] += p["n_frames_images"]
            for i in range(3):
                t[i + 1] += n[i]
            if not any(n):
                continue
            runs = ", ".join(f"{a}" if a == b else f"{a}–{b}" for a, b in c["c_missing_mid"]["runs"])
            lines.append(f"| {split} | {p['seq']} | {p['n_frames_images']} | "
                         f"{c['xml_range'][0]}–{c['xml_range'][1]} | {n[0]} | {n[1]} | {n[2]} | {runs or '-'} | "
                         f"{len(c['rm2_blocks'])} |")
    lines += ["", "Sekuens tanpa frame a/b/c tidak ditampilkan (semuanya 1 segmen RM2).", "",
              "| Split | Frame citra | a | b | c |", "|---|---|---|---|---|"]
    for split, t in totals.items():
        lines.append(f"| {split} | {t[0]} | {t[1]} | {t[2]} | {t[3]} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="reports/phase_a")
    ap.add_argument(FINAL_TEST_FLAG, dest="confirm_final_test", action="store_true",
                    help="Also read the test split (final evaluation only).")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    splits = list(cfg["stats"]["splits"])
    if args.confirm_final_test and "test" not in splits:
        splits.append("test")
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {s: split_stats(cfg, s, confirm_final_test=args.confirm_final_test) for s in splits}
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "data_stats.md").write_text(to_markdown(stats, cfg), encoding="utf-8")
    (out / "frame_coverage.md").write_text(coverage_markdown(stats), encoding="utf-8")
    runinfo.save(out, [args.config])
    print(f"Wrote {out / 'data_stats.md'}")


if __name__ == "__main__":
    main()
