"""Simulator verification: empirical L and mean gap length vs targets, gap histogram.

Usage:
    python -m tatrack.sim.verify --data configs/data.yaml --sim configs/sim.yaml --out reports/phase_b
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from tatrack import runinfo
from tatrack.config import load_config, resolve
from tatrack.data.frames import clipped_range
from tatrack.data.split import sequences, xml_path
from tatrack.data.xml_reader import read_sequence
from tatrack.sim.mask import gap_lengths, make_mask, target_burst, target_loss


def sequence_lengths(data_cfg: dict, splits: list[str]) -> dict[str, int]:
    ig = data_cfg["ignored_region"]
    out = {}
    for split in splits:
        for name in sequences(data_cfg, split):
            seq = read_sequence(xml_path(data_cfg, name), flag_rule=ig["flag_rule"],
                                drop_flagged=ig["drop_flagged"])
            first, last = clipped_range(seq, data_cfg["frame_coverage"])
            out[name] = last - first + 1
    return out


def bin_label(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi}" if hi is not None else f">{lo - 1}"


def histogram(gaps: np.ndarray, bins: list) -> dict[str, int]:
    out = {}
    for lo, hi in bins:
        sel = (gaps >= lo) if hi is None else ((gaps >= lo) & (gaps <= hi))
        out[bin_label(lo, hi)] = int(sel.sum())
    return out


def verify(data_cfg: dict, sim_cfg: dict) -> dict:
    lengths = sequence_lengths(data_cfg, sim_cfg["verify"]["splits"])
    vt = sim_cfg["verify"]
    rows = []
    for pattern in sim_cfg["patterns"]:
        for level in sim_cfg["levels"]:
            L_t = target_loss(sim_cfg, pattern, level)
            b_t = target_burst(sim_cfg, pattern, level)
            for seed in sim_cfg["seeds"]:
                lost = total = 0
                gaps = []
                for name, n in lengths.items():
                    m = make_mask(sim_cfg, name, n, pattern, level, seed)
                    assert m[0] == 1
                    lost += int((m == 0).sum())
                    total += n
                    gaps.append(gap_lengths(m))
                g = np.concatenate(gaps)
                L_e = lost / total
                b_e = float(g.mean()) if len(g) else 0.0
                rows.append({
                    "pattern": pattern, "level": level, "seed": seed,
                    "L_target": L_t, "L_emp": L_e,
                    "burst_target": b_t, "burst_emp": b_e, "n_gaps": int(len(g)),
                    "hist": histogram(g, sim_cfg["gap_len_bins"]),
                    "L_ok": abs(L_e - L_t) <= vt["L_rel_tol"] * L_t,
                    "burst_ok": abs(b_e - b_t) <= vt["burst_rel_tol"] * b_t,
                })
    return {"n_sequences": len(lengths), "n_frames": int(sum(lengths.values())), "rows": rows}


def to_markdown(res: dict, sim_cfg: dict) -> str:
    bins = [bin_label(lo, hi) for lo, hi in sim_cfg["gap_len_bins"]]
    vt = sim_cfg["verify"]
    lines = ["# Verifikasi simulator kehilangan frame", "",
             f"{res['n_sequences']} sekuens ({', '.join(vt['splits'])}), {res['n_frames']} frame "
             "(rentang XML terpotong). Dihitung gabungan semua sekuens, per pola × tingkat × seed.",
             f"Toleransi: |L_emp − L| ≤ {vt['L_rel_tol']:.0%}·L dan "
             f"|b̄_emp − b̄| ≤ {vt['burst_rel_tol']:.0%}·b̄.", "",
             "## L dan b̄ empiris", "",
             "| Pola | Tingkat | Seed | L target | L empiris | b̄ target | b̄ empiris | Celah | Lulus |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        ok = "ya" if r["L_ok"] and r["burst_ok"] else "**TIDAK**"
        lines.append(f"| {r['pattern']} | {r['level']} | {r['seed']} | {r['L_target']:.3f} | "
                     f"{r['L_emp']:.4f} | {r['burst_target']:.3f} | {r['burst_emp']:.3f} | "
                     f"{r['n_gaps']} | {ok} |")
    lines += ["", "## Histogram panjang celah k (jumlah celah, dijumlah atas 5 seed)", "",
              "| Pola | Tingkat | " + " | ".join(f"k {b}" for b in bins) + " |",
              "|---|---|" + "---|" * len(bins)]
    for pattern in sim_cfg["patterns"]:
        for level in sim_cfg["levels"]:
            sel = [r for r in res["rows"] if r["pattern"] == pattern and r["level"] == level]
            tot = {b: sum(r["hist"][b] for r in sel) for b in bins}
            n = sum(tot.values()) or 1
            lines.append(f"| {pattern} | {level} | " + " | ".join(
                f"{tot[b]} ({100 * tot[b] / n:.1f}%)" for b in bins) + " |")
    n_fail = sum(not (r["L_ok"] and r["burst_ok"]) for r in res["rows"])
    lines += ["", f"Gagal: {n_fail} dari {len(res['rows'])} baris."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--sim", default="configs/sim.yaml")
    ap.add_argument("--out", default="reports/phase_b")
    args = ap.parse_args(argv)
    data_cfg, sim_cfg = load_config(args.data), load_config(args.sim)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = verify(data_cfg, sim_cfg)
    (out / "sim_verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "sim_verify.md").write_text(to_markdown(res, sim_cfg), encoding="utf-8")
    runinfo.save(out, [args.data, args.sim])
    print(f"Wrote {out / 'sim_verify.md'}")


if __name__ == "__main__":
    main()
