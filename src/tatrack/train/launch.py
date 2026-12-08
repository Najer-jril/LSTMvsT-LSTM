"""Launch all motion training runs with a fixed number of parallel processes.

Usage:
    PARALLEL=3 python -m tatrack.train.launch --runs <drive>/runs

Order: configs/motion.yaml launch.order, each over the H x F grid. Every run is started
with --resume, so relaunching after a Colab disconnect continues where it stopped.
Finished runs (status.json) are skipped. Each run logs to <runs>/<run>/train.log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tatrack.config import REPO_ROOT, load_config
from tatrack.train.loop import run_name

LAUNCHER_FILE = "launcher.json"


def parse_variant(v: str) -> tuple[str, str | None]:
    kind, _, g = v.partition("_")
    return kind, (g or None)


def planned_runs(mc: dict) -> list[dict]:
    runs = []
    for v in mc["launch"]["order"]:
        kind, g = parse_variant(v)
        for H in mc["grid"]["H"]:
            for F in mc["grid"]["F"]:
                runs.append({"name": run_name(kind, g, H, F), "kind": kind, "g": g, "H": H, "F": F})
    return runs


def read_status(run_dir: Path) -> dict | None:
    p = run_dir / "status.json"
    return json.loads(p.read_text()) if p.exists() else None


def command(run: dict, out: Path, data: str, motion: str) -> list[str]:
    cmd = [sys.executable, "-m", "tatrack.train.loop", "--kind", run["kind"],
           "--H", str(run["H"]), "--F", str(run["F"]), "--out", str(out), "--resume",
           "--data", data, "--motion", motion]
    if run["g"]:
        cmd += ["--g", run["g"]]
    return cmd


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", required=True, help="Output folder (on Drive)")
    ap.add_argument("--parallel", type=int, default=int(os.environ.get("PARALLEL", "0")))
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--motion", default="configs/motion.yaml")
    args = ap.parse_args(argv)
    if args.parallel < 1:
        ap.error("Set PARALLEL (env) or --parallel >= 1")

    mc = load_config(args.motion)
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=True)
    queue = [r for r in planned_runs(mc)
             if not (read_status(root / r["name"]) or {}).get("finished")]
    running: dict[str, subprocess.Popen] = {}
    logs = {}
    print(f"{len(queue)} runs to do, parallel={args.parallel}", flush=True)

    def write_state():
        (root / LAUNCHER_FILE).write_text(json.dumps(
            {"pid": os.getpid(), "running": {n: p.pid for n, p in running.items()},
             "queued": [r["name"] for r in queue], "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
            indent=2))

    while queue or running:
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                print(f"done {name} exit={proc.returncode}", flush=True)
                logs.pop(name).close()
                del running[name]
        while queue and len(running) < args.parallel:
            run = queue.pop(0)
            out = root / run["name"]
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "train.log", "a")
            log.write(f"\n=== launch {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.flush()
            running[run["name"]] = subprocess.Popen(
                command(run, out, args.data, args.motion), cwd=REPO_ROOT,
                stdout=log, stderr=subprocess.STDOUT)
            logs[run["name"]] = log
            print(f"start {run['name']}", flush=True)
        write_state()
        if running:
            time.sleep(mc["launch"]["poll_seconds"])
    write_state()
    print("all runs finished", flush=True)


if __name__ == "__main__":
    main()
