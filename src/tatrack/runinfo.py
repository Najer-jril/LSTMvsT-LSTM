"""Run metadata: config copy, library versions, commit hash, GPU name (brief rule 5)."""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tatrack.config import REPO_ROOT

TRACKED_PACKAGES = ("numpy", "PyYAML", "lxml", "scipy", "pandas", "matplotlib",
                    "torch", "ultralytics", "pytest")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu_name() -> str:
    try:
        import torch  # optional dependency
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "none"


def collect() -> dict:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    status = _git("status", "--porcelain")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "gpu": _gpu_name(),
    }


def save(out_dir: str | Path, config_paths: list[str | Path]) -> Path:
    """Write run_info.json and copy every config used into out_dir/configs/."""
    out_dir = Path(out_dir)
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for p in config_paths:
        p = Path(p) if Path(p).is_absolute() else REPO_ROOT / p
        shutil.copy2(p, cfg_dir / p.name)
    info_path = out_dir / "run_info.json"
    info_path.write_text(json.dumps(collect(), indent=2), encoding="utf-8")
    return info_path
