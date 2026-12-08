"""File layout under prototype/data (configs/prototype.yaml data_dir)."""
from __future__ import annotations

from pathlib import Path

from tatrack.config import load_config, resolve


def data_dir() -> Path:
    return resolve(load_config("configs/prototype.yaml")["data_dir"])


def upload_dir(upload_id: str) -> Path:
    return data_dir() / "uploads" / upload_id


def job_dir(job_id: str) -> Path:
    """Upload jobs live in jobs/<id>; demo results in demo/<key> (job id = demo key)."""
    demo = data_dir() / "demo" / job_id
    return demo if demo.exists() else data_dir() / "jobs" / job_id


def demo_dir(key: str) -> Path:
    return data_dir() / "demo" / key
