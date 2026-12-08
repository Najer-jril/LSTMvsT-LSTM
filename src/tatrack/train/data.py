"""Training/validation windows and batch building."""
from __future__ import annotations

import numpy as np

from tatrack.data.split import sequences, xml_path
from tatrack.data.windows import build_windows, sigma_n
from tatrack.data.xml_reader import Segment, read_sequence
from tatrack.motion.encode import encode_batch


def load_segments(data_cfg: dict, split: str) -> list[Segment]:
    if split == "test":
        raise PermissionError("Training never reads the test split")
    ig = data_cfg["ignored_region"]
    segs = []
    for name in sequences(data_cfg, split):
        seq = read_sequence(xml_path(data_cfg, name), flag_rule=ig["flag_rule"],
                            drop_flagged=ig["drop_flagged"])
        segs.extend(seq.segments)
    return segs


def make_batch(windows: np.ndarray, keep: np.ndarray, H: int, sigma: float):
    """Encoded history + normalized target (B, F, 2) relative to the history origin."""
    enc = encode_batch(windows[:, :H], keep, sigma)
    target = (windows[:, H:] - enc["origin"][:, None, :]) / sigma
    return enc, target.astype(np.float32)


class WindowData:
    def __init__(self, data_cfg: dict, motion_cfg: dict, H: int, F: int):
        stride = motion_cfg["window_stride"]
        train = load_segments(data_cfg, "train")
        val = load_segments(data_cfg, "val")
        self.H, self.F = H, F
        self.sigma = sigma_n(train, H, stride)          # train split only
        self.train = build_windows(train, H, F, stride)
        self.val = build_windows(val, H, F, stride)
