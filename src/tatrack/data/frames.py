"""Usable frame range per sequence (D-A12: outside-XML frames are clipped)."""
from __future__ import annotations

import numpy as np

from tatrack.data.xml_reader import Sequence, frame_runs


def clipped_range(seq: Sequence, policy: dict) -> tuple[int, int]:
    """(first, last) original frame index used by every stage."""
    if policy["outside_xml"] != "clip":
        raise ValueError(f"Unsupported outside_xml policy '{policy['outside_xml']}'")
    ann = seq.annotated_frames
    return int(ann.min()), int(ann.max())


def annotated_blocks(seq: Sequence, policy: dict) -> list[tuple[int, int]]:
    """Contiguous annotated (first, last) blocks for RM2: split at every class (c) run."""
    if policy["missing_mid"] != "split_blocks":
        raise ValueError(f"Unsupported missing_mid policy '{policy['missing_mid']}'")
    return [(a, b) for a, b in frame_runs(np.asarray(seq.annotated_frames, dtype=np.int64))]
