"""Read UA-DETRAC XML into per-vehicle trajectory segments.

Each segment holds contiguous frames only: a vehicle whose annotation breaks
is split into separate segments.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Segment:
    seq: str
    vehicle_id: int
    part: int                 # index of the segment for this vehicle (0, 1, ...)
    frames: np.ndarray        # original frame indices, contiguous, int64
    cx: np.ndarray
    cy: np.ndarray
    w: np.ndarray
    h: np.ndarray
    ignored: np.ndarray       # bool flag per frame (box in ignored region)

    @property
    def key(self) -> str:
        return f"{self.seq}:{self.vehicle_id}:{self.part}"

    def __len__(self) -> int:
        return len(self.frames)


@dataclass
class Sequence:
    name: str
    weather: str
    camera_state: str
    ignored_regions: np.ndarray            # (N, 4) left, top, width, height
    annotated_frames: np.ndarray           # frame indices present in the XML
    empty_frames: np.ndarray               # frame indices in the XML without any target
    segments: list[Segment] = field(default_factory=list)


def in_regions(x: np.ndarray, y: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """True where point (x, y) lies inside any (left, top, width, height) box."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(regions) == 0:
        return np.zeros(np.broadcast(x, y).shape, dtype=bool)
    l, t, w, h = (regions[:, i] for i in range(4))
    xs = x[..., None]
    ys = y[..., None]
    return np.any((xs >= l) & (xs <= l + w) & (ys >= t) & (ys <= t + h), axis=-1)


def _flag(cx, cy, w, h, regions, rule: str) -> np.ndarray:
    if rule == "center_inside":
        return in_regions(cx, cy, regions)
    raise ValueError(f"Unknown ignored-region flag rule '{rule}'")


def read_sequence(path: str | Path, *, flag_rule: str, drop_flagged: bool) -> Sequence:
    path = Path(path)
    root = ET.parse(path).getroot()
    attr = root.find("sequence_attribute")
    ign = root.find("ignored_region")
    ign_boxes = ign.findall("box") if ign is not None else []
    regions = np.array(
        [[float(b.get(k)) for k in ("left", "top", "width", "height")] for b in ign_boxes],
        dtype=float,
    ).reshape(-1, 4)

    rows: dict[int, list[tuple[int, float, float, float, float]]] = {}
    frame_nums, empty = [], []
    for fr in root.iter("frame"):
        n = int(fr.get("num"))
        frame_nums.append(n)
        if fr.find(".//target") is None:
            empty.append(n)
        for tgt in fr.iter("target"):
            b = tgt.find("box")
            left, top = float(b.get("left")), float(b.get("top"))
            bw, bh = float(b.get("width")), float(b.get("height"))
            rows.setdefault(int(tgt.get("id")), []).append(
                (n, left + bw / 2.0, top + bh / 2.0, bw, bh))

    seq = Sequence(
        name=root.get("name", path.stem),
        weather=attr.get("sence_weather") if attr is not None else "",
        camera_state=attr.get("camera_state") if attr is not None else "",
        ignored_regions=regions,
        annotated_frames=np.array(sorted(frame_nums), dtype=np.int64),
        empty_frames=np.array(sorted(empty), dtype=np.int64),
    )

    for vid in sorted(rows):
        arr = np.array(sorted(rows[vid]), dtype=float)
        flag = _flag(arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], regions, flag_rule)
        if drop_flagged:
            arr, flag = arr[~flag], flag[~flag]
            if len(arr) == 0:
                continue
        frames = arr[:, 0].astype(np.int64)
        breaks = np.flatnonzero(np.diff(frames) != 1) + 1
        for part, idx in enumerate(np.split(np.arange(len(frames)), breaks)):
            cx, cy, w, h = (arr[idx, i] for i in range(1, 5))
            seq.segments.append(Segment(seq.name, vid, part, frames[idx], cx, cy, w, h, flag[idx]))
    return seq


def image_size(images_dir: str | Path, seq: str) -> tuple[int, int]:
    """(width, height) of the first frame image of a sequence."""
    from PIL import Image

    folder = Path(images_dir) / seq
    first = min(folder.glob("*.jpg"))
    with Image.open(first) as im:
        return im.size


def num_frames(images_dir: str | Path, seq: str) -> int:
    return sum(1 for _ in (Path(images_dir) / seq).glob("*.jpg"))


@dataclass
class FrameCoverage:
    """Frames without annotation, split into three classes.

    a) outside the XML range [xml_first, xml_last] (head/tail of the video)
    b) inside the XML but with no target
    c) missing from the XML inside its range
    """
    n_images: int
    xml_first: int
    xml_last: int
    outside_xml: np.ndarray
    empty_in_xml: np.ndarray
    missing_mid: np.ndarray


def frame_coverage(seq: Sequence, n_images: int, base: int) -> FrameCoverage:
    """Classify frames of the image folder (indices base..base+n_images-1)."""
    ann = seq.annotated_frames
    first, last = int(ann.min()), int(ann.max())
    all_frames = np.arange(base, base + n_images, dtype=np.int64)
    outside = all_frames[(all_frames < first) | (all_frames > last)]
    in_range = np.arange(first, last + 1, dtype=np.int64)
    missing = np.setdiff1d(in_range, ann)
    return FrameCoverage(n_images, first, last, outside, seq.empty_frames, missing)


def frame_runs(frames: np.ndarray) -> list[list[int]]:
    """Contiguous runs as [start, end] pairs."""
    if len(frames) == 0:
        return []
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    return [[int(r[0]), int(r[-1])] for r in np.split(frames, breaks)]
