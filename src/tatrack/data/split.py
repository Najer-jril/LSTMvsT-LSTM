"""Split handling. The pipeline refuses to run when the split does not match."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tatrack.config import resolve

SPLITS = ("train", "val", "test")
FINAL_TEST_FLAG = "--i-confirm-final-test"


class SplitError(RuntimeError):
    """Split config, split file and dataset folders disagree."""


class LockedSplitError(PermissionError):
    """Test data requested without the final-test confirmation."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _xml_names(folder: Path) -> set[str]:
    if not folder.is_dir():
        raise SplitError(f"Annotation folder not found: {folder}")
    return {p.stem for p in folder.glob("*.xml")}


def validate_split(cfg: dict) -> None:
    """Check config lists against the split file and the annotation folders.

    Raises SplitError on any mismatch. Test XML files are only listed, never read.
    """
    sp = cfg["split"]
    paths = cfg["paths"]

    split_file = resolve(paths["split_file"])
    digest = sha256_file(split_file)
    if digest != sp["source_sha256"]:
        raise SplitError(f"Split file hash changed: {digest} != {sp['source_sha256']}")

    with open(split_file, encoding="utf-8") as f:
        ref = json.load(f)

    for name in SPLITS:
        cfg_list = list(sp[name])
        if cfg_list != list(ref[name]):
            raise SplitError(f"'{name}' list in config differs from {split_file.name}")
        if len(set(cfg_list)) != len(cfg_list):
            raise SplitError(f"Duplicate sequences in '{name}'")
        if len(cfg_list) != sp["expected_sizes"][name]:
            raise SplitError(f"'{name}' has {len(cfg_list)} sequences, "
                             f"expected {sp['expected_sizes'][name]}")
    if ref.get("seed") != sp["seed"]:
        raise SplitError("Split seed differs from split file")

    tr, va, te = (set(sp[n]) for n in SPLITS)
    if tr & va or tr & te or va & te:
        raise SplitError("Splits overlap")

    train_folder = _xml_names(resolve(paths["train_xml_dir"]))
    test_folder = _xml_names(resolve(paths["test_xml_dir"]))
    if tr | va != train_folder:
        raise SplitError(f"train+val != {paths['train_xml_dir']}: "
                         f"missing={sorted(train_folder - (tr | va))}, "
                         f"extra={sorted((tr | va) - train_folder)}")
    if te != test_folder:
        raise SplitError(f"test != {paths['test_xml_dir']}: "
                         f"missing={sorted(test_folder - te)}, extra={sorted(te - test_folder)}")


def sequences(cfg: dict, split: str, *, confirm_final_test: bool = False) -> list[str]:
    """Sequence names of a split. Test needs explicit final-test confirmation."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'")
    if split == "test" and not confirm_final_test:
        raise LockedSplitError(f"Test split is locked. Final evaluation only ({FINAL_TEST_FLAG}).")
    validate_split(cfg)
    return list(cfg["split"][split])


def xml_path(cfg: dict, seq: str, *, confirm_final_test: bool = False) -> Path:
    """Annotation path for a sequence; test sequences are locked."""
    sp = cfg["split"]
    if seq in sp["test"]:
        if not confirm_final_test:
            raise LockedSplitError(f"{seq} is a test sequence. Use {FINAL_TEST_FLAG}.")
        return resolve(cfg["paths"]["test_xml_dir"]) / f"{seq}.xml"
    if seq in sp["train"] or seq in sp["val"]:
        return resolve(cfg["paths"]["train_xml_dir"]) / f"{seq}.xml"
    raise SplitError(f"{seq} is in no split")
