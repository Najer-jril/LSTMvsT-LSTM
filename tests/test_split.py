import json

import pytest

from tatrack.config import resolve
from tatrack.data.split import (SplitError, LockedSplitError, sequences, validate_split,
                                xml_path)


def test_config_matches_split_file(data_cfg, dataset_available):
    validate_split(data_cfg)
    ref = json.loads(resolve(data_cfg["paths"]["split_file"]).read_text())
    for name in ("train", "val", "test"):
        assert data_cfg["split"][name] == ref[name]


def test_sizes_and_disjoint(data_cfg):
    sp = data_cfg["split"]
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (50, 10, 40)
    assert not set(sp["train"]) & set(sp["val"])
    assert not (set(sp["train"]) | set(sp["val"])) & set(sp["test"])


def test_refuses_changed_list(data_cfg, dataset_available):
    data_cfg["split"]["val"][0], data_cfg["split"]["train"][0] = (
        data_cfg["split"]["train"][0], data_cfg["split"]["val"][0])
    with pytest.raises(SplitError):
        validate_split(data_cfg)


def test_refuses_changed_split_file_hash(data_cfg, dataset_available):
    data_cfg["split"]["source_sha256"] = "0" * 64
    with pytest.raises(SplitError, match="hash"):
        validate_split(data_cfg)


def test_refuses_folder_mismatch(data_cfg, dataset_available, tmp_path):
    folder = tmp_path / "train_xml"
    folder.mkdir()
    for s in data_cfg["split"]["train"] + data_cfg["split"]["val"][:-1]:
        (folder / f"{s}.xml").write_text("")
    data_cfg["paths"]["train_xml_dir"] = str(folder)
    with pytest.raises(SplitError, match="train\\+val"):
        validate_split(data_cfg)


def test_test_split_locked(data_cfg):
    with pytest.raises(LockedSplitError):
        sequences(data_cfg, "test")
    with pytest.raises(LockedSplitError):
        xml_path(data_cfg, data_cfg["split"]["test"][0])


def test_test_split_unlocks_with_flag(data_cfg, dataset_available):
    seqs = sequences(data_cfg, "test", confirm_final_test=True)
    assert len(seqs) == 40
