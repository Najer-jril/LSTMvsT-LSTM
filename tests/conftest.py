import copy

import pytest

from tatrack.config import load_config, resolve


@pytest.fixture
def data_cfg():
    return copy.deepcopy(load_config("configs/data.yaml"))


@pytest.fixture
def dataset_available(data_cfg):
    if not resolve(data_cfg["paths"]["train_xml_dir"]).is_dir():
        pytest.skip("dataset not present")
