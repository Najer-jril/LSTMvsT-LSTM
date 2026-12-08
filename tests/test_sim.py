import numpy as np
import pytest

from tatrack.config import load_config
from tatrack.sim.mask import (gap_lengths, ge_mask, ge_params, make_mask, random_mask,
                              uniform_mask)


@pytest.fixture
def sim_cfg():
    return load_config("configs/sim.yaml")


def test_uniform_exact_indices():
    # 10 fps from 25 fps: floor(j * 2.5) -> 0, 2, 5, 7, 10, 12, 15, ...
    m = uniform_mask(16, 10, 25)
    assert np.flatnonzero(m).tolist() == [0, 2, 5, 7, 10, 12, 15]
    # 8 fps: floor(j * 3.125) -> 0, 3, 6, 9, 12, 15, 18, 21, 25
    assert np.flatnonzero(uniform_mask(26, 8, 25)).tolist() == [0, 3, 6, 9, 12, 15, 18, 21, 25]


def test_uniform_has_no_float_drift():
    # 6 fps over 10 000 frames: received count must be exactly ceil(n * 6 / 25)
    n = 10_000
    assert uniform_mask(n, 6, 25).sum() == -(-n * 6 // 25)


def test_ge_params_match_table():
    p, r = ge_params(0.10, 5)
    assert p == pytest.approx(0.0222, abs=1e-4) and r == pytest.approx(0.20)
    p, r = ge_params(0.20, 10)
    assert p == pytest.approx(0.025) and r == pytest.approx(0.10)


def test_gap_lengths():
    assert gap_lengths(np.array([1, 0, 0, 1, 0, 1, 1, 0, 0, 0])).tolist() == [2, 1, 3]
    assert gap_lengths(np.ones(5)).tolist() == []


@pytest.mark.parametrize("pattern", ["uniform", "random", "ge"])
@pytest.mark.parametrize("level", ["light", "medium", "heavy"])
def test_first_frame_always_received(sim_cfg, pattern, level):
    for seed in sim_cfg["seeds"]:
        for seq in ("MVI_20012", "MVI_63562", "MVI_39931"):
            assert make_mask(sim_cfg, seq, 500, pattern, level, seed)[0] == 1


def test_seed_is_per_sequence_and_order_independent(sim_cfg):
    a1 = make_mask(sim_cfg, "MVI_20012", 300, "ge", "heavy", 0)
    _ = make_mask(sim_cfg, "MVI_63562", 300, "ge", "heavy", 0)
    a2 = make_mask(sim_cfg, "MVI_20012", 300, "ge", "heavy", 0)
    np.testing.assert_array_equal(a1, a2)
    b = make_mask(sim_cfg, "MVI_63562", 300, "ge", "heavy", 0)
    c = make_mask(sim_cfg, "MVI_20012", 300, "ge", "heavy", 1)
    assert not np.array_equal(a1, b) and not np.array_equal(a1, c)


def test_uniform_same_for_all_seeds(sim_cfg):
    ms = [make_mask(sim_cfg, "MVI_20012", 300, "uniform", "medium", s) for s in sim_cfg["seeds"]]
    assert all(np.array_equal(ms[0], m) for m in ms)


def test_long_run_statistics():
    rng = np.random.default_rng(0)
    m = random_mask(200_000, 0.2, rng)
    assert (m == 0).mean() == pytest.approx(0.2, abs=0.005)
    m = ge_mask(400_000, 0.2, 10, np.random.default_rng(1))
    assert (m == 0).mean() == pytest.approx(0.2, abs=0.01)
    assert gap_lengths(m).mean() == pytest.approx(10, rel=0.05)
