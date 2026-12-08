import math

import numpy as np
import pytest
import torch

from tatrack.config import load_config
from tatrack.data.stats import n_windows
from tatrack.data.windows import build_windows, sigma_n
from tatrack.data.xml_reader import Segment
from tatrack.motion.augment import sample_keep
from tatrack.motion.base import History
from tatrack.motion.encode import encode_batch, history_grid
from tatrack.motion.nets import MotionNet, decay, to_tensors
from tatrack.motion.neural import NeuralMotion
from tatrack.train.data import make_batch


@pytest.fixture
def mcfg():
    return load_config("configs/motion.yaml")


def _seg(n, vx=2.0, vy=1.0, start=1):
    t = np.arange(n, dtype=float)
    z = np.zeros(n)
    return Segment("SYN", 1, 0, np.arange(start, start + n), 100 + vx * t, 50 + vy * t,
                   z + 10, z + 20, np.zeros(n, bool))


# ---- windows -------------------------------------------------------------------------

def test_window_count_matches_stats_formula():
    segs = [_seg(n) for n in (10, 50, 54, 55, 149, 150, 300)]
    for H, F in [(25, 25), (50, 75), (75, 75)]:
        w = build_windows(segs, H, F, 5)
        assert len(w) == int(n_windows(np.array([len(s) for s in segs]), H, F, 5).sum())
        assert w.shape[1:] == (H + F, 2)


def test_window_content_and_stride():
    w = build_windows([_seg(60)], 25, 25, 5)
    assert len(w) == 3
    np.testing.assert_allclose(w[1, 0], [100 + 2 * 5, 50 + 5])


def test_sigma_n_pooled_relative():
    s = sigma_n([_seg(5, vx=1.0, vy=0.0)], 5, 5)
    vals = np.concatenate([np.arange(5.0), np.zeros(5)])
    assert s == pytest.approx(vals.std())


# ---- augmentation --------------------------------------------------------------------

def test_augment_keeps_first_last_and_is_deterministic(mcfg):
    a, ge = sample_keep(4000, 50, mcfg["augment"], np.random.default_rng(0))
    b, _ = sample_keep(4000, 50, mcfg["augment"], np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)
    assert a[:, 0].all() and a[:, -1].all()
    assert 0.45 < ge.mean() < 0.55
    drop = 1 - a[:, 1:-1].mean()
    assert 0.15 < drop < 0.35          # both branches have mean loss 0.25


# ---- encoding ------------------------------------------------------------------------

def test_encode_forward_fill_and_tlstm_inputs():
    xy = np.arange(12, dtype=np.float32).reshape(1, 6, 2)     # positions (0,1),(2,3),...
    keep = np.array([[1, 0, 0, 1, 0, 1]], bool)
    e = encode_batch(xy, keep, sigma=2.0)
    filled = np.array([[0, 1], [0, 1], [0, 1], [6, 7], [6, 7], [10, 11]], np.float32)
    np.testing.assert_allclose(e["lstm_x"][0, :, :2], (filled - filled[0]) / 2)
    np.testing.assert_array_equal(e["lstm_x"][0, :, 2], keep[0])
    assert e["t_valid"][0].tolist() == [True, True, True, False, False, False]
    np.testing.assert_allclose(e["t_x"][0, :3], (xy[0, [0, 3, 5]] - xy[0, 0]) / 2)
    assert e["t_k"][0].tolist() == [0, 2, 1, 0, 0, 0]
    np.testing.assert_allclose(e["last"][0], (xy[0, 5] - xy[0, 0]) / 2)


def test_encode_requires_last_observed():
    with pytest.raises(ValueError):
        encode_batch(np.zeros((1, 4, 2)), np.array([[1, 1, 1, 0]], bool), 1.0)


def test_history_grid_fills_window_start_from_earlier_observation():
    t = np.array([1, 2, 3, 7, 9, 10])
    xy = np.stack([t * 1.0, t * 2.0], 1)
    grid, keep = history_grid(t, xy, 6)          # window 5..10
    assert keep.tolist() == [False, False, True, False, True, True]
    np.testing.assert_allclose(grid[:2], [[3, 6], [3, 6]])    # filled from frame 3
    with pytest.raises(ValueError):
        history_grid(t, xy, 11)                  # age 10 < H


def test_inference_encoding_equals_training_encoding():
    """Same history through history_grid (tracker/RM1) and the training batch path."""
    rng = np.random.default_rng(3)
    win = np.cumsum(rng.normal(size=(1, 30, 2)), axis=1).astype(np.float32) + 200
    keep = rng.random((1, 20)) > 0.3
    keep[:, [0, -1]] = True
    enc_train, _ = make_batch(win, keep, 20, 7.0)
    t = np.flatnonzero(keep[0]) + 100
    grid, k2 = history_grid(t, win[0, :20][keep[0]], 20)
    enc_inf = encode_batch(grid[None], k2[None], 7.0)
    for key in ("lstm_x", "t_x", "t_k", "t_valid", "last", "origin"):
        np.testing.assert_allclose(enc_train[key], enc_inf[key])


# ---- networks ------------------------------------------------------------------------

def test_decay_functions():
    k = torch.tensor([0.0, 1.0, 5.0, 50.0])
    for g in ("log", "inv"):
        v = decay(g)(k)
        assert v[0].item() == pytest.approx(1.0)
        assert torch.all(v[1:] < v[:-1])
    assert decay("log")(torch.tensor(1.0)).item() == pytest.approx(1 / math.log(math.e + 1))


def _rand_batch(B=5, H=12, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.cumsum(rng.normal(size=(B, H, 2)), 1).astype(np.float32)
    keep = rng.random((B, H)) > 0.4
    keep[:, [0, -1]] = True
    return encode_batch(xy, keep, 3.0)


@pytest.mark.parametrize("kind,g", [("lstm", None), ("tlstm", "log"), ("tlstm", "inv")])
def test_output_shape_and_residual(kind, g):
    torch.manual_seed(0)
    net = MotionNet(kind, 16, 2, g).eval()
    b = to_tensors(_rand_batch(), "cpu")
    out = net(b, 7)
    assert out.shape == (5, 7, 2)
    h, c = net.encode(b)
    h1, _ = net.decoder.cell(b["last"], (h, c))
    np.testing.assert_allclose(out[:, 0].detach(), (b["last"] + net.decoder.out(h1)).detach(), atol=1e-6)


def test_tlstm_ignores_padding():
    torch.manual_seed(0)
    net = MotionNet("tlstm", 16, 2, "log").eval()
    e = _rand_batch()
    b1 = to_tensors(e, "cpu")
    e2 = dict(e)
    e2["t_x"] = np.where(e["t_valid"][..., None], e["t_x"], 99.0).astype(np.float32)
    e2["t_k"] = np.where(e["t_valid"], e["t_k"], 42.0).astype(np.float32)
    b2 = to_tensors(e2, "cpu")
    torch.testing.assert_close(net(b1, 5), net(b2, 5))


def test_tlstm_decay_changes_output_only_with_gaps():
    torch.manual_seed(0)
    a = MotionNet("tlstm", 16, 2, "log").eval()
    b = MotionNet("tlstm", 16, 2, "inv").eval()
    b.load_state_dict(a.state_dict())
    full = encode_batch(np.random.default_rng(1).normal(size=(2, 8, 2)).astype(np.float32),
                        np.ones((2, 8), bool), 1.0)
    torch.testing.assert_close(a(to_tensors(full, "cpu"), 4), b(to_tensors(full, "cpu"), 4))
    gappy = _rand_batch(seed=2)
    assert not torch.allclose(a(to_tensors(gappy, "cpu"), 4), b(to_tensors(gappy, "cpu"), 4))


# ---- predict(history, steps) interface ----------------------------------------------

def test_neural_predict_matches_net_and_limits():
    torch.manual_seed(0)
    net = MotionNet("lstm", 16, 2)
    m = NeuralMotion(net, H=10, F=6, sigma=4.0)
    t = np.array([1, 2, 3, 5, 8, 9, 10, 11, 12])
    xy = np.stack([t * 3.0, t * -1.0], 1)
    hist = History(t, xy)
    p = m.predict(hist, 6)
    grid, keep = history_grid(t, xy, 10)
    enc = encode_batch(grid[None], keep[None], 4.0)
    with torch.no_grad():
        ref = net(to_tensors(enc, "cpu"), 6).numpy()[0] * 4.0 + enc["origin"][0]
    np.testing.assert_allclose(p, ref, rtol=1e-5)
    np.testing.assert_allclose(m.predict(hist, 3), p[:3], rtol=1e-5)
    assert m.can_predict(hist, 6) and not m.can_predict(hist, 7)
    assert not m.can_predict(History(t[-5:], xy[-5:]), 2)
    with pytest.raises(ValueError):
        m.predict(hist, 7)


def test_overfit_constant_velocity_batch():
    """Quick CPU overfit on synthetic constant-velocity windows (full check: train.overfit CLI)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    v = rng.normal(size=(32, 1, 2)) * 2
    win = (np.arange(20)[None, :, None] * v + 100).astype(np.float32)
    keep = rng.random((32, 10)) > 0.3
    keep[:, [0, -1]] = True
    enc, tgt = make_batch(win, keep, 10, 5.0)
    b, tgt = to_tensors(enc, "cpu"), torch.as_tensor(tgt)
    net = MotionNet("lstm", 16, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        loss = torch.mean((net(b, 10) - tgt) ** 2)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.02 * first
