import pytest
import torch

from tatrack.config import load_config
from tatrack.motion.neural import NeuralMotion
from tatrack.train.data import load_segments
from tatrack.train.loop import train


def test_training_never_reads_test(data_cfg):
    with pytest.raises(PermissionError):
        load_segments(data_cfg, "test")


@pytest.mark.parametrize("kind,g", [("lstm", None), ("tlstm", "log")])
def test_smoke_train_resume_and_load(data_cfg, dataset_available, tmp_path, kind, g):
    mc = load_config("configs/motion.yaml")
    mc["train"]["device"] = "cpu"
    kw = dict(data_cfg=data_cfg, motion_cfg=mc, config_paths=["configs/data.yaml",
              "configs/motion.yaml"], limit=64)
    s1 = train(kind, g, 25, 25, tmp_path, resume=False, max_epochs=1, **kw)
    assert s1["epoch"] == 1
    for f in ("last.pt", "best.pt", "run_info.json", "meta.json", "history.csv"):
        assert (tmp_path / f).exists()
    s2 = train(kind, g, 25, 25, tmp_path, resume=True, max_epochs=2, **kw)
    assert s2["epoch"] == 2 and len(s2["history"]) == 2
    assert s2["history"][0] == s1["history"][0]
    m = NeuralMotion.load(tmp_path / "best.pt")
    assert (m.H, m.F) == (25, 25) and m.sigma > 0
    ck = torch.load(tmp_path / "last.pt", weights_only=False)
    assert ck["model"]["kind"] == kind and ck["model"]["g"] == g


def test_evaluate_ade_is_denormalized_pixel_distance():
    import numpy as np
    from tatrack.motion.nets import MotionNet
    from tatrack.train.data import make_batch
    from tatrack.motion.nets import to_tensors
    from tatrack.train.loop import evaluate
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    win = np.cumsum(rng.normal(size=(10, 14, 2)), 1).astype(np.float32) * 5 + 300
    keep = rng.random((10, 8)) > 0.3
    keep[:, [0, -1]] = True
    net = MotionNet("lstm", 8, 2).eval()
    sigma = 4.0
    res = evaluate(net, win, keep, 8, 6, sigma, bs=3, device="cpu")
    enc, tgt = make_batch(win, keep, 8, sigma)
    with torch.no_grad():
        pred = net(to_tensors(enc, "cpu"), 6).numpy()
    pred_px = pred * sigma + enc["origin"][:, None]
    ade = np.linalg.norm(pred_px - win[:, 8:], axis=-1).mean()
    assert res["val_ade_px"] == pytest.approx(ade, rel=1e-4)
    assert res["val_mse"] == pytest.approx(((pred - tgt) ** 2).mean(), rel=1e-4)


def test_early_stop_uses_ade_and_patience():
    from tatrack.train.loop import early_stop_step
    st = {"best_val_ade": float("inf"), "best_epoch": 0, "bad_epochs": 0, "finished": False}
    ades = [5.0, 4.0, 4.5, 3.9, 4.0, 4.1, 4.2]
    flags = [early_stop_step(st, a, i + 1, patience=3) for i, a in enumerate(ades)]
    assert flags == [True, True, False, True, False, False, False]
    assert st["best_epoch"] == 4 and st["best_val_ade"] == 3.9 and st["finished"]


def test_best_checkpoint_is_min_val_ade_epoch(data_cfg, dataset_available, tmp_path):
    mc = load_config("configs/motion.yaml")
    mc["train"]["device"] = "cpu"
    st = train("lstm", None, 25, 25, tmp_path, resume=False, data_cfg=data_cfg, motion_cfg=mc,
               config_paths=["configs/data.yaml", "configs/motion.yaml"], max_epochs=3, limit=64)
    ades = [h["val_ade_px"] for h in st["history"]]
    best = int(min(range(3), key=lambda i: ades[i])) + 1
    assert st["best_epoch"] == best
    ck = torch.load(tmp_path / "best.pt", weights_only=False)
    assert ck["state"]["best_epoch"] == best
    assert ck["state"]["history"][-1]["epoch"] == best
    import json
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["best_epoch"] == best and status["best_val_ade_px"] == pytest.approx(min(ades))
    assert set(st["history"][0]) == {"epoch", "train_mse", "val_mse", "val_ade_px", "sec"}


def test_planned_runs_order_and_status(tmp_path):
    from tatrack.train.launch import planned_runs
    from tatrack.train.status import collect
    mc = load_config("configs/motion.yaml")
    runs = planned_runs(mc)
    assert len(runs) == 27
    assert [r["name"] for r in runs[:2]] == ["lstm_H25_F25", "lstm_H25_F50"]
    assert {r["kind"] + str(r["g"]) for r in runs[:9]} == {"lstmNone"}
    assert {r["g"] for r in runs[9:18]} == {"log"} and {r["g"] for r in runs[18:]} == {"inv"}
    rows = collect(tmp_path, mc)
    assert {r["state"] for r in rows} == {"pending"}


def test_collect_histories_and_stop_reason(tmp_path):
    import json
    import pandas as pd
    from tatrack.train.collect import collect
    for name, n, early in (("lstm_H25_F25", 12, True), ("tlstm_log_H75_F25", 100, False)):
        d = tmp_path / name
        d.mkdir()
        ade = [10.0 - 0.1 * e for e in range(n)]
        pd.DataFrame({"epoch": range(1, n + 1), "train_mse": 1.0, "val_mse": 1.0, "val_ade_px": ade,
                      "sec": 2.0}).to_csv(d / "history.csv", index=False)
        (d / "status.json").write_text(json.dumps({"early_stopped": early}))
    (tmp_path / "launcher.json").write_text("{}")
    h, s = collect(tmp_path, 100)
    assert len(h) == 112 and set(s["run"]) == {"lstm_H25_F25", "tlstm_log_H75_F25"}
    r = s.set_index("run")
    assert r.loc["lstm_H25_F25", "stop"] == "early_stop" and r.loc["tlstm_log_H75_F25", "stop"] == "max_epochs"
    assert r.loc["tlstm_log_H75_F25", "best_epoch"] == 100 and r.loc["tlstm_log_H75_F25", "g"] == "log"
