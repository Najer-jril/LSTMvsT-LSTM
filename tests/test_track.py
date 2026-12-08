import numpy as np
import pytest
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from tatrack.config import load_config
from tatrack.motion.cv import CVModel
from tatrack.motion.kf import BatchKF
from tatrack.track.run import crosses, gt_count, run_sequence
from tatrack.track.tracker import GapByteTracker, QKalmanXYAH

TC = load_config("configs/track.yaml")
KC = load_config("configs/motion.yaml")["kf"]["bytetrack"]
NOREG = np.zeros((0, 4))


def test_qkalman_q1_equals_ultralytics():
    rng = np.random.default_rng(0)
    ref, q = KalmanFilterXYAH(), QKalmanXYAH(1.0, KC)
    m, c = ref.initiate(np.array([100, 50, 0.6, 40.0]))
    m = m + rng.normal(0, 1, 8)
    for a, b in [(ref.predict(m, c), q.predict(m, c)),
                 (ref.multi_predict(m[None], c[None]), q.multi_predict(m[None], c[None]))]:
        np.testing.assert_allclose(a[0], b[0], rtol=1e-12)
        np.testing.assert_allclose(a[1], b[1], rtol=1e-10)


def test_qkalman_equals_rm1_batch_kf():
    ref = BatchKF(KC)
    q = QKalmanXYAH(64.0, KC)
    m, c = ref.initiate(np.array([[100, 50, 0.6, 40.0]]))
    a = ref.predict(m, c, np.array([64.0]))
    b = q.multi_predict(m, c)
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=1e-10)


def _box(cx, cy, w=40, h=30, conf=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf]


def _tracker(config, model=None, q=1.0):
    return GapByteTracker(TC["bytetrack"], config, TC["max_lost_frames"], KC, q, model)


def test_original_frame_index_and_gap_aware_reconnect():
    """Object at 8 px/frame, 6 frames lost: gap-aware KF keeps the id, default loses it."""
    ids = {}
    for config in ("default", "kf"):
        tr = _tracker(config, q=1.0)
        seen = []
        for f in list(range(1, 11)) + [17]:
            out = tr.step(np.array([_box(100 + 8 * f, 200)]), f)
            assert tr.frame_id == f
            seen += [int(r[4]) for r in out]
        ids[config] = seen
    assert len(set(ids["kf"])) == 1
    assert ids["default"][-1:] != ids["default"][:1] or len(ids["default"]) < 11


def test_stale_removed_before_association_and_not_left_in_lost():
    tr = _tracker("kf")
    for f in range(1, 6):
        tr.step(np.array([_box(300, 200)]), f)
    tid = tr.tracked_stracks[0].track_id
    tr.step(np.zeros((0, 5)), 6)                       # lost at frame 6 (end_frame 5)
    assert tr.lost_stracks and tr.lost_stracks[0].track_id == tid
    out = tr.step(np.array([_box(300, 200)]), 5 + 76)  # 76 frames after last match: removed first
    assert all(int(r[4]) != tid for r in out)
    assert all(t.state == TrackState.Lost for t in tr.lost_stracks)
    assert tid not in {t.track_id for t in tr.lost_stracks + tr.tracked_stracks}


def test_model_replaces_position_only_and_kf_untouched():
    cv = CVModel(2)
    cv.H, cv.F = 2, 25                                      # router attributes
    cv.can_predict = lambda h, s: (h.t[-1] - h.t[0] + 1) >= cv.H and s <= cv.F
    a, b = _tracker("cv", cv), _tracker("kf")
    for f in (1, 2, 3, 4):
        det = np.array([_box(100 + 10 * f, 200, w=40, h=30)])
        a.step(det, f)
        b.step(det, f)
    a.step(np.zeros((0, 5)), 8)
    b.step(np.zeros((0, 5)), 8)
    ta, tb = a.lost_stracks[0], b.lost_stracks[0]
    np.testing.assert_allclose(ta.mean, tb.mean)                 # same KF state
    np.testing.assert_allclose(ta.pos_override, [140 + 40, 200])  # CV: last obs + 4 * 10
    np.testing.assert_allclose(ta.tlwh[2:], tb.tlwh[2:])          # size from KF
    assert ta.handler == "model"


def test_fill_crossing_counted_and_outputs_only_received():
    # object moves down 10 px/frame; line at y = 255 is crossed while frames 6-9 are lost
    mask = np.ones(15, dtype=np.uint8)
    mask[5:9] = 0
    dets = np.array([[f, *_box(300, 200 + 10 * (f - 1))] for f in range(1, 16)], dtype=np.float32)
    res = run_sequence(dets, mask, 1, [(1, 15)], 255.0, NOREG, config="kf", track_cfg=TC,
                       kf_consts=KC, kf_q=1.0)
    assert res.c_hat == 1 and res.counts[0]["via_fill"] and res.counts[0]["reconnected"]
    assert set(res.outputs[:, 0].astype(int)) <= set(np.flatnonzero(mask) + 1)
    res_d = run_sequence(dets, mask, 1, [(1, 15)], 255.0, NOREG, config="default", track_cfg=TC,
                         kf_consts=KC, kf_q=1.0)
    assert all(not c["via_fill"] for c in res_d.counts)


def test_crosses_and_gt_count():
    from tatrack.data.xml_reader import Segment
    assert crosses((0, 10), (0, 20), 15, NOREG, True) and not crosses((0, 10), (0, 14), 15, NOREG, True)
    reg = np.array([[-5, 0, 10, 100.0]])
    assert not crosses((0, 10), (0, 20), 15, reg, True)
    s = Segment("S", 7, 0, np.arange(3), np.zeros(3), np.array([10.0, 20, 10]), np.ones(3),
                np.ones(3), np.zeros(3, bool))
    assert gt_count([s], 15, NOREG, True) == 1


@pytest.mark.parametrize("kind,g", [("lstm", None), ("tlstm", "log")])
def test_tracker_prediction_equals_rm1_prediction(data_cfg, dataset_available, tmp_path, kind, g):
    """Brief §7: prediction in the tracker == prediction in the RM1 evaluator on the same history.

    GT boxes are fed as detections under a GE mask. For every model prediction the tracker made,
    the RM1 history of the matching GT segment (observed_history) must equal the tracker's
    history, and NeuralMotion on it must give the same positions.
    """
    from tatrack.data.frames import annotated_blocks
    from tatrack.motion.base import History
    from tatrack.motion.neural import NeuralMotion
    from tatrack.rm1.evaluate import load_split
    from tatrack.rm1.gaps import received
    from tatrack.sim.mask import make_mask
    from tatrack.train.loop import train
    mc = load_config("configs/motion.yaml")
    mc["train"]["device"] = "cpu"
    run = tmp_path / "run"
    train(kind, g, 25, 25, run, resume=False, data_cfg=data_cfg, motion_cfg=mc,
          config_paths=["configs/data.yaml"], max_epochs=1, limit=64)
    model = NeuralMotion.load(run / "best.pt")
    sd = next(s for s in load_split(data_cfg, "val") if s.name == "MVI_39861")
    sim = load_config("configs/sim.yaml")
    mask = make_mask(sim, sd.name, sd.T, "ge", "heavy", 0)
    dets = np.array([[f, s.cx[i] - s.w[i] / 2, s.cy[i] - s.h[i] / 2, s.cx[i] + s.w[i] / 2,
                      s.cy[i] + s.h[i] / 2, 1.0] for s in sd.segments for i, f in enumerate(s.frames)])
    res = run_sequence(dets, mask, sd.first, [(sd.first, sd.first + sd.T - 1)], 270.0, NOREG,
                       config=kind, track_cfg=TC, kf_consts=KC, kf_q=1024.0, model=model, log=True)
    checked = 0
    for e in res.log:
        h = e["history"]
        t_l = int(h.t[-1])
        for seg in sd.segments:
            il = t_l - int(seg.frames[0])
            if not (0 <= il < len(seg)) or abs(seg.cx[il] - h.xy[-1, 0]) > 1e-2 or abs(seg.cy[il] - h.xy[-1, 1]) > 1e-2:
                continue
            rec = received(seg, mask, sd.first)
            sel = np.flatnonzero(rec[:il + 1])
            ref = History(seg.frames[sel], np.stack([seg.cx[sel], seg.cy[sel]], 1))
            if len(ref.t) != len(h.t) or not np.array_equal(ref.t, h.t):
                continue                     # tracker history differs (id switch): not comparable
            np.testing.assert_allclose(h.xy, ref.xy, atol=1e-3)
            np.testing.assert_allclose(e["pred"], model.predict(ref, e["k1"]), atol=1e-2)
            checked += 1
            break
    print(f"\n{kind}: {checked} predictions compared, {len(res.log)} logged")
    assert checked >= 100, checked


def test_tracking_metrics_perfect_and_switch():
    from tatrack.data.xml_reader import Segment
    from tatrack.rm2.metrics import count_metrics, gt_by_frame, tracking_metrics
    n = 6
    s = Segment("S", 3, 0, np.arange(1, n + 1), np.arange(n) * 10.0 + 50, np.full(n, 50.0),
                np.full(n, 20.0), np.full(n, 20.0), np.zeros(n, bool))
    gt = gt_by_frame([s])
    box = lambda f: [f, 0, 50 + 10 * (f - 1) - 10, 40, 50 + 10 * (f - 1) + 10, 60]
    perfect = np.array([[b[0], 7, *b[2:]] for b in map(box, range(1, n + 1))], dtype=float)
    m = tracking_metrics(perfect, gt, list(range(1, n + 1)), NOREG, 0.5, True)
    assert m["IDF1"] == pytest.approx(1.0) and m["IDSW"] == 0
    switch = perfect.copy()
    switch[3:, 1] = 8
    m2 = tracking_metrics(switch, gt, list(range(1, n + 1)), NOREG, 0.5, True)
    assert m2["IDSW"] == 1 and m2["IDF1"] < 1
    # evaluated frames only: dropping frame 4 from evaluation removes nothing else
    m3 = tracking_metrics(perfect, gt, [1, 2, 3, 5, 6], NOREG, 0.5, True)
    assert m3["n_gt_dets"] == 5
    cm = count_metrics(10, [{"via_fill": True, "reconnected": False}, {"via_fill": False, "reconnected": True}])
    assert cm["dC"] == -8 and cm["n_count_fill_never_reconnected"] == 1 and cm["E_pct"] == pytest.approx(80)


def _down_track(n_frames, lost, last_det):
    """Object moving down 10 px/frame from y=200; frames in `lost` masked; detections until last_det."""
    mask = np.ones(n_frames, dtype=np.uint8)
    mask[[f - 1 for f in lost]] = 0
    dets = np.array([[f, *_box(300, 200 + 10 * (f - 1))] for f in range(1, last_det + 1)], dtype=np.float32)
    return dets, mask


def test_deferred_count_drops_fill_count_without_reconnection():
    from tatrack.rm2.metrics import count_metrics
    # line y=255 crossed during masked frames 6-9; the object then disappears (no more detections)
    dets, mask = _down_track(15, [6, 7, 8, 9], last_det=5)
    res = run_sequence(dets, mask, 1, [(1, 15)], 255.0, NOREG, config="kf", track_cfg=TC,
                       kf_consts=KC, kf_q=1.0)
    m = count_metrics(1, res.counts)
    assert m["C_hat"] == 1 and m["n_count_fill_never_reconnected"] == 1
    assert m["C_hat_deferred"] == 0 and m["dC_deferred"] == -1 and m["E_pct_deferred"] == pytest.approx(100)


def test_deferred_count_keeps_fill_count_with_reconnection():
    from tatrack.rm2.metrics import count_metrics
    dets, mask = _down_track(15, [6, 7, 8, 9], last_det=15)   # detections resume at frame 10
    res = run_sequence(dets, mask, 1, [(1, 15)], 255.0, NOREG, config="kf", track_cfg=TC,
                       kf_consts=KC, kf_q=1.0)
    m = count_metrics(1, res.counts)
    assert m["n_count_fill"] == 1 and m["n_count_fill_reconnected"] == 1
    assert m["C_hat_deferred"] == m["C_hat"] == 1 and m["dC_deferred"] == 0


def test_add_deferred_dataframe_matches_dict():
    import pandas as pd
    from tatrack.rm2.metrics import add_deferred, count_metrics
    counts = [{"via_fill": True, "reconnected": False}, {"via_fill": True, "reconnected": True},
              {"via_fill": False, "reconnected": True}]
    m = count_metrics(4, counts)
    df = add_deferred(pd.DataFrame([{k: m[k] for k in ("C", "C_hat", "n_count_fill",
                                                        "n_count_fill_never_reconnected")}]))
    for k in ("C_hat_deferred", "dC_deferred", "E_pct_deferred", "n_count_obs", "n_count_fill_reconnected"):
        assert df[k].iloc[0] == pytest.approx(m[k])


def test_segment_line_matches_horizontal_rule_and_zones():
    from tatrack.track.run import Zones, segment_crosses
    a, b = (0, 255), (1000, 255)
    for p0, p1 in [((300, 250), (300, 260)), ((300, 260), (300, 250)), ((300, 250), (300, 254)),
                   ((300, 255), (300, 260)), ((300, 254.9), (300, 255))]:
        assert segment_crosses(p0, p1, a, b, None) == crosses(p0, p1, 255, NOREG, True)
    assert not segment_crosses((1200, 250), (1200, 260), a, b, None)      # outside the A-B segment
    z = Zones(polygons=[[(250, 200), (350, 200), (350, 300), (250, 300)]])
    assert not segment_crosses((300, 250), (300, 260), a, b, z)
    assert z.contains(np.array([300, 10]), np.array([250, 10])).tolist() == [True, False]


def test_slanted_line_and_recorder_same_counts():
    dets = np.array([[f, *_box(300 + 5 * f, 200 + 10 * (f - 1))] for f in range(1, 16)], dtype=np.float32)
    mask = np.ones(15, dtype=np.uint8)
    events = []
    r_h = run_sequence(dets, mask, 1, [(1, 15)], 255.0, NOREG, config="kf", track_cfg=TC, kf_consts=KC, kf_q=1.0)
    r_s = run_sequence(dets, mask, 1, [(1, 15)], ((0, 255), (2000, 255)), NOREG, config="kf", track_cfg=TC,
                       kf_consts=KC, kf_q=1.0, recorder=events.append)
    assert r_h.c_hat == r_s.c_hat == 1 and len(events) == 15
    assert sum(len(e["new_counts"]) for e in events) == 1 and events[-1]["n_counted"] == 1


def test_prototype_panel_rule():
    import pandas as pd
    from tatrack.rm2.select_panel import choose, panel_scores
    rule = load_config("configs/select.yaml")["prototype_panel"]
    rows = []
    for cfg, idf1, sw in (("lstm", 0.80, 50), ("tlstm", 0.79, 40), ("kf", 0.99, 0)):
        for p, lv in (("ge", "heavy"), ("random", "light"), ("none", "none")):
            for seq in ("a", "b"):
                for seed in (0, 1):
                    v = 0.0 if p == "none" else idf1          # L = 0 must not count
                    rows.append({"config": cfg, "pattern": p, "level": lv, "seq": seq, "seed": seed,
                                 "IDF1": v, "IDSW": sw})
    s = panel_scores(pd.DataFrame(rows), rule)
    assert set(s["config"]) == {"lstm", "tlstm"} and (s["n_conditions"] == 2).all()
    r = choose(s, rule)
    assert r["config"] == "lstm" and not r["tie_break_applied"]           # 0.01 >= 0.005
    rule2 = {**rule, "tie_idf1": 0.02}
    r2 = choose(s, rule2)
    assert r2["config"] == "tlstm" and r2["tie_break_applied"]           # tie -> smaller IDSW total


def test_id_switch_events_match_trackeval_idsw(data_cfg, dataset_available):
    """Switch events used for the video labels must count exactly the TrackEval CLEAR IDSW."""
    from tatrack.data.frames import annotated_blocks
    from tatrack.rm1.evaluate import load_split
    from tatrack.rm2.metrics import gt_by_frame, id_switch_events, tracking_metrics
    from tatrack.sim.mask import make_mask
    from tatrack.track.detect import load_detections
    from tatrack.data.xml_reader import read_sequence
    from tatrack.data.split import xml_path
    det = load_config("configs/detector.yaml")
    sim = load_config("configs/sim.yaml")
    for name in ("MVI_39861", "MVI_20012"):
        seq = read_sequence(xml_path(data_cfg, name), flag_rule="center_inside", drop_flagged=False)
        sd = next(s for s in load_split(data_cfg, "val") if s.name == name)
        mask = make_mask(sim, name, sd.T, "ge", "heavy", 0)
        blocks = annotated_blocks(seq, data_cfg["frame_coverage"])
        res = run_sequence(load_detections(det, name), mask, sd.first, blocks, 250.0, seq.ignored_regions,
                           config="default", track_cfg=TC, kf_consts=KC, kf_q=1.0)
        frames = [f for a, b in blocks for f in range(a, b + 1) if mask[f - sd.first]]
        gt = gt_by_frame(seq.segments)
        m = tracking_metrics(res.outputs, gt, frames, seq.ignored_regions, 0.5, True)
        ev = id_switch_events(res.outputs, gt, frames, seq.ignored_regions, 0.5, True)
        assert len(ev) == m["IDSW"] and m["IDSW"] > 0
        assert all(e["old_id"] != e["new_id"] for e in ev)
