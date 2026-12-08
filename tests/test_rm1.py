import numpy as np
import pytest
import scipy.linalg

from tatrack.config import load_config
from tatrack.data.xml_reader import Segment
from tatrack.motion.base import History
from tatrack.motion.cv import CVModel, ls_velocity
from tatrack.motion.kf import BatchKF, KFModel, extrapolate
from tatrack.rm1.evaluate import (GapSet, SeqData, build_gapset, errors, handler_counts,
                                  kf_posteriors, predict_interp, predict_kf)
from tatrack.rm1.gaps import Gap, in_common_set, segment_gaps

KF_CONSTS = load_config("configs/motion.yaml")["kf"]["bytetrack"]


def _seg(frames, cx, cy, w=None, h=None):
    n = len(frames)
    w = np.full(n, 20.0) if w is None else np.asarray(w, float)
    h = np.full(n, 40.0) if h is None else np.asarray(h, float)
    return Segment("SYN", 1, 0, np.asarray(frames), np.asarray(cx, float), np.asarray(cy, float),
                   w, h, np.zeros(n, bool))


# ---- gaps ------------------------------------------------------------------------------

def test_gap_extraction_rules():
    n = 12
    seg = _seg(np.arange(10, 10 + n), np.arange(n) * 2.0, np.zeros(n))
    rec = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0], bool)
    gaps = segment_gaps(0, seg, rec, 0.05)
    # leading run (not born) and trailing run (no GT after) are not gaps
    assert [(g.t_l, g.k, g.age) for g in gaps] == [(12, 2, 2), (17, 1, 7)]
    assert all(g.linear for g in gaps)          # constant velocity -> linear


def test_turn_label_and_unknown():
    seg = _seg(np.arange(8), [0, 1, 2, 3, 5, 7, 9, 11], np.zeros(8))
    rec = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    (g,) = segment_gaps(0, seg, rec, 0.05)
    assert g.linear is False                    # acceleration at frame 3
    rec2 = np.array([1, 0, 1, 1, 1, 1, 1, 1], bool)
    (g2,) = segment_gaps(0, seg, rec2, 0.05)
    assert g2.linear is None                    # t_l is the first frame: no t_l - 1


def test_common_set():
    cfg = {"common_gap_set": {"min_age": 75, "max_k_plus_1": 75}}
    assert in_common_set(Gap(0, 0, 74, 75, True), cfg)
    assert not in_common_set(Gap(0, 0, 75, 75, True), cfg)
    assert not in_common_set(Gap(0, 0, 3, 74, True), cfg)


def test_handler_counts_priority():
    gaps = [Gap(0, 0, 3, 10, True), Gap(0, 0, 30, 100, True), Gap(0, 0, 3, 100, True),
            Gap(0, 0, 80, 100, True)]
    assert handler_counts(gaps, 25, 25, 75) == {"model": 1, "fallback_H": 1, "fallback_F": 1}


# ---- metrics ---------------------------------------------------------------------------

def test_errors_ade_fde_normalized():
    gt = np.zeros((1, 4, 2))
    gt[0, :, 0] = [1, 2, 3, np.nan]
    h = np.array([[10.0, 10, 20, np.nan]])
    gs = GapSet([Gap(0, 0, 2, 80, True)], np.array([2]), np.array([80]), np.array([1.0]), gt, h)
    pred = gt.copy()
    pred[0, :3, 1] = [1, 3, 4]
    e = errors(pred, gs)
    assert e["ade_px"][0] == pytest.approx(2.0) and e["ade_n"][0] == pytest.approx(0.2)
    assert e["fde_px"][0] == pytest.approx(4.0) and e["fde_n"][0] == pytest.approx(0.2)


def test_interp_hits_endpoints():
    n = 10
    seg = _seg(np.arange(n), np.arange(n) ** 2.0, np.zeros(n))
    sd = SeqData("SYN", [seg], 0, n)
    gs = build_gapset(sd, [Gap(0, 3, 3, 4, False)], 6)
    p = predict_interp(sd, gs, 6)
    np.testing.assert_allclose(p[0, 3], [49, 0])            # frame t_l + k + 1 = 7
    np.testing.assert_allclose(p[0, 1], [9 + 2 / 4 * 40, 0])
    assert errors(p, gs)["fde_px"][0] == pytest.approx(0)


# ---- CV --------------------------------------------------------------------------------

def test_cv_least_squares_with_gaps():
    t = np.array([1, 2, 4, 7, 8])
    xy = np.stack([3.0 * t + 1, -2.0 * t], 1)
    np.testing.assert_allclose(ls_velocity(t, xy, 5), [3, -2])
    m = CVModel(3)
    p = m.predict(History(t, xy), 2)
    np.testing.assert_allclose(p, [[28, -18], [31, -20]])
    np.testing.assert_allclose(ls_velocity(t[:1], xy[:1], 5), [0, 0])


# ---- KF --------------------------------------------------------------------------------

class RefKF:
    """Single-track reference written like ultralytics KalmanFilterXYAH (scipy cho_solve)."""

    def __init__(self, q):
        self.q = q
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1
        self.H = np.eye(4, 8)
        self.wp, self.wv = 1 / 20, 1 / 160

    def initiate(self, m):
        std = [2 * self.wp * m[3], 2 * self.wp * m[3], 1e-2, 2 * self.wp * m[3],
               10 * self.wv * m[3], 10 * self.wv * m[3], 1e-5, 10 * self.wv * m[3]]
        return np.r_[m, np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean, cov):
        std = np.r_[[self.wp * mean[3], self.wp * mean[3], 1e-2, self.wp * mean[3]],
                    [self.wv * mean[3], self.wv * mean[3], 1e-5, self.wv * mean[3]]]
        return self.F @ mean, self.F @ cov @ self.F.T + self.q * np.diag(np.square(std))

    def update(self, mean, cov, z):
        std = [self.wp * mean[3], self.wp * mean[3], 1e-1, self.wp * mean[3]]
        pm, pc = self.H @ mean, self.H @ cov @ self.H.T + np.diag(np.square(std))
        c, low = scipy.linalg.cho_factor(pc, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve((c, low), (cov @ self.H.T).T, check_finite=False).T
        return mean + (z - pm) @ K.T, cov - K @ pc @ K.T


def _track(seed=0, n=40):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.choice(np.arange(5, 5 + 3 * n), n, replace=False))
    xy = np.stack([2.0 * t + rng.normal(0, 1, n), 100 - t + rng.normal(0, 1, n)], 1)
    wh = np.stack([30 + rng.normal(0, 1, n), 50 + rng.normal(0, 1, n)], 1)
    return History(t, xy, wh)


@pytest.mark.parametrize("q", [0.125, 1.0, 64.0])
def test_kf_matches_reference_gap_aware(q):
    h = _track()
    ref = RefKF(q)
    z = np.concatenate([h.xy, h.wh[:, :1] / h.wh[:, 1:], h.wh[:, 1:]], 1)
    mean, cov = ref.initiate(z[0])
    for i in range(1, len(h.t)):
        for _ in range(h.t[i] - h.t[i - 1]):       # predict once per elapsed frame
            mean, cov = ref.predict(mean, cov)
        mean, cov = ref.update(mean, cov, z[i])
    expect = mean[:2] + np.arange(1, 6)[:, None] * mean[4:6]
    got = KFModel(q, KF_CONSTS).predict(h, 5)
    np.testing.assert_allclose(got, expect, rtol=1e-7, atol=1e-6)


def test_kf_model_equals_sequence_pass():
    """Per-history KFModel (tracker path) == whole-sequence posterior pass (evaluator path)."""
    n = 60
    rng = np.random.default_rng(1)
    seg = _seg(np.arange(100, 100 + n), np.cumsum(rng.normal(2, 1, n)), np.cumsum(rng.normal(0, 1, n)),
               30 + rng.normal(0, 1, n), 50 + rng.normal(0, 1, n))
    mask = (rng.random(n + 10) > 0.3).astype(np.uint8)
    mask[[0, 10, 30]] = 1
    sd = SeqData("SYN", [seg], 100, n + 10)
    rec = mask[:n].astype(bool)
    gaps = [g for g in segment_gaps(0, seg, rec, 0.05)]
    assert gaps
    gs = build_gapset(sd, gaps, 8)
    qs = [0.5, 4.0]
    kf = BatchKF(KF_CONSTS)
    post = kf_posteriors(sd, mask, qs, kf)
    for qi, q in enumerate(qs):
        a = predict_kf(post, sd, gs, qi, len(qs), 8)
        hs = []
        for g in gaps:
            il = g.t_l - 100
            sel = np.flatnonzero(rec[:il + 1])
            hs.append(History(seg.frames[sel], np.stack([seg.cx[sel], seg.cy[sel]], 1),
                              np.stack([seg.w[sel], seg.h[sel]], 1)))
        b = KFModel(q, KF_CONSTS).predict_batch(hs, 8)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-8)


def test_extrapolate_constant_velocity():
    mean = np.array([[1.0, 2, 0.5, 40, 3, -1, 0, 0]])
    np.testing.assert_allclose(extrapolate(mean, 3)[0], [[4, 1], [7, 0], [10, -1]])


# ---- selection -------------------------------------------------------------------------

def test_aggregate_median_seed_mean_then_mean():
    import pandas as pd
    from tatrack.rm1.select import aggregate
    rows = []
    # cand a: seq medians per seed; seq1 seeds (1, 3) -> 2; seq2 seeds (4, 4) -> 4; cond2 seq1 -> 6
    for cond, seq, seed, v in [("c1", "s1", 0, 1), ("c1", "s1", 1, 3), ("c1", "s2", 0, 4),
                               ("c1", "s2", 1, 4), ("c2", "s1", 0, 6)]:
        rows.append({"cand": "a", "pattern": cond, "level": "x", "seq": seq, "seed": seed, "ade_n": v})
    rows.append({"cand": "b", "pattern": "c1", "level": "x", "seq": "s1", "seed": 0, "ade_n": float("nan")})
    rows.append({"cand": "b", "pattern": "c1", "level": "x", "seq": "s2", "seed": 0, "ade_n": 1.0})
    s = aggregate(pd.DataFrame(rows), "ade_n").set_index("cand")
    assert s.loc["a", "ade_n"] == pytest.approx((2 + 4 + 6) / 3)
    assert s.loc["b", "ade_n"] == pytest.approx(1.0) and s.loc["b", "n_cells"] == 1


def test_select_picks_minimum_and_notes_missing_runs(tmp_path):
    import pandas as pd
    from tatrack.rm1.select import select
    key = {"pattern": "uniform", "level": "light", "seq": "s", "seed": 0}
    base = [{**key, "cand": c, "ade_n": v} for c, v in
            [("cv_w2", 0.3), ("cv_w5", 0.2), ("kf_q1", 0.5), ("kf_q4", 0.4), ("interp", 0.1)]]
    pd.DataFrame(base).to_csv(tmp_path / "rm1_baselines.csv", index=False)
    neu = [{**key, "cand": c, "ade_n": v} for c, v in
           [("lstm_H25_F25", 0.25), ("lstm_H75_F75", 0.15), ("tlstm_log_H50_F25", 0.12)]]
    pd.DataFrame(neu).to_csv(tmp_path / "rm1_neural.csv", index=False)
    mc = load_config("configs/motion.yaml")
    sel = select(tmp_path, load_config("configs/select.yaml"), mc)
    assert sel["cv"]["w"] == 5 and sel["kf"]["q_scale"] == 4.0
    assert sel["lstm"]["run"] == "lstm_H75_F75"
    assert (sel["tlstm"]["H"], sel["tlstm"]["F"], sel["tlstm"]["g"]) == (50, 25, "log")
    assert any("1/18" in n for n in sel["notes"]) and any("2/9" in n for n in sel["notes"])


def test_report_builds(tmp_path):
    from tatrack.config import resolve
    res = resolve("reports/phase_e")
    if not (res / "rm1_per_gap.csv.gz").exists():
        pytest.skip("run tatrack.rm1.final first")
    from tatrack.rm1.report import main
    out = tmp_path / "r.html"
    main(["--out", str(out)])
    html = out.read_text()
    assert "/*__DATA__*/null" not in html and "Validasi" in html


def test_neural_stage_end_to_end(data_cfg, dataset_available, tmp_path):
    """Tiny trained LSTM + T-LSTM -> neural stage -> selection on one condition."""
    import copy
    import pandas as pd
    from tatrack.rm1.evaluate import run_neural
    from tatrack.rm1.select import select
    from tatrack.train.loop import train
    mc = load_config("configs/motion.yaml")
    mc["train"]["device"] = "cpu"
    runs = tmp_path / "runs"
    for kind, g in (("lstm", None), ("tlstm", "log")):
        train(kind, g, 25, 25, runs / f"{kind}{'_' + g if g else ''}_H25_F25", resume=False,
              data_cfg=data_cfg, motion_cfg=mc, config_paths=["configs/data.yaml"], max_epochs=1, limit=64)
    sc = copy.deepcopy(load_config("configs/sim.yaml"))
    sc["patterns"], sc["levels"], sc["seeds"] = ["ge"], {"heavy": sc["levels"]["heavy"]}, [0]
    rc = load_config("configs/rm1.yaml")
    df, hd = run_neural(data_cfg, sc, rc, mc, runs, 1024.0, "cpu")
    assert set(df["cand"]) == {"lstm_H25_F25", "tlstm_log_H25_F25"}
    assert (df["n"] == df["n_model"] + df["n_fallback_F"]).all()
    assert (df["n_fallback_F"] > 0).any()               # GE heavy has gaps with k + 1 > 25
    assert (hd[["model", "fallback_H", "fallback_F"]].sum(axis=1) > 0).all()
    res = tmp_path / "res"
    res.mkdir()
    df.to_csv(res / "rm1_neural.csv", index=False)
    key = {"pattern": "ge", "level": "heavy", "seq": "x", "seed": 0}
    pd.DataFrame([{**key, "cand": c, "ade_n": 1.0} for c in ("cv_w2", "kf_q1024", "interp")]).to_csv(
        res / "rm1_baselines.csv", index=False)
    sel = select(res, load_config("configs/select.yaml"), mc)
    assert sel["lstm"]["run"] == "lstm_H25_F25" and sel["tlstm"]["g"] == "log"



@pytest.mark.parametrize("ref_ade,expect", [(0.1009, "lstm_H75_F75"), (0.1010, "lstm_H25_F25"), (0.102, "lstm_H25_F25")])
def test_tie_rule_prefers_h75f75_within_one_percent(ref_ade, expect):
    import pandas as pd
    from tatrack.rm1.select import RUN_RE, pick_family
    df = pd.DataFrame({"cand": ["lstm_H25_F25", "lstm_H50_F50", "lstm_H75_F75"], "ade_n": [0.100, 0.105, ref_ade]})
    df = pd.concat([df, df["cand"].str.extract(RUN_RE)], axis=1)
    e = pick_family(df, "ade_n", load_config("configs/select.yaml")["tie_rule"])
    assert e["run"] == expect and e["best_run"] == "lstm_H25_F25"
    assert e["tie_rule_applied"] == (expect == "lstm_H75_F75")
    assert e["rel_diff"] == pytest.approx((ref_ade - 0.1) / 0.1)


def test_tie_rule_tlstm_reference_is_better_g_at_h75f75():
    import pandas as pd
    from tatrack.rm1.select import RUN_RE, pick_family
    df = pd.DataFrame({"cand": ["tlstm_log_H25_F50", "tlstm_log_H75_F75", "tlstm_inv_H75_F75"],
                       "ade_n": [0.200, 0.210, 0.2015]})
    df = pd.concat([df, df["cand"].str.extract(RUN_RE)], axis=1)
    e = pick_family(df, "ade_n", load_config("configs/select.yaml")["tie_rule"])
    assert e["reference_run"] == "tlstm_inv_H75_F75" and e["run"] == "tlstm_inv_H75_F75" and e["g"] == "inv"


def test_coverage_from_handlers_and_stats(tmp_path):
    import json as _json
    import pandas as pd
    from tatrack.rm1.select import coverage
    key = {"pattern": "ge", "level": "heavy", "seq": "s", "seed": 0}
    pd.DataFrame([{**key, "cand": "lstm_H25_F25", "model": 8, "fallback_H": 2, "fallback_F": 0},
                  {**key, "cand": "lstm_H75_F25", "model": 3, "fallback_H": 6, "fallback_F": 1}]).to_csv(
        tmp_path / "rm1_handlers.csv", index=False)
    st = tmp_path / "s.json"
    st.write_text(_json.dumps({"val": {"count_line_age": {"pct_age_below": {"25": 30.0, "75": 70.0}}}}))
    cov = coverage(tmp_path, {"coverage_H": [25, 75]}, st)
    assert cov[25] == {"gaps_pct": pytest.approx(80.0), "crossings_pct": pytest.approx(70.0)}
    assert cov[75] == {"gaps_pct": pytest.approx(40.0), "crossings_pct": pytest.approx(30.0)}
