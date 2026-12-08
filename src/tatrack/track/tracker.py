"""Gap-aware ByteTrack derived from ultralytics BYTETracker (8.4.194).

Differences from the original (brief §7):
- The frame counter is the original frame index; masked frames do not call the tracker.
- Lost tracks older than max_lost_frames are removed BEFORE association, and removed tracks
  never stay in the lost list (v1 bug: merge_track_pools kept them for one more frame).
- Gap-aware configs predict the KF once per elapsed frame (process noise x q).
- cv / lstm / tlstm replace only the position used for association and counting; box size
  and the KF state come from the KF. The KF itself never sees model positions.
- Positions on lost (masked) frames are "fills": used for counting, never written to the
  output and never added to a model's history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from tatrack.motion.base import History, MotionModel

GAP_AWARE = ("kf", "cv", "lstm", "tlstm")


class QKalmanXYAH(KalmanFilterXYAH):
    """ultralytics KalmanFilterXYAH with process noise multiplied by q."""

    def __init__(self, q: float, consts: dict):
        super().__init__()
        self.q = q
        self.a_pos, self.a_vel = consts["aspect_pos_std"], consts["aspect_vel_std"]

    def _motion_cov(self, h: np.ndarray) -> np.ndarray:
        wp, wv = self._std_weight_position, self._std_weight_velocity
        std = np.stack([wp * h, wp * h, np.full_like(h, self.a_pos), wp * h,
                        wv * h, wv * h, np.full_like(h, self.a_vel), wv * h], axis=-1)
        cov = np.zeros(h.shape + (8, 8))
        idx = np.arange(8)
        cov[..., idx, idx] = self.q * std ** 2
        return cov

    def predict(self, mean, covariance):
        cov_q = self._motion_cov(np.asarray(mean[3]))     # noise from the prior height, as ultralytics
        return mean @ self._motion_mat.T, self._motion_mat @ covariance @ self._motion_mat.T + cov_q

    def multi_predict(self, mean, covariance):
        cov_q = self._motion_cov(mean[:, 3])
        return mean @ self._motion_mat.T, self._motion_mat @ covariance @ self._motion_mat.T + cov_q


class GapTrack(STrack):
    """STrack with an observation history, a position override and a counting path."""

    def __init__(self, xywh, score, cls):
        super().__init__(xywh, score, cls)
        self.pos_override = None      # (cx, cy) used instead of the KF position until the next update
        self.obs_t: list[int] = []
        self.obs_xy: list[np.ndarray] = []
        self.obs_wh: list[np.ndarray] = []
        self.pred_frame = 0           # frame of the last KF predict / activation / update
        self.matched_frames: list[int] = []
        self.handler = None           # who produced the last position: model / fallback_H / fallback_F / kf

    # -- observations --------------------------------------------------------------------
    def _observe(self, tlwh: np.ndarray, frame: int) -> None:
        self.obs_t.append(frame)
        self.obs_xy.append(tlwh[:2] + tlwh[2:] / 2)
        self.obs_wh.append(tlwh[2:].copy())
        self.matched_frames.append(frame)
        self.pred_frame = frame
        self.pos_override = None

    def history(self) -> History:
        return History(np.asarray(self.obs_t), np.asarray(self.obs_xy), np.asarray(self.obs_wh))

    def activate(self, kalman_filter, frame_id):
        super().activate(kalman_filter, frame_id)
        self._observe(np.asarray(self._tlwh, dtype=float), frame_id)

    def re_activate(self, new_track, frame_id, new_id=False):
        super().re_activate(new_track, frame_id, new_id)
        self._observe(np.asarray(new_track.tlwh, dtype=float), frame_id)

    def update(self, new_track, frame_id):
        super().update(new_track, frame_id)
        self._observe(np.asarray(new_track.tlwh, dtype=float), frame_id)

    @property
    def tlwh(self) -> np.ndarray:
        ret = super().tlwh
        if self.pos_override is not None and self.mean is not None:
            ret[:2] = np.asarray(self.pos_override) - ret[2:] / 2
        return ret


@dataclass
class FrameFills:
    """Fill positions produced during one tracker call: track_id -> [(frame, x, y)]."""
    fills: dict = field(default_factory=dict)


class GapByteTracker(BYTETracker):
    track_class = GapTrack

    def __init__(self, bt_cfg: dict, config: str, max_lost: int, kf_consts: dict, kf_q: float,
                 model: MotionModel | None = None):
        args = SimpleNamespace(**bt_cfg, track_buffer=max_lost)
        self.config = config
        self.kf_consts, self.kf_q = kf_consts, kf_q
        self.model = model
        self.first_frame = None
        super().__init__(args)
        self.last_fills: dict[int, list[tuple[int, float, float]]] = {}
        self.last_positions: dict[int, tuple[float, float]] = {}
        self.log: list | None = None      # set to [] to record model predictions (consistency test)

    def get_kalmanfilter(self):
        if self.config == "default":
            return KalmanFilterXYAH()
        return QKalmanXYAH(self.kf_q, self.kf_consts)

    # -- one received frame ----------------------------------------------------------------
    def step(self, dets: np.ndarray, frame: int) -> np.ndarray:
        """dets: (N, 5) x1, y1, x2, y2, conf. Returns (M, 8) x1, y1, x2, y2, id, score, cls, idx."""
        if self.first_frame is None:
            self.first_frame = frame
        self.last_fills = {}
        self._drop_stale(frame)                       # BEFORE association
        self.frame_id = frame - 1                     # BYTETracker.update increments it
        out = self.update(_Boxes(dets))
        self.lost_stracks = [t for t in self.lost_stracks if t.state == TrackState.Lost]
        return out

    def _drop_stale(self, frame: int) -> None:
        keep = []
        for t in self.lost_stracks:
            if frame - t.end_frame > self.max_frames_lost:
                t.mark_removed()
                self.removed_stracks.append(t)
            else:
                keep.append(t)
        self.lost_stracks = keep

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        # ultralytics confirms a new track immediately only on frame 1; here: on the tracker's first frame
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.args.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            if self.frame_id == self.first_frame:
                track.is_activated = True
            activated.append(track)

    # -- prediction ------------------------------------------------------------------------
    def multi_predict(self, tracks):
        if not tracks:
            return
        if self.config == "default":
            STrack.multi_predict(tracks)
            for t in tracks:
                t.pred_frame = self.frame_id
                t.handler = "kf"
            return
        frame = self.frame_id
        steps = np.array([frame - t.pred_frame for t in tracks])
        kf_path = {t.track_id: [] for t in tracks}
        mean = np.asarray([t.mean for t in tracks], dtype=float)
        cov = np.asarray([t.covariance for t in tracks], dtype=float)
        lost = np.array([t.state != TrackState.Tracked for t in tracks])
        for s in range(1, int(steps.max()) + 1):
            act = steps >= s
            m = mean[act].copy()
            m[lost[act], 7] = 0
            mean[act], cov[act] = self.kalman_filter.multi_predict(m, cov[act])
            for i in np.flatnonzero(act):
                kf_path[tracks[i].track_id].append(mean[i, :2].copy())
        for i, t in enumerate(tracks):
            t.mean, t.covariance = mean[i], cov[i]
            t.pred_frame = frame
            t.handler = "kf"
        if self.config == "kf":
            for i, t in enumerate(tracks):
                self._record(t, frame, steps[i], kf_path[t.track_id])
            return
        self._model_positions(tracks, frame, steps, kf_path)

    def _model_positions(self, tracks, frame, steps, kf_path):
        hists, idx, s_obs = [], [], []
        for i, t in enumerate(tracks):
            k1 = frame - t.obs_t[-1]                    # steps since the last observation
            h = t.history()
            if self.model.can_predict(h, k1):
                hists.append(h)
                idx.append(i)
                s_obs.append(k1)
            else:
                t.handler = "fallback_H" if not self._old_enough(h) else "fallback_F"
        preds = {}
        if hists:
            P = self.model.predict_batch(hists, int(max(s_obs)))
            for j, i in enumerate(idx):
                preds[i] = P[j, :s_obs[j]]
                if self.log is not None:
                    self.log.append({"track": tracks[i].track_id, "frame": frame, "k1": s_obs[j],
                                     "history": hists[j], "pred": preds[i].copy()})
        for i, t in enumerate(tracks):
            if i in preds:
                p = preds[i]
                t.pos_override = p[-1].copy()
                t.handler = "model"
                path = list(p[-steps[i]:])              # positions of the frames since the last call
            else:
                t.pos_override = None
                path = kf_path[t.track_id]
            self._record(t, frame, steps[i], path)

    def _old_enough(self, h: History) -> bool:
        return int(h.t[-1] - h.t[0] + 1) >= getattr(self.model, "H", 0)

    def _record(self, t, frame, n_steps, path):
        """Fills = positions on frames frame - n_steps + 1 .. frame - 1 (all masked)."""
        fills = [(frame - n_steps + 1 + j, float(p[0]), float(p[1])) for j, p in enumerate(path[:-1])]
        if fills:
            self.last_fills[t.track_id] = fills
        self.last_positions[t.track_id] = (float(path[-1][0]), float(path[-1][1]))


class _Boxes:
    """Minimal results object for BYTETracker.update: conf, cls, xywh, boolean indexing."""

    def __init__(self, dets: np.ndarray):
        d = np.asarray(dets, dtype=np.float32).reshape(-1, 5)
        self.conf = d[:, 4]
        self.cls = np.zeros(len(d), dtype=np.float32)
        xy = (d[:, :2] + d[:, 2:4]) / 2
        wh = d[:, 2:4] - d[:, :2]
        self.xywh = np.concatenate([xy, wh], axis=1)
        self._d = d

    def __len__(self):
        return len(self._d)

    def __getitem__(self, m):
        return _Boxes(self._d[m])
