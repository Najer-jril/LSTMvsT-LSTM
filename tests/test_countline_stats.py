import numpy as np

from tatrack.data.countline import first_crossing_ages, select_line
from tatrack.data.stats import n_windows, zero_accel_runs
from tatrack.data.xml_reader import Segment

CFG = {"y_min_frac": 0.3, "y_max_frac": 0.7, "row_step_px": 1, "exclude_ignored": True}


def _seg(vid, frames, cx, cy, part=0):
    n = len(frames)
    return Segment("SYN", vid, part, np.asarray(frames), np.asarray(cx, float),
                   np.asarray(cy, float), np.ones(n), np.ones(n), np.zeros(n, bool))


def test_n_windows():
    assert n_windows(49, 25, 25, 5) == 0
    assert n_windows(50, 25, 25, 5) == 1
    assert n_windows(54, 25, 25, 5) == 1
    assert n_windows(55, 25, 25, 5) == 2
    assert n_windows(np.array([10, 150]), 75, 75, 5).tolist() == [0, 1]


def test_zero_accel_runs():
    s = _seg(1, range(7), [0, 1, 2, 3, 5, 6, 7], [0] * 7)
    z, total, runs = zero_accel_runs(s, 0.05)
    # second differences: 0 0 1 -1 0
    assert (z, total, runs) == (3, 5, [2, 1])


def test_select_line_most_crossed_row():
    # image height 100 -> rows 30..70; vehicles 1,2 cross y in (40, 60], vehicle 3 in (55, 65]
    segs = [_seg(1, [0, 1], [5, 5], [40, 60]),
            _seg(2, [0, 1, 2], [5, 5, 5], [40, 50, 60]),
            _seg(3, [0, 1], [5, 5], [55, 65])]
    line = select_line(segs, 100, np.zeros((0, 4)), CFG)
    assert line.n_vehicles == 3
    assert 56 <= line.y <= 60
    assert line.y == 56   # tie-break: closest to middle (50), then smaller y


def test_select_line_skips_ignored_region():
    segs = [_seg(1, [0, 1], [5, 5], [40, 60]), _seg(2, [0, 1], [500, 500], [55, 65])]
    regions = np.array([[0, 0, 10, 100]], dtype=float)   # covers vehicle 1 crossing
    line = select_line(segs, 100, regions, CFG)
    assert line.n_vehicles == 1 and 56 <= line.y <= 65


def test_vehicle_counted_once_and_age():
    segs = [_seg(1, [10, 11, 12, 13], [5] * 4, [40, 60, 40, 60])]
    line = select_line(segs, 100, np.zeros((0, 4)), CFG)
    assert line.n_vehicles == 1
    ages = first_crossing_ages(segs, 50, np.zeros((0, 4)), True)
    assert ages == {1: 1}
