import numpy as np

from tatrack.data.xml_reader import in_regions, read_sequence

XML = """<?xml version="1.0" encoding="utf-8"?>
<sequence name="SYN">
  <sequence_attribute camera_state="stable" sence_weather="sunny"/>
  <ignored_region>
    <box left="0" top="0" width="10" height="10"/>
  </ignored_region>
  {frames}
</sequence>"""


def _frame(n, targets):
    t = "".join(
        f'<target id="{i}"><box left="{l}" top="{tp}" width="{w}" height="{h}"/></target>'
        for i, l, tp, w, h in targets)
    return f'<frame num="{n}"><target_list>{t}</target_list></frame>'


def _write(tmp_path, frames):
    p = tmp_path / "SYN.xml"
    p.write_text(XML.format(frames="".join(frames)))
    return p


def test_center_height_and_gap_split(tmp_path):
    frames = [
        _frame(1, [(1, 100, 200, 20, 40)]),
        _frame(2, [(1, 102, 200, 20, 40)]),
        _frame(3, []),                       # vehicle 1 missing -> new segment
        _frame(4, [(1, 106, 200, 20, 40)]),
    ]
    seq = read_sequence(_write(tmp_path, frames), flag_rule="center_inside", drop_flagged=False)
    assert seq.weather == "sunny"
    assert len(seq.segments) == 2
    a, b = seq.segments
    np.testing.assert_array_equal(a.frames, [1, 2])
    np.testing.assert_allclose(a.cx, [110, 112])
    np.testing.assert_allclose(a.cy, [220, 220])
    np.testing.assert_allclose(a.h, [40, 40])
    assert (a.part, b.part) == (0, 1)
    np.testing.assert_array_equal(b.frames, [4])


def test_ignored_flag_kept_or_dropped(tmp_path):
    frames = [_frame(n, [(1, 0 + 100 * (n == 2), 0, 8, 8)]) for n in (1, 2, 3)]
    p = _write(tmp_path, frames)
    seq = read_sequence(p, flag_rule="center_inside", drop_flagged=False)
    assert len(seq.segments) == 1
    np.testing.assert_array_equal(seq.segments[0].ignored, [True, False, True])
    seq = read_sequence(p, flag_rule="center_inside", drop_flagged=True)
    assert [len(s) for s in seq.segments] == [1]
    assert not seq.segments[0].ignored.any()


def test_in_regions():
    r = np.array([[0, 0, 10, 10], [50, 50, 5, 5]], dtype=float)
    assert in_regions(np.array([5, 52, 20]), np.array([5, 52, 20]), r).tolist() == [True, True, False]
    assert in_regions(np.array([1.0]), np.array([1.0]), np.zeros((0, 4))).tolist() == [False]


def test_frame_coverage_classes(tmp_path):
    from tatrack.data.xml_reader import frame_coverage
    # images 1..8; XML frames 1,2,3(empty),5 -> b={3}, c={4}, a={6,7,8}
    frames = [_frame(1, [(1, 100, 200, 20, 40)]), _frame(2, [(1, 101, 200, 20, 40)]),
              _frame(3, []), _frame(5, [(2, 50, 50, 10, 10)])]
    seq = read_sequence(_write(tmp_path, frames), flag_rule="center_inside", drop_flagged=False)
    cov = frame_coverage(seq, n_images=8, base=1)
    assert (cov.xml_first, cov.xml_last) == (1, 5)
    assert cov.outside_xml.tolist() == [6, 7, 8]
    assert cov.empty_in_xml.tolist() == [3]
    assert cov.missing_mid.tolist() == [4]
