"""The pad-array generator: a regular grid of square contact pads (150 um / 100 um)."""
from __future__ import annotations

import numpy as np
import pytest

from beamxplorer.electrodes import testpattern as tp


def _extent(poly):
    a = np.asarray(poly, float)
    return a.min(0), a.max(0)


def test_pad_array_count_size_and_pitch():
    a = tp.pad_array(3, 4, pad=150.0, gap=100.0)
    assert len(a) == 12                                   # rows * cols, row-major
    mn, mx = _extent(a[0])
    assert (mx - mn) == pytest.approx([150.0, 150.0])     # 150 um pad side
    # pitch = pad + gap = 250, between adjacent columns and adjacent rows
    assert a[1][0][0] - a[0][0][0] == pytest.approx(250.0)
    assert a[4][0][1] - a[0][0][1] == pytest.approx(250.0)   # cols=4 -> index 4 = row 1


def test_pad_array_pitch_overrides_gap():
    a = tp.pad_array(1, 2, pad=100.0, pitch=300.0)
    assert a[1][0][0] - a[0][0][0] == pytest.approx(300.0)


def test_pad_array_centered_on_the_origin():
    a = tp.pad_array(2, 2, pad=150.0, gap=100.0, centered=True)
    allpts = np.vstack(a)
    cen = (allpts.min(0) + allpts.max(0)) / 2.0
    assert cen == pytest.approx([0.0, 0.0])


def test_pad_array_degenerate_is_empty():
    assert tp.pad_array(0, 5) == []
    assert tp.pad_array(3, 0) == []


def test_pad_array_exports_to_gds(tmp_path):
    from beamxplorer._gdswrite import read_gds
    f = tmp_path / "pads.gds"
    tp.export(tp.pad_array(2, 3, pad=150.0, gap=100.0), gds_path=str(f), layer=7)
    recs = read_gds(str(f))
    assert len(recs) == 6 and {r[0] for r in recs} == {7}
