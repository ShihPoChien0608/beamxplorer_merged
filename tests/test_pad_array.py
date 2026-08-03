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


def _centres(polys):
    return {tuple(np.round((np.asarray(p, float).min(0) + np.asarray(p, float).max(0)) / 2.0, 6))
            for p in polys}


def test_skip_center_leaves_a_hole_without_moving_the_other_pads():
    """The 3x3 ring: 8 pads around a device in the middle. The survivors must keep the exact
    positions they had in the full grid -- a hole that re-flows the lattice would shift every
    pad a device is already routed to."""
    full = tp.pad_array(3, 3, pad=150.0, gap=100.0)
    ring = tp.pad_array(3, 3, pad=150.0, gap=100.0, skip_center=True)
    assert len(ring) == 8
    missing = _centres(full) - _centres(ring)
    assert len(missing) == 1
    # the omitted cell is the middle one (row 1, col 1 of the row-major full grid)
    assert missing == _centres([full[4]])
    assert _centres(ring) == _centres(full) - _centres([full[4]])


def test_skip_takes_explicit_cells_and_negative_indices():
    full = tp.pad_array(3, 3, pad=150.0, gap=100.0)
    a = tp.pad_array(3, 3, pad=150.0, gap=100.0, skip=[(0, 0), (-1, -1)])
    assert len(a) == 7
    assert _centres(full) - _centres(a) == _centres([full[0], full[8]])


def test_skip_is_idempotent_when_a_cell_is_named_twice():
    a = tp.pad_array(3, 3, skip=[(1, 1), (1, 1)], skip_center=True)
    assert len(a) == 8


def test_skip_out_of_range_raises_rather_than_silently_doing_nothing():
    """A skip that misses is invisible until the mask is written -- and then it is metal
    where the operator wanted a hole."""
    with pytest.raises(ValueError, match="outside a 3x3"):
        tp.pad_array(3, 3, skip=[(3, 0)])
    with pytest.raises(ValueError, match="outside a 3x3"):
        tp.pad_array(3, 3, skip=[(0, -4)])


def test_skip_center_refuses_an_even_side():
    """A 4x4 has no centre cell; picking one of the four middle pads would be a confident
    wrong answer."""
    with pytest.raises(ValueError, match="no single centre cell"):
        tp.pad_array(4, 4, skip_center=True)
    with pytest.raises(ValueError, match="no single centre cell"):
        tp.pad_array(3, 4, skip_center=True)


def test_skip_survives_centering_and_export(tmp_path):
    from beamxplorer._gdswrite import read_gds
    f = tmp_path / "ring.gds"
    a = tp.pad_array(3, 3, pad=150.0, gap=100.0, centered=True, skip_center=True)
    # centring uses the FULL extent, so the ring stays centred on the origin despite the hole
    allpts = np.vstack(a)
    assert (allpts.min(0) + allpts.max(0)) / 2.0 == pytest.approx([0.0, 0.0])
    tp.export(a, gds_path=str(f), layer=7)
    assert len(read_gds(str(f))) == 8


def test_pad_array_exports_to_gds(tmp_path):
    from beamxplorer._gdswrite import read_gds
    f = tmp_path / "pads.gds"
    tp.export(tp.pad_array(2, 3, pad=150.0, gap=100.0), gds_path=str(f), layer=7)
    recs = read_gds(str(f))
    assert len(recs) == 6 and {r[0] for r in recs} == {7}
