"""Fitting a device shape inside a flake: does ``margin`` mean anything?

Every shape in ``hallbar.py`` is placed by shrinking it until ``_all_inside`` says it fits
with ``margin`` px to spare. That predicate used to PULL each corner ``margin`` px toward
the centroid and then ask whether it was inside -- which quietly answers a different
question. A corner sitting outside the triangle gets dragged in and passes; a corner
hugging an edge passes while violating the margin it was measured against. The test below
pins the corrected meaning: inside, by at least margin, measured to each edge.
"""
from __future__ import annotations

import numpy as np
import pytest

from beamxplorer.electrodes import hallbar as HB

BIG = np.array([[0.0, 0.0], [400.0, 0.0], [200.0, 400.0 * np.sqrt(3) / 2]])
TINY = np.array([[0.0, 0.0], [14.0, 0.0], [7.0, 12.0]])


def _old_all_inside(geom, v, margin):
    """The predicate as it used to be: shrink each corner toward the centroid, then test."""
    cen = np.asarray(v, float).mean(0)

    def inset(pt):
        pt = np.asarray(pt, float)
        dv = cen - pt
        n = np.hypot(*dv)
        return pt + (margin / n) * dv if n > 1e-9 else pt

    for poly in geom["protect"]:
        for corner in poly:
            if not HB._point_in_triangle(inset(corner), v):
                return False
    return True


def _min_edge_distance(pt, v):
    """Signed distance from ``pt`` to the nearest edge of triangle ``v``; negative = outside."""
    pt = np.asarray(pt, float)
    v = np.asarray(v, float)
    cen = v.mean(0)
    out = []
    for i in range(3):
        a = v[i]
        d = v[(i + 1) % 3] - a
        n = np.array([-d[1], d[0]], float)
        n /= np.hypot(*n)
        if np.dot(n, cen - a) < 0:
            n = -n
        out.append(float(np.dot(n, pt - a)))
    return min(out)


# --------------------------------------------------------- the predicate itself

def test_inside_by_is_exact_about_the_margin():
    v = BIG
    cen = v.mean(0)
    assert HB._inside_by(cen, v, 5.0)
    # a point 1px inside an edge satisfies margin=0.5 but not margin=5
    near = (v[0] + v[1]) / 2.0 + np.array([0.0, 1.0])
    assert HB._inside_by(near, v, 0.5)
    assert not HB._inside_by(near, v, 5.0)
    outside = np.array([200.0, -3.0])
    assert not HB._inside_by(outside, v, 0.0)


def test_old_predicate_accepted_a_shape_hanging_out_of_the_flake():
    """REGRESSION, premise half: the bug was real, not theoretical."""
    g = HB.cross_geometry(HB._incentre(TINY), np.array([1.0, 0.0]), 10.05, 6.0)
    corners = [c for poly in g["protect"] for c in poly]
    assert any(_min_edge_distance(c, TINY) < 0 for c in corners), \
        "this cross genuinely pokes out of the triangle"
    assert _old_all_inside(g, TINY, 3.0) is True, "...and the old predicate said it was inside"


def test_all_inside_now_rejects_it():
    """REGRESSION, claim half."""
    g = HB.cross_geometry(HB._incentre(TINY), np.array([1.0, 0.0]), 10.05, 6.0)
    assert HB._all_inside(g, TINY, 3.0) is False


@pytest.mark.parametrize("margin", [3.0, 9.0, 15.0])
def test_every_fitted_corner_really_honours_the_requested_margin(margin):
    """The property the fitters are supposed to guarantee, checked directly."""
    for g in (HB.fit_hall_bar_in_triangle(BIG, n_pairs=2, margin=margin),
              HB.fit_rect_bar_in_triangle(BIG, margin=margin),
              HB.fit_cross_in_triangle(BIG, margin=margin),
              HB.fit_ribbon_in_triangle(BIG, margin=margin),
              HB.fit_corbino_in_triangle(BIG, margin=margin)):
        if g is None:
            continue
        for poly in g["protect"]:
            for c in poly:
                assert _min_edge_distance(c, BIG) >= margin - 1e-6


def test_the_old_predicate_would_have_violated_that_margin():
    """Why the fix costs device size: the bar the old test accepted on this flake sits 0.78px
    from an edge when 9px was asked for. The shrink is the price of the margin being real.
    """
    g = HB.hall_bar_geometry(np.array([200.0, 97.0]), np.array([1.0, 0.0]), 240.0, 80.0,
                             n_pairs=2, arm_w=0.3 * 80, arm_len=0.6 * 80)
    worst = min(_min_edge_distance(c, BIG) for poly in g["protect"] for c in poly)
    assert worst >= 0, "it was inside the flake..."
    assert worst < 9.0, "...but nowhere near the 9px margin it claimed"
    assert _old_all_inside(g, BIG, 9.0) is True
    assert HB._all_inside(g, BIG, 9.0) is False


def test_exact_fit_gives_the_same_bar_once_the_flake_has_the_room():
    """The margin fix shrinks the bar; it does not break the fit. Scale the flake by the same
    ratio and the exact predicate returns the very bar the loose one used to.
    """
    small = HB.fit_hall_bar_in_triangle(BIG, n_pairs=3, aspect=3.0, margin=9.0)
    s = 400.0 * 1.2
    bigger = np.array([[0.0, 0.0], [s, 0.0], [s / 2, s * np.sqrt(3) / 2]])
    grown = HB.fit_hall_bar_in_triangle(bigger, n_pairs=3, aspect=3.0, margin=9.0)
    assert small is not None and grown is not None
    assert abs(small["L"] - 200.0) < 1e-6
    assert abs(grown["L"] - 240.0) < 1e-6, "1.2x flake -> the pre-fix bar, exactly"
    assert abs(grown["W"] - 80.0) < 1e-6


def test_hall_bar_geometry_contract_is_unchanged():
    """The Hall bar itself: L/W, 2 axial current contacts at the ends, 2N transverse."""
    g = HB.hall_bar_geometry(center=[0, 0], direction=[1, 0], L=300, W=100, n_pairs=2)
    assert abs(g["L"] / g["W"] - 3.0) < 1e-6
    cur = [c for c in g["contacts"] if c["kind"] == "current"]
    vol = [c for c in g["contacts"] if c["kind"] == "voltage"]
    assert len(cur) == 2 and len(vol) == 4
    assert len(g["protect"]) == 1 + 4
    assert all(abs(c["width"] - 100.0) < 1e-6 for c in cur), "current spans the full width"
    assert all(c["width"] < 100.0 for c in vol), "voltage arms are narrow"
    assert sorted(round(c["anchor"][0], 1) for c in cur) == [-150.0, 150.0]


def test_arm_spacing_is_honoured_and_clamped():
    tight = HB.hall_bar_geometry([0, 0], [1, 0], L=300, W=100, n_pairs=3, arm_spacing=40)
    assert abs((tight["arm_us"][1] - tight["arm_us"][0]) - 40.0) < 1e-6
    huge = HB.hall_bar_geometry([0, 0], [1, 0], L=300, W=100, n_pairs=3, arm_spacing=1000)
    assert max(abs(u) for u in huge["arm_us"]) < 150.0, "clamped inside the bar"


def test_incentre_and_inradius_are_the_inscribed_circle():
    """The cross and the Corbino are centred here, so it has to be the real thing."""
    c = HB._incentre(BIG)
    r = HB._inradius(BIG)
    assert _min_edge_distance(c, BIG) == pytest.approx(r, abs=1e-6)
    assert r > 0


# ------------------------------------------------- N-terminal rectangle bar

def test_rect_bar_two_terminal_is_the_plain_bar():
    """N=2 (the default) is unchanged: exactly the two full-width current contacts,
    no taps, the bar the only kept poly."""
    g = HB.rect_bar_geometry([0, 0], [1, 0], L=200, W=40)
    kinds = [c["kind"] for c in g["contacts"]]
    assert kinds == ["current", "current"]
    assert all(abs(c["width"] - 40.0) < 1e-6 for c in g["contacts"])
    assert len(g["protect"]) == 1 and g["n_terminals"] == 2


def test_rect_bar_n_terminal_adds_edge_taps_on_one_side():
    """N>2 adds N-2 narrow voltage taps, all on ONE long edge, leaving the two
    current ends intact."""
    g = HB.rect_bar_geometry([0, 0], [1, 0], L=200, W=40, n_terminals=6,
                             tap_w=6, tap_gap=20)
    cur = [c for c in g["contacts"] if c["kind"] == "current"]
    taps = [c for c in g["contacts"] if c["kind"] == "voltage"]
    assert len(cur) == 2 and len(taps) == 4 and g["n_terminals"] == 6
    assert all(abs(t["width"] - 6.0) < 1e-6 for t in taps), "taps are the tap width"
    # p is the in-plane normal; every tap sits on the SAME side of the bar axis.
    d = np.asarray(g["dir"]); p = np.array([-d[1], d[0]])
    signs = {float(np.dot(np.asarray(t["anchor"]) - g["center"], p)) > 0 for t in taps}
    assert signs == {True}, "all taps on one edge"
    assert all(np.allclose(t["outDir"], p) for t in taps), "taps exit outward"


def test_rect_bar_tap_pitch_follows_wire_plus_gap():
    """Spacing works like the N-term FET: centre pitch == tap_w + tap_gap, evenly."""
    g = HB.rect_bar_geometry([0, 0], [1, 0], L=300, W=40, n_terminals=6,
                             tap_w=6, tap_gap=20)
    d = np.asarray(g["dir"])
    us = sorted(float(np.dot(np.asarray(t["anchor"]) - g["center"], d))
                for t in g["contacts"] if t["kind"] == "voltage")
    pitches = [round(us[i + 1] - us[i], 6) for i in range(len(us) - 1)]
    assert pitches == [26.0, 26.0, 26.0], "pitch = 6 + 20, uniform"
    # A lone tap (N=3) sits at mid-bar.
    g3 = HB.rect_bar_geometry([0, 0], [1, 0], L=300, W=40, n_terminals=3, tap_w=6)
    u3 = [c["anchor"] for c in g3["contacts"] if c["kind"] == "voltage"]
    assert len(u3) == 1 and abs(float(np.dot(u3[0], d))) < 1e-6


def test_hall_bar_auto_fit_is_unchanged_by_the_new_dimension_params():
    """PARITY GUARD. The Hall bar is the one etched shape shared with the MATLAB port,
    so leaving length/width/arm_len/arm_w unset must reproduce the historical sweep
    exactly -- same L, same W = L/aspect."""
    g = HB.fit_hall_bar_in_triangle(BIG, n_pairs=3, aspect=3.0, margin=9.0)
    assert g is not None
    assert g["L"] == pytest.approx(200.0, abs=1e-6)
    assert g["W"] == pytest.approx(200.0 / 3.0, abs=1e-6)


def test_hall_bar_honours_pinned_length_and_width():
    """Pin both and the channel is exactly that -- the rectangle bar's rule, now the
    Hall bar's too."""
    g = HB.fit_hall_bar_in_triangle(BIG, length=150.0, width=40.0, margin=9.0)
    assert g is not None
    assert g["L"] == pytest.approx(150.0) and g["W"] == pytest.approx(40.0)
    # Pin only the width and it is still honoured, with the length swept to fit.
    only_w = HB.fit_hall_bar_in_triangle(BIG, width=30.0, margin=9.0)
    assert only_w is not None and only_w["W"] == pytest.approx(30.0)


def test_hall_bar_too_big_to_fit_fails_rather_than_shrinking():
    """A pinned size is a promise: honour it or say no. Quietly returning a smaller bar
    would mean the device measured is not the device asked for."""
    assert HB.fit_hall_bar_in_triangle(BIG, length=5000.0, width=900.0,
                                       margin=9.0) is None


def test_hall_bar_arm_dimensions_are_settable():
    """The transverse voltage arms were locked to 0.6W long / 0.3W wide."""
    g = HB.fit_hall_bar_in_triangle(BIG, length=150.0, width=40.0, arm_len=12.0,
                                    arm_w=5.0, margin=9.0)
    assert g is not None
    vol = [c for c in g["contacts"] if c["kind"] == "voltage"]
    assert vol and all(c["width"] == pytest.approx(5.0) for c in vol)
    d = np.asarray(g["dir"]); p = np.array([-d[1], d[0]])
    reach = max(abs(float(np.dot(np.asarray(c["anchor"]) - g["center"], p)))
                for c in vol)
    assert reach == pytest.approx(40.0 / 2 + 12.0), "arm tip = W/2 + arm_len"


def test_min_width_refuses_rather_than_fitting_a_narrower_channel():
    """The minimum-feature floor is a process limit, so it must REFUSE, not shrink."""
    assert HB.fit_hall_bar_in_triangle(BIG, aspect=3.0, margin=9.0,
                                       min_width=100.0) is None
    assert HB.fit_hall_bar_in_triangle(BIG, aspect=3.0, margin=9.0,
                                       min_width=8.0) is not None


def test_rect_bar_taps_do_not_change_which_bar_fits():
    """The taps are not part of ``protect``, so the fit is decided by the bar alone:
    a 2-terminal bar and a 6-terminal bar of the same size are the identical bar,
    both honouring the margin."""
    two = HB.fit_rect_bar_in_triangle(BIG, width=40, length=200, n_terminals=2,
                                      margin=9.0)
    six = HB.fit_rect_bar_in_triangle(BIG, width=40, length=200, n_terminals=6,
                                      tap_w=6, tap_gap=20, margin=9.0)
    assert two is not None and six is not None
    assert np.allclose(two["bar"], six["bar"]), "same bar, taps aside"
    for corner in six["protect"][0]:
        assert _min_edge_distance(corner, BIG) >= 9.0 - 1e-6
