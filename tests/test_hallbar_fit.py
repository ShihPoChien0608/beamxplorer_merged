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
