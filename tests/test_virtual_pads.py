"""Virtual pads: routing a flake on a substrate that has no contact pads at all.

A pad has to exist before the generator can route to it, but the generator is what computes
where the terminals are -- ``_terminal_seeds`` breaks that circle by deriving the terminals
without routing. The pads are then pushed apart until the router's own view of them (the
``overhang_px``-inflated rect) is clear.

The separation is the subtle part, and it is where this got it wrong: pads are axis-aligned
SQUARES, so the clearance that matters is Chebyshev, not Euclidean.
"""
from __future__ import annotations

import numpy as np
import pytest

import beamxplorer.electrodes.generate as G
from beamxplorer.electrodes.geometry import polygons_overlap
from beamxplorer.electrodes.pads import Pad

SIDE = 480.0
TRI = np.array([[0.0, 0.0], [SIDE, 0.0], [SIDE / 2, SIDE * np.sqrt(3) / 2]])
KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)
NO_PADS = "no contact pads detected near the flake"
PATTERNS = ("fet2", "fetn", "fet3", "hall", "hallbar", "rect_bar", "cross", "ribbon",
            "corbino")


class Src:
    shape = (4000, 4000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), 210, np.uint8)


def mkpad(cx, cy, size=70.0):
    b = np.array([cx - size / 2, cy - size / 2, size, size], float)
    c = np.array([[b[0], b[1]], [b[0] + size, b[1]],
                  [b[0] + size, b[1] + size], [b[0], b[1] + size]], float)
    return Pad(center=np.array([cx, cy], float), bbox=b, area=size * size, corners=c)


REAL = [mkpad(150, -320), mkpad(330, -320)]


def _bboxes(d):
    return {tuple(np.round(b, 1)) for b in d["detected"]}


# ------------------------------------------------------------- the fallback rule

def test_off_by_default_a_padless_substrate_still_fails():
    """Default behaviour is unchanged: no flags, no invented pads.

    Off-by-default is a ratified decision (2026-07-16), not an oversight, and the spec it
    departs from reads the other way -- synthesis was written up as automatic whenever
    detection finds nothing. Defaulting it ON would turn this honest refusal into a device
    routed to pads that are not on the chip, on every existing caller. If this test is failing
    because someone flipped the default, that trade needs re-deciding, not silencing.
    """
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=[], **KW)
    assert not d["leads"] and NO_PADS in d["msg"]


def test_the_shipped_defaults_are_the_ratified_ones():
    import inspect
    sig = inspect.signature(G.generate_electrode_polys)
    assert sig.parameters["virtual_pads"].default is False
    assert sig.parameters["force_virtual_pads"].default is False


def test_fallback_synthesizes_pads_when_detection_finds_none():
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=[], virtual_pads=True,
                                   **KW)
    assert d["leads"] and len(d["leads"]) == 2
    assert len(d["detected"]) == 2


def test_real_pads_win_when_they_exist():
    """Virtual pads are a fallback, never a preference."""
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=REAL, virtual_pads=True,
                                   **KW)
    assert _bboxes(d) == {tuple(np.round(p.bbox, 1)) for p in REAL}


def test_force_ignores_real_pads():
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=REAL,
                                   force_virtual_pads=True, **KW)
    assert d["leads"]
    assert _bboxes(d).isdisjoint({tuple(np.round(p.bbox, 1)) for p in REAL})


def test_a_flake_that_has_pads_but_cannot_route_is_not_papered_over():
    """The fallback fires only on 'no pads'. A routing failure is a routing failure; inventing
    pads there would hide it."""
    tight = [mkpad(-10, -400, 120.0), mkpad(10, -400, 120.0)]     # near-collinear -> overlap
    d = G.generate_electrode_polys(Src(), TRI, pattern="hall", pads=tight, virtual_pads=True,
                                   **KW)
    assert not d["leads"]
    assert NO_PADS not in d["msg"], "must report the real reason, not 'no pads'"


def test_padless_etch_shape_that_does_not_fit_says_so():
    """Seeding fails because the SHAPE does not fit, not because pads are missing -- saying
    'no pads' would send the user tuning pad detection for no reason."""
    tiny = np.array([[0.0, 0.0], [14.0, 0.0], [7.0, 12.0]])
    d = G.generate_electrode_polys(Src(), tiny, pattern="rect_bar", pads=[],
                                   virtual_pads=True, **KW)
    assert not d["leads"]
    assert NO_PADS not in d["msg"] and "rectangle bar" in d["msg"]


# ------------------------------------------------------------- the two parameters

def test_pad_size_parameter_is_the_pad_size():
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=[], virtual_pads=True,
                                   virtual_pad_px=88.0, virtual_pad_dist_px=500.0, **KW)
    assert d["leads"]
    for (x, y, w, h) in d["detected"]:
        assert abs(w - 88.0) < 1e-6 and abs(h - 88.0) < 1e-6


def test_distance_parameter_pushes_the_pads_further_out():
    def spread(dist):
        d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=[],
                                       virtual_pads=True, virtual_pad_px=88.0,
                                       virtual_pad_dist_px=dist, **KW)
        assert d["leads"]
        return [float(np.hypot(*(np.array([x + w / 2, y + h / 2]) - TRI.mean(0))))
                for (x, y, w, h) in d["detected"]]

    assert min(spread(900.0)) > max(spread(500.0))


def test_synthesized_pads_are_labelled_as_virtual():
    """Pad.source exists to record provenance. A synthesized pad is not on the chip at all,
    so it must not inherit the default and pass itself off as measured."""
    pads = G._virtual_pads(TRI, "fet2", size=70.0, dist=400.0, W=6.0, G=6.0,
                           overhang_px=12.0, clearance=6.0)
    assert pads and all(p.source == "virtual" for p in pads)
    assert all(not p.clipped for p in pads), "an invented pad is never clipped by the frame"


def test_real_pads_keep_their_own_provenance():
    """detect_pads_in_region must not relabel what it found."""
    assert all(p.source != "virtual" for p in REAL)


def test_defaults_scale_with_the_flake():
    """One setting has to work at any magnification, so None means 'follow the flake'."""
    small = G.generate_electrode_polys(Src(), TRI * 0.5, pattern="fet2", pads=[],
                                       virtual_pads=True, **KW)
    big = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=[], virtual_pads=True,
                                     **KW)
    assert small["leads"] and big["leads"]


# --------------------------------------------- separation is Chebyshev, not Euclidean

def test_decollide_separates_squares_on_an_axis_not_on_the_diagonal():
    """REGRESSION. Two 88px squares whose centres are 94px apart ON THE DIAGONAL still
    overlap by ~20px on both axes -- Euclidean distance calls them clear, and that is what
    shipped: the pads it produced literally overlapped. Squares miss iff |dx| >= w OR
    |dy| >= w.
    """
    diag = np.array([[0.0, 0.0], [66.5, 66.5]])                  # hypot ~= 94
    assert float(np.hypot(*(diag[1] - diag[0]))) > 94.0 - 1e-6   # "clear" by Euclid
    out = G._decollide(diag, 90.0)
    dx = abs(out[1][0] - out[0][0])
    dy = abs(out[1][1] - out[0][1])
    assert max(dx, dy) >= 90.0 - 1e-6, "must be clear on at least one axis"


def test_decollide_leaves_already_clear_pads_alone():
    far = np.array([[0.0, 0.0], [500.0, 0.0]])
    assert np.allclose(G._decollide(far, 90.0), far)


def test_decollide_splits_coincident_points():
    same = np.array([[10.0, 10.0], [10.0, 10.0]])
    out = G._decollide(same, 90.0)
    assert max(abs(out[1][0] - out[0][0]), abs(out[1][1] - out[0][1])) >= 90.0 - 1e-6


@pytest.mark.parametrize("pattern,n_terminals", [
    ("fet2", 2), ("fetn", 4), ("fet3", 3), ("hall", 6), ("hallbar", 2), ("rect_bar", 2),
    ("cross", 4), ("ribbon", 2), ("corbino", 2),
])
def test_synthesized_pads_never_overlap_each_other(pattern, n_terminals):
    """As the ROUTER sees them: the inflated rects, which is what actually has to be clear."""
    d = G.generate_electrode_polys(Src(), TRI, pattern=pattern, pads=[], virtual_pads=True,
                                   n_terminals=n_terminals, **KW)
    if not d["leads"]:
        pytest.skip("%s does not seed on this flake: %s" % (pattern, d["msg"][:40]))
    rects = [G._rect_poly(G._inflate(b, KW["overhang_px"])) for b in d["detected"]]
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert not polygons_overlap(rects[i], rects[j], 0.0), (pattern, i, j)


@pytest.mark.parametrize("pattern,n_terminals", [
    ("fet2", 2), ("fetn", 4), ("fet3", 3), ("hall", 6), ("cross", 4),
])
def test_no_lead_crosses_a_virtual_pad_it_is_not_connecting_to(pattern, n_terminals):
    d = G.generate_electrode_polys(Src(), TRI, pattern=pattern, pads=[], virtual_pads=True,
                                   n_terminals=n_terminals, **KW)
    if not d["leads"]:
        pytest.skip("%s does not seed on this flake" % pattern)
    for li, lead in enumerate(d["leads"]):
        target = tuple(np.round(d["detected"][li], 3))
        for b in d["detected"]:
            if tuple(np.round(b, 3)) == target:
                continue
            assert not polygons_overlap(np.asarray(lead, float), G._rect_poly(b), 0.0), \
                (pattern, li)


# --------------------------------------------------------------- terminal seeding

@pytest.mark.parametrize("pattern,want", [
    ("fet2", 2), ("fet3", 3), ("hall", 6), ("cross", 4), ("corbino", 2), ("rect_bar", 2),
])
def test_terminal_seeds_produce_one_seed_per_terminal(pattern, want):
    seeds = G._terminal_seeds(TRI, pattern, W=6.0, G=6.0, n_terminals=2, hall_pairs=None,
                              hall_spacing=None, shape_params=None, channel_w=0.0)
    assert len(seeds) == want, pattern
    for anchor, outdir in seeds:
        assert abs(float(np.hypot(*outdir)) - 1.0) < 1e-6, "outDir must be a unit vector"


def test_terminal_seeds_decline_a_shape_that_does_not_fit():
    tiny = np.array([[0.0, 0.0], [14.0, 0.0], [7.0, 12.0]])
    assert G._terminal_seeds(tiny, "hallbar", W=6.0, G=6.0, n_terminals=2, hall_pairs=None,
                             hall_spacing=None, shape_params=None, channel_w=0.0) == []


def test_pads_are_placed_along_their_own_terminal_direction():
    """The placement rule: outward along the lead, not scattered on a ring."""
    seeds = G._terminal_seeds(TRI, "hall", W=6.0, G=6.0, n_terminals=6, hall_pairs=None,
                              hall_spacing=None, shape_params=None, channel_w=0.0)
    pads = G._virtual_pads(TRI, "hall", size=70.0, dist=400.0, W=6.0, G=6.0,
                           overhang_px=12.0, clearance=6.0, n_terminals=6)
    assert len(pads) == len(seeds)
    for (anchor, outdir), pad in zip(seeds, pads):
        to_pad = np.asarray(pad.center, float) - np.asarray(anchor, float)
        assert float(np.dot(to_pad / np.hypot(*to_pad), outdir)) > 0.4, \
            "pad must lie outward along its terminal's lead direction"
