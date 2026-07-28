"""Etched devices: the shape hook, the shapes it registers, and the clear-field etch.

An etched device is a KEEP shape cut out of the flake, so the questions worth asking are
geometric, and they are asked by RASTERISING rather than by point tests: matplotlib's
``Path.contains_point`` ignores holes, and the etch mask is precisely a region with holes
in it (mask = ``exposure`` minus ``channel``). Rasterising is also the only way to catch a
keep shape that hangs a few pixels out of the flake -- the failure the old containment test
let through for a whole release (see ``test_hallbar_fit.py``).
"""
from __future__ import annotations

import numpy as np
import pytest
from skimage.draw import polygon as sk_poly

import beamxplorer.electrodes.generate as G
from beamxplorer.electrodes import hallbar as HB
from beamxplorer.electrodes.geometry import polygons_overlap
from beamxplorer.electrodes.pads import Pad

SIDE = 480.0
TRI = np.array([[0.0, 0.0], [SIDE, 0.0], [SIDE / 2, SIDE * np.sqrt(3) / 2]])
KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)
SHAPES = ("hallbar", "rect_bar", "cross", "ribbon", "corbino")


class Src:
    """A featureless bright substrate.

    The etched paths never read pixels, but the fet* bridge check does; uniform brightness
    means no material anywhere, hence no stray bridges to confuse a geometry test.
    """
    shape = (4000, 4000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), 210, np.uint8)


def mkpad(cx, cy, size=60.0):
    b = np.array([cx - size / 2, cy - size / 2, size, size], float)
    c = np.array([[b[0], b[1]], [b[0] + size, b[1]],
                  [b[0] + size, b[1] + size], [b[0], b[1] + size]], float)
    return Pad(center=np.array([cx, cy], float), bbox=b, area=size * size, corners=c)


def ctx(**over):
    base = dict(W=6.0, margin=9.0, params={}, channel_w=None, n_terminals=2,
                hall_pairs=None, hall_spacing=None)
    base.update(over)
    return base


def fit(name, **over):
    return G.ETCH_SHAPES[name]["fit"](TRI, ctx(**over))


def aligned_pads(g, dist=420.0, size=60.0):
    """One pad out along each contact's own outward ray, so every terminal has a target."""
    return [mkpad(*(np.asarray(c["anchor"], float) + dist * np.asarray(c["outDir"], float)),
                  size) for c in g["contacts"]]


def raster(polys, shape=(1200, 1200), offset=(300.0, 300.0)):
    m = np.zeros(shape, bool)
    for p in polys:
        p = np.asarray(p, float) + np.asarray(offset, float)
        rr, cc = sk_poly(p[:, 1], p[:, 0], shape=shape)
        m[rr, cc] = True
    return m


# --------------------------------------------------------------- the hook itself

def test_every_registered_shape_declares_the_contract():
    """The hook's promise: a shape is a fitter plus metadata, and _gen_etched can drive any
    of them without knowing which it has."""
    for name, spec in G.ETCH_SHAPES.items():
        assert callable(spec["fit"]), name
        assert spec["fail"] and isinstance(spec["fail"], str), name
        assert isinstance(spec["hard"], bool), name
        assert spec["label"], name


@pytest.mark.parametrize("name", SHAPES)
def test_shape_fits_entirely_inside_the_flake(name):
    """Rasterised, not point-tested: every kept pixel must be flake."""
    g = fit(name)
    assert g is not None, name
    keep = raster(g["protect"])
    assert keep.sum() > 0
    assert int((keep & ~raster([TRI])).sum()) == 0, "keep material outside the flake"


@pytest.mark.parametrize("name", SHAPES)
def test_shape_contacts_are_well_formed(name):
    g = fit(name)
    for c in g["contacts"]:
        assert {"anchor", "outDir", "kind", "width"} <= set(c)
        assert abs(float(np.hypot(*c["outDir"])) - 1.0) < 1e-6, "outDir must be a unit vector"


@pytest.mark.parametrize("name", SHAPES)
def test_shape_routes_and_emits_both_etch_layers(name):
    g = fit(name)
    d = G.generate_electrode_polys(Src(), TRI, pattern=name, pads=aligned_pads(g), **KW)
    assert d["leads"], (name, d["msg"])
    assert d["channel"], "an etched device must say what material to KEEP"
    assert d["exposure"], "an etched device must say what region to ETCH"


@pytest.mark.parametrize("name", SHAPES)
def test_tiny_flake_is_declined_not_fudged(name):
    """A flake too small for the shape must produce nothing, not a degenerate device."""
    tiny = np.array([[0.0, 0.0], [14.0, 0.0], [7.0, 12.0]])
    assert G.ETCH_SHAPES[name]["fit"](tiny, ctx()) is None


def test_unknown_pattern_is_reported():
    d = G.generate_electrode_polys(Src(), TRI, pattern="not_a_shape",
                                   pads=aligned_pads(fit("rect_bar")), **KW)
    assert not d["leads"] and "unknown pattern" in d["msg"]


def test_pipeline_routes_every_etch_shape_rather_than_the_3term_fallback():
    """pipeline dispatches on RICH_PATTERNS; a shape missing from it would silently build a
    3-terminal T instead of the device asked for -- wrong geometry, no error."""
    from beamxplorer.electrodes import pipeline
    for name in G.ETCH_SHAPES:
        assert name in pipeline.RICH_PATTERNS, name


# ------------------------------------------------------- the rectangle bar (task 2)

def test_rect_bar_honours_pinned_width_and_length():
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar",
                                   shape_params={"width": 40.0, "length": 150.0},
                                   pads=aligned_pads(fit("rect_bar",
                                                         params={"width": 40.0,
                                                                 "length": 150.0})), **KW)
    assert d["leads"], d["msg"]
    bar = np.asarray(d["channel"][0])
    a = float(np.hypot(*(bar[1] - bar[0])))
    b = float(np.hypot(*(bar[3] - bar[0])))
    assert abs(max(a, b) - 150.0) < 1e-6
    assert abs(min(a, b) - 40.0) < 1e-6


def test_rect_bar_too_big_to_fit_fails_rather_than_shrinking_silently():
    """If the user pins a size, honour it or say no -- quietly returning a smaller bar would
    mean the device measured is not the device asked for."""
    assert HB.fit_rect_bar_in_triangle(TRI, length=5000.0, width=900.0) is None


def test_rect_bar_auto_fit_keeps_the_aspect():
    g = HB.fit_rect_bar_in_triangle(TRI, aspect=3.0)
    assert g is not None
    assert abs(g["L"] / g["W"] - 3.0) < 1e-6


def test_channel_w_drives_the_bar_width_without_shape_params():
    """The GUI already has a channel-width control; it should mean this."""
    g = fit("rect_bar", channel_w=30.0)
    assert g is not None and abs(g["W"] - 30.0) < 1e-6


@pytest.mark.parametrize("name", SHAPES)
def test_min_width_gate_refuses_every_shape(name):
    """`min_width` is a process floor: a shape that would come out narrower must be
    REFUSED, for every shape, not silently fitted."""
    assert fit(name, params={"min_width": 400.0}) is None
    assert fit(name) is not None, "the same flake fits without the gate"


@pytest.mark.parametrize("name", SHAPES)
def test_edge_clearance_is_honoured_by_every_fitter(name):
    """Demand more clearance to the flake edge than the flake can give and no shape
    may fit -- the fitters must all respect the margin they are handed."""
    assert fit(name, margin=400.0) is None
    assert fit(name) is not None, "the same flake fits at the normal clearance"


def test_edge_clearance_shape_param_reaches_the_generator():
    """The GUI sets clearance as a shape_param; _gen_etched turns it into the ctx margin
    every shape reads. Without that wiring the field would silently do nothing, so this
    goes through the real generator rather than calling a fitter directly."""
    pads = aligned_pads(fit("rect_bar"))
    ok = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads, **KW)
    assert ok["leads"], ok["msg"]
    tight = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads,
                                       shape_params={"margin": 400.0}, **KW)
    assert not tight["leads"] and tight["msg"], "a huge clearance must refuse"


def test_hall_bar_dimensions_reach_the_fitter_through_the_registry():
    """The adapter must forward the new dimension params, or the GUI fields do nothing."""
    g = fit("hallbar", params={"length": 150.0, "width": 40.0,
                               "arm_len": 12.0, "arm_w": 5.0})
    assert g is not None
    assert g["L"] == pytest.approx(150.0) and g["W"] == pytest.approx(40.0)
    vol = [c for c in g["contacts"] if c["kind"] == "voltage"]
    assert vol and all(c["width"] == pytest.approx(5.0) for c in vol)


# ------------------------ task A: the keep shape must be on material (with task C)

#: A concave chevron. Its convex hull (the task-C proxy) spans the empty wedge below the
#: peak, so a bar inscribed in the hull lands mostly OFF the material -- the case guard A
#: exists to catch, now that C fits inside the hull rather than the enclosing triangle.
_CHEVRON = np.array([[0, 350], [300, 0], [600, 350], [600, 470], [300, 150], [0, 470]], float)


def _chevron_pads():
    """Pads aligned to a bar fitted in the CHEVRON'S HULL, so routing itself can succeed and
    the on-material guard is what refuses."""
    gp = G.ETCH_SHAPES["rect_bar"]["fit"](HB.convex_proxy(_CHEVRON), ctx())
    return [mkpad(*(np.asarray(c["anchor"], float) + 500 * np.asarray(c["outDir"], float)))
            for c in gp["contacts"]]


def test_keep_shape_off_material_is_refused():
    """A concave chevron: task C places the bar across the empty wedge, so the channel would
    be etched over bare substrate. Refuse it here, not on the wafer; Force overrides."""
    pads = _chevron_pads()
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads,
                                   outline=_CHEVRON, **KW)
    assert not d["leads"] and "bare substrate" in d["msg"]
    forced = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads,
                                        outline=_CHEVRON, force=True, **KW)
    assert forced["leads"], "Force must override the on-material guard"


def test_material_guard_also_catches_the_non_convex_shapes():
    """The guard lives in _gen_etched, shared by every etched shape -- including the cross and
    Corbino, which keep the TRIANGLE proxy (no convex form yet). An outline away from their
    fit location is refused just the same."""
    g = fit("cross")
    corner = np.array([[10, 10], [90, 10], [50, 90]], float)   # tiny, far from TRI's centre
    d = G.generate_electrode_polys(Src(), TRI, pattern="cross", pads=aligned_pads(g),
                                   outline=corner, **KW)
    assert not d["leads"] and "bare substrate" in d["msg"]


def test_triangle_outline_routes_and_no_outline_is_unchanged():
    """The guard must not refuse a genuinely triangular flake, and the plain path
    (outline=None) is untouched. Uses a REALISTIC traced outline -- the triangle shrunk
    a few px toward its centroid, as a real boundary trace sits just inside the proxy --
    so a later threshold tweak that breaks normal flakes fails here."""
    g = fit("rect_bar", params={"width": 40.0, "length": 150.0})
    pads = aligned_pads(g); sp = {"width": 40.0, "length": 150.0}
    cen = TRI.mean(0)
    traced = cen + (TRI - cen) * 0.97          # ~a few px in from each edge
    on = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads,
                                    shape_params=sp, outline=traced, **KW)
    off = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=pads,
                                     shape_params=sp, **KW)
    assert on["leads"], on["msg"]
    assert off["leads"]


def test_keep_on_material_fraction_helper():
    keep = [np.array([[100., 100.], [200., 100.], [200., 200.], [100., 200.]])]
    full = np.array([[0., 0.], [300., 0.], [300., 300.], [0., 300.]])
    half = np.array([[0., 0.], [150., 0.], [150., 300.], [0., 300.]])
    assert G._keep_on_material_frac(keep, full) == pytest.approx(1.0, abs=0.02)
    assert G._keep_on_material_frac(keep, half) == pytest.approx(0.5, abs=0.03)
    assert G._keep_on_material_frac(keep, None) == 1.0        # nothing to test


# ------------------------------------------------- Force must survive the timeout

def _crowded_fetn_pads(n=6):
    """Six pads jammed together on one side -- a layout the clean router cannot solve."""
    return [mkpad(40 + i * 45, -260, 40.0) for i in range(n)]


def test_force_still_routes_when_the_search_times_out():
    """THE Force bug: _route_n returned 'generation timed out' from inside the clearance
    sweep, BEFORE the `if force:` fallback below it -- so Force did nothing in exactly the
    crowded layouts it exists for. It needs no budget of its own (it builds each lead
    directly rather than searching), so it must still run once the deadline has passed."""
    pads = _crowded_fetn_pads()
    common = dict(pattern="fetn", n_terminals=6, pads=pads, **KW)

    plain = G.generate_electrode_polys(Src(), TRI, timeout_s=0.001, **common)
    assert not plain["leads"] and "timed out" in plain["msg"]

    forced = G.generate_electrode_polys(Src(), TRI, timeout_s=0.001, force=True, **common)
    assert len(forced["leads"]) == 6, forced["msg"]


def test_force_still_routes_when_the_search_merely_fails():
    """The pre-existing path (no timeout, just no clean solution) keeps working."""
    pads = _crowded_fetn_pads()
    common = dict(pattern="fetn", n_terminals=6, pads=pads, **KW)
    plain = G.generate_electrode_polys(Src(), TRI, **common)
    assert not plain["leads"] and "overlap" in plain["msg"]
    forced = G.generate_electrode_polys(Src(), TRI, force=True, **common)
    assert len(forced["leads"]) == 6, forced["msg"]


# -------------------------------- task 1: route FET leads out BOTH sides of the flake

def _ring_pads(n=8, r=320.0):
    """N pads evenly around the flake centroid -- the real 8-pad-around layout."""
    cen = TRI.mean(0)
    return [mkpad(*(cen + r * np.array([np.cos(t), np.sin(t)])), 45.0)
            for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]


def _used_centers(d):
    """Centres of the pads the device actually connected to (the 'detected' bboxes)."""
    return [np.array([x + w / 2.0, y + h / 2.0]) for (x, y, w, h) in d["detected"]]


def test_fetn_uses_pads_on_both_sides_of_the_flake():
    """With pads all around, no single edge has 6 outward -- one-side routing would strand
    half of them and refuse. The contacts already cross the flake, so leads leave whichever
    side their pad is on, and all 6 route to pads on BOTH sides."""
    d = G.generate_electrode_polys(Src(), TRI, pattern="fetn", n_terminals=6,
                                   pads=_ring_pads(8), **KW)
    assert len(d["leads"]) == 6, d["msg"]
    cen = TRI.mean(0)
    ys = [c[1] for c in _used_centers(d)]
    assert any(y < cen[1] for y in ys) and any(y > cen[1] for y in ys), \
        "leads must reach pads on both sides of the flake, not just one"


def test_one_sided_fetn_is_unchanged():
    """The two-sided path is escalation only: a layout with N pads cleanly on one side still
    routes one-sided, every lead leaving the near face."""
    oneside = [mkpad(50 + i * 70, -260, 40.0) for i in range(4)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fetn", n_terminals=4,
                                   pads=oneside, **KW)
    assert len(d["leads"]) == 4, d["msg"]
    cen = TRI.mean(0)
    assert all(c[1] < cen[1] for c in _used_centers(d)), "all pads on the one near side"


def test_fet2_uses_pads_on_opposite_faces():
    """Two pads on OPPOSITE sides of the flake failed one-sided ('no edge has 2 pads
    outward'). The two contacts cross the flake, so one lead leaves each face."""
    cen = TRI.mean(0)
    opp = [mkpad(cen[0], -240.0, 45.0), mkpad(cen[0], 700.0, 45.0)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=opp, **KW)
    assert len(d["leads"]) == 2, d["msg"]
    ys = [c[1] for c in _used_centers(d)]
    assert any(y < cen[1] for y in ys) and any(y > cen[1] for y in ys), \
        "the two leads must reach pads on both faces of the flake"


def test_one_sided_fet2_is_unchanged():
    """A clean near pair still routes exactly as before, both leads on the one face."""
    near = [mkpad(150.0, -240.0, 45.0), mkpad(330.0, -240.0, 45.0)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=near, **KW)
    assert len(d["leads"]) == 2, d["msg"]
    cen = TRI.mean(0)
    assert all(c[1] < cen[1] for c in _used_centers(d)), "both pads on the near side"


def test_two_sided_split_helper_seats_all_and_stays_disjoint():
    a = [G.np.array([x, 0.0]) for x in (0., 40., 80., 120.)]
    near_pts = [G.np.array([20., -100.]), G.np.array([100., -100.])]
    far_pts = [G.np.array([20., 300.]), G.np.array([100., 300.])]
    near_us = [p[0] for p in near_pts]; far_us = [p[0] for p in far_pts]
    res = G._split_two_sided(a, near_us, near_pts, far_us, far_pts)
    assert res is not None
    near_map, far_map = res
    assert len(near_map) + len(far_map) == 4        # all four seated
    assert set(near_map) & set(far_map) == set()    # a contact is on exactly one side


# ----------------------- task C: inscribe inside the flake's convex hull, not a triangle

def test_convex_proxy_simplifies_the_hull_and_stays_convex():
    hexo = np.array([[100, 0], [300, 0], [400, 173], [300, 346],
                     [100, 346], [0, 173]], float)
    px = HB.convex_proxy(hexo, max_verts=8)
    assert px is not None and 3 <= len(px) <= 8
    # a point at the centre is inside; a point just outside the widest vertex is not
    assert HB._inside_by([200, 173], px, 5.0)
    assert not HB._inside_by([405, 173], px, 5.0)


def test_convex_flake_hosts_a_bigger_bar_than_its_inscribed_triangle():
    """The point of task C: a square/hexagonal flake keeps its area instead of losing half of
    it to a triangle proxy."""
    square = np.array([[0, 0], [300, 0], [300, 300], [0, 300]], float)
    tri = np.array([[0, 0], [300, 0], [150, 300]], float)      # a triangle inside that square
    g_sq = HB.fit_rect_bar_in_triangle(square, aspect=3.0, margin=9.0)
    g_tri = HB.fit_rect_bar_in_triangle(tri, aspect=3.0, margin=9.0)
    assert g_sq is not None and g_tri is not None
    assert g_sq["L"] * g_sq["W"] > 1.5 * g_tri["L"] * g_tri["W"]


def test_a_square_flake_routes_a_hall_bar_through_the_generator():
    """End to end: a roughly-square flake outline yields a Hall bar via the convex proxy."""
    sq = np.array([[30, 30], [450, 30], [450, 380], [30, 380]], float)
    gp = G.ETCH_SHAPES["hallbar"]["fit"](HB.convex_proxy(sq), ctx())
    pads = [mkpad(*(np.asarray(c["anchor"], float) + 300 * np.asarray(c["outDir"], float)))
            for c in gp["contacts"]]
    d = G.generate_electrode_polys(Src(), TRI, pattern="hallbar", pads=pads, outline=sq, **KW)
    assert d["leads"], d["msg"]


def test_convex_proxy_is_only_used_for_the_flagged_shapes():
    """The cross/Corbino are NOT convex-flagged, so they must keep fitting on the triangle
    even when an outline is present -- their incentre/inradius have no N-gon form yet."""
    assert G.ETCH_SHAPES["hallbar"].get("convex")
    assert G.ETCH_SHAPES["rect_bar"].get("convex")
    assert G.ETCH_SHAPES["ribbon"].get("convex")
    assert not G.ETCH_SHAPES["cross"].get("convex")
    assert not G.ETCH_SHAPES["corbino"].get("convex")


def test_rect_bar_n_terminal_routes_current_ends_plus_edge_taps():
    """N electrodes on a rectangle bar: 2 current contacts at the ends + N-2 voltage
    taps evenly along ONE edge, each routed to its own pad. The kept material stays a
    SINGLE bar -- taps are contacts, not extra channel. (Small pads so 4 well-spaced
    terminals each get a distinct target; the router refuses honestly when they can't,
    which is exactly what test_..._too_crowded checks.)"""
    g = fit("rect_bar", n_terminals=4, params={"width": 40.0, "length": 240.0})
    taps = [c for c in g["contacts"] if c["kind"] == "voltage"]
    assert len(g["contacts"]) == 4 and len(taps) == 2
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", n_terminals=4,
                                   shape_params={"width": 40.0, "length": 240.0},
                                   pads=aligned_pads(g, size=36.0), **KW)
    assert d["leads"], d["msg"]
    assert len(d["leads"]) == 4, "one lead per terminal (2 current + 2 taps)"
    assert len(d["channel"]) == 1, "the taps do not add kept material"


def test_rect_bar_too_many_taps_to_route_fails_honestly():
    """Pack more taps than the flake's pads can separately reach and the device is
    refused, not fudged -- a bar whose taps share a pad measures nothing."""
    g = fit("rect_bar", n_terminals=8, params={"width": 40.0, "length": 200.0})
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", n_terminals=8,
                                   shape_params={"width": 40.0, "length": 200.0},
                                   pads=aligned_pads(g), **KW)
    assert not d["leads"] and d["msg"], "crowded taps must fail with a message"


def test_rect_bar_two_terminal_default_is_unchanged():
    """With n_terminals unset the bar is the plain 2-terminal channel it always was --
    the N-terminal feature must not move the default device."""
    g = fit("rect_bar", params={"width": 40.0, "length": 200.0})
    assert [c["kind"] for c in g["contacts"]] == ["current", "current"]
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar",
                                   shape_params={"width": 40.0, "length": 200.0},
                                   pads=aligned_pads(g), **KW)
    assert d["leads"] and len(d["leads"]) == 2


# ------------------------------------------------------------- the other shapes

def test_ribbon_neck_is_narrower_than_its_bar():
    g = HB.fit_ribbon_in_triangle(TRI, width=30.0, neck_w=6.0)
    assert g is not None and g["neck_w"] == 6.0 and g["neck_w"] < g["W"]


def test_ribbon_rejects_a_neck_that_is_not_a_constriction():
    assert HB.fit_ribbon_in_triangle(TRI, width=30.0, neck_w=40.0) is None


def test_cross_has_four_arms_at_right_angles():
    g = HB.fit_cross_in_triangle(TRI)
    assert g is not None and len(g["contacts"]) == 4
    dirs = [np.asarray(c["outDir"], float) for c in g["contacts"]]
    # two opposed pairs, mutually perpendicular
    assert np.allclose(dirs[0], -np.asarray(dirs[1]), atol=1e-6)
    assert np.allclose(dirs[2], -np.asarray(dirs[3]), atol=1e-6)
    assert abs(float(np.dot(dirs[0], dirs[2]))) < 1e-6


def test_corbino_keeps_an_annulus_with_an_open_slot():
    """The centre must be etched (it is an annulus, not a disc) and the slot must be open,
    or the inner lead has no way out."""
    g = HB.fit_corbino_in_triangle(TRI, r_out=70.0, r_in=25.0, slot_deg=30.0)
    assert g is not None
    keep = raster(g["protect"])
    c = np.asarray(g["center"], float) + np.array([300.0, 300.0])
    d = np.asarray(g["dir"], float)
    assert not keep[int(round(c[1])), int(round(c[0]))], "centre must be etched"
    mid = c + 47.0 * d
    assert not keep[int(round(mid[1])), int(round(mid[0]))], "escape slot must be open"
    opp = c - 47.0 * d
    assert keep[int(round(opp[1])), int(round(opp[0]))], "ring must be kept opposite the slot"


def test_corbino_contacts_carry_their_own_polygon():
    """A disc and a ring are not expressible as the straight stub the other shapes use."""
    g = HB.fit_corbino_in_triangle(TRI, r_out=70.0, r_in=25.0)
    assert all(c.get("poly") is not None for c in g["contacts"])


# ------------------------------------------ etch everything except the target (task 3)

def test_etch_around_is_off_by_default():
    """Existing callers must be unaffected: no exposure unless asked."""
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2",
                                   pads=[mkpad(150, -320), mkpad(330, -320)], **KW)
    assert d["leads"] and not d["exposure"]


def test_etch_around_covers_the_flake_and_its_electrodes_plus_the_margin():
    pads = [mkpad(150, -320), mkpad(330, -320)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads, etch_around=True,
                                   etch_margin_px=25.0, **KW)
    ex = np.asarray(d["exposure"][0])
    everything = np.vstack([np.asarray(p, float) for p in G._device_metal(d)] + [TRI])
    assert ex[:, 0].min() <= everything[:, 0].min() - 24.9
    assert ex[:, 0].max() >= everything[:, 0].max() + 24.9
    assert ex[:, 1].min() <= everything[:, 1].min() - 24.9
    assert ex[:, 1].max() >= everything[:, 1].max() + 24.9


def test_etch_margin_is_a_real_parameter():
    pads = [mkpad(150, -320), mkpad(330, -320)]

    def width(m):
        ex = np.asarray(G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads,
                                                   etch_around=True, etch_margin_px=m,
                                                   **KW)["exposure"][0])
        return ex[:, 0].max() - ex[:, 0].min()

    assert abs((width(90.0) - width(25.0)) - 130.0) < 1e-6      # 2 * (90 - 25)


def test_etch_around_keeps_the_target_and_removes_its_neighbours():
    """The claim, rasterised: mask = exposure minus keep. The target survives whole; a stray
    flake beside it inside the box does not."""
    pads = [mkpad(150, -320), mkpad(330, -320)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads, etch_around=True,
                                   etch_margin_px=25.0, **KW)
    etched = raster(d["exposure"], offset=(300.0, 700.0)) & ~raster(d["channel"],
                                                                   offset=(300.0, 700.0))
    assert not (etched & raster([TRI], offset=(300.0, 700.0))).any(), "target must survive"
    stray = np.array([[40.0, -120.0], [100.0, -120.0], [70.0, -60.0]])
    m = raster([stray], offset=(300.0, 700.0))
    assert int((m & ~etched).sum()) == 0, "a neighbour inside the box must be etched away"


def test_etch_around_leaves_material_outside_the_device_box_alone():
    """Scope: the etch is the DEVICE bounding box, not the whole frame."""
    pads = [mkpad(150, -320), mkpad(330, -320)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads, etch_around=True,
                                   etch_margin_px=25.0, **KW)
    etched = raster(d["exposure"], offset=(300.0, 700.0)) & ~raster(d["channel"],
                                                                   offset=(300.0, 700.0))
    far = np.array([[-260.0, 40.0], [-200.0, 40.0], [-230.0, 100.0]])
    assert int((raster([far], offset=(300.0, 700.0)) & etched).sum()) == 0


def test_etch_around_on_a_plain_pattern_keeps_the_flake():
    pads = [mkpad(150, -320), mkpad(330, -320)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads, etch_around=True,
                                   **KW)
    assert len(d["channel"]) == 1
    assert np.allclose(np.asarray(d["channel"][0]), TRI)


def test_etch_around_on_an_etched_shape_keeps_the_shape_not_the_flake():
    """Otherwise the two etches would contradict: keeping the whole flake would un-say the
    bar the rect_bar etch exists to cut."""
    g = fit("rect_bar")
    d = G.generate_electrode_polys(Src(), TRI, pattern="rect_bar", pads=aligned_pads(g),
                                   etch_around=True, **KW)
    assert d["leads"], d["msg"]
    kept = raster(d["channel"])
    assert int(kept.sum()) < 0.9 * int(raster([TRI]).sum()), "keep must still be the bar"
    assert int((raster([TRI]) & ~kept & raster(d["exposure"])).sum()) > 0, \
        "flake material outside the bar must still be etched"


def test_etch_keep_metal_adds_the_metal_as_holes():
    pads = [mkpad(150, -320), mkpad(330, -320)]
    d = G.generate_electrode_polys(Src(), TRI, pattern="fet2", pads=pads, etch_around=True,
                                   etch_keep_metal=True, **KW)
    assert len(d["channel"]) == 1 + len(G._device_metal(d))


# ------------------------------------- the Corbino inner lead must not short the ring

@pytest.mark.parametrize("tag,pads", [
    ("off to the sides", [mkpad(-260, 60), mkpad(700, 600)]),
    ("above and below", [mkpad(240, -300), mkpad(240, 760)]),
    ("both far left", [mkpad(-300, -200), mkpad(-320, 700)]),
])
def test_corbino_inner_lead_never_crosses_the_kept_ring(tag, pads):
    """REGRESSION. The slot is cut before the pad assignment is known, so the fit has to
    guess where the inner lead will leave. Guessing wrong ran that lead straight over the
    ring (642 px of overlap) and shorted the device -- silently, since nothing downstream
    checks a lead against kept material. ``ETCH_SHAPES['corbino']['aim']`` re-cuts the slot
    once the assignment is known, so these pad sets must still ROUTE. Asserting that -- rather
    than accepting an honest refusal -- is what keeps this test from passing vacuously: remove
    ``aim`` and the lead either crosses the ring or the guard rejects it, and both fail here.
    """
    d = G.generate_electrode_polys(Src(), TRI, pattern="corbino", pads=pads, **KW)
    assert d["leads"], ("aim should have pointed the slot at the pad (%s): %s"
                        % (tag, d["msg"]))
    ring = raster(d["channel"])
    for i, lead in enumerate(d["leads"]):
        assert int((raster([lead]) & ring).sum()) == 0, \
            "lead %d shorts the ring with pads %s" % (i, tag)


def test_corbino_aim_points_the_slot_at_the_inner_pad():
    """The mechanism behind the regression above, in isolation."""
    g = fit("corbino")
    target = np.asarray(g["center"], float) + np.array([500.0, 0.0])
    aimed = G._aim_corbino(TRI, ctx(), g, [target, np.array([-500.0, 0.0])])
    assert aimed is not None
    assert np.allclose(np.asarray(aimed["dir"], float), [1.0, 0.0], atol=1e-6)


def test_lead_clear_keep_guard_is_enforced_only_where_leads_can_re_enter():
    """The other shapes anchor at their outer extremities and their contacts overlap the keep
    by design, so the guard would fire on them wrongly."""
    assert G.ETCH_SHAPES["corbino"].get("lead_clear_keep") is True
    for name in ("hallbar", "rect_bar", "cross", "ribbon"):
        assert not G.ETCH_SHAPES[name].get("lead_clear_keep"), name


def test_hallbar_still_routes_through_the_shared_generator():
    """_gen_hallbar became a thin wrapper over _gen_etched; it must behave as before."""
    g = HB.fit_hall_bar_in_triangle(TRI, n_pairs=1, aspect=3.0, margin=9.0)
    d = G._gen_hallbar(TRI, aligned_pads(g), 6.0, 6.0, 12.0, 3.0, hall_pairs=1)
    assert d["msg"] == "" and len(d["leads"]) == 4
    assert len(d["channel"]) == 3            # bar + 2 arms
    assert len(set(d["used"])) == 4          # distinct pads


@pytest.mark.parametrize("name", SHAPES)
def test_no_lead_crosses_a_pad_it_is_not_connecting_to(name):
    """A pad short is measurement-fatal, so every etched shape routes hard: a lead may only
    ever terminate on its OWN pad. ``detected[i]`` is the bbox lead ``i`` connects to."""
    g = fit(name)
    pads = aligned_pads(g)
    d = G.generate_electrode_polys(Src(), TRI, pattern=name, pads=pads, **KW)
    if not d["leads"]:
        pytest.skip("%s does not route on this synthetic pad set" % name)
    for li, lead in enumerate(d["leads"]):
        target = tuple(np.round(d["detected"][li], 3))
        for pad in pads:
            if tuple(np.round(pad.bbox, 3)) == target:
                continue
            assert not polygons_overlap(np.asarray(lead, float),
                                        G._rect_poly(pad.bbox), 0.0), (name, li)
