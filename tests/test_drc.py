"""Device-level DRC: a generated device must never short its own terminals.

The Hall bar shipped six galvanically-connected terminals from the initial commit until
2026-08-03 and nothing noticed, because the only collision check in the project looked at
``leads`` only, and only when generation had already FAILED. These tests are the net that
was missing: unit rules for ``drc.check_device``, plus a sweep asserting every shipping
pattern generates DRC-clean devices over a triangle corpus.
"""
from __future__ import annotations

import numpy as np
import pytest

import beamxplorer.electrodes.generate as G
from beamxplorer.electrodes import drc


def _sq(x0, y0, w=10.0, h=10.0):
    return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], float)


# ------------------------------------------------------------------ unit rules

def test_clean_device_has_no_violations():
    r = {"contacts": [_sq(0, 0), _sq(100, 0)],
         "leads": [_sq(0, 0), _sq(100, 0)]}      # each contact with its OWN lead
    assert drc.check_device(r) == []
    assert not drc.has_shorts(r)
    assert drc.format_violations([]) == "no DRC violations"


def test_overlapping_contacts_are_a_short():
    """The Hall failure, reduced: two contact stripes that meet inside the flake."""
    r = {"contacts": [_sq(0, 0), _sq(5, 0)], "leads": [_sq(0, 0), _sq(5, 0)]}
    vs = drc.check_device(r)
    kinds = {v.kind for v in vs}
    assert "contact-contact" in kinds
    cc = [v for v in vs if v.kind == "contact-contact"][0]
    assert (cc.i, cc.j) == (0, 1)
    assert "shorted" in cc.desc
    assert drc.has_shorts(r)


def test_a_contact_touching_ITS_OWN_lead_is_not_a_violation():
    """Same-index pairs are one electrode. corbino's annulus abuts its lead across a
    0.138 px seam and every other pattern overlaps outright -- both are the electrode
    being connected, which is the entire point of a contact."""
    r = {"contacts": [_sq(0, 0), _sq(500, 0)],
         "leads": [_sq(2, 2), _sq(502, 2)]}      # lead i sits on contact i
    assert drc.check_device(r) == []


def test_a_contact_touching_ANOTHER_terminals_lead_is_a_short():
    r = {"contacts": [_sq(0, 0), _sq(500, 0)],
         "leads": [_sq(500, 0), _sq(0, 0)]}      # crossed: lead 1 lands on contact 0
    vs = drc.check_device(r)
    assert {v.kind for v in vs} == {"contact-lead"}
    assert len(vs) == 2                          # 0-vs-1 and 1-vs-0, both real
    assert all(v.i != v.j for v in vs)


def test_overlapping_leads_are_a_short():
    r = {"contacts": [_sq(0, 0), _sq(500, 0)], "leads": [_sq(0, 100), _sq(4, 100)]}
    vs = drc.check_device(r)
    assert "lead-lead" in {v.kind for v in vs}


def test_a_refusal_is_not_a_violation():
    """An honest refusal has nothing to short -- it must not be reported as a defect."""
    assert drc.check_device({"contacts": [], "leads": [], "msg": "too narrow"}) == []


def test_none_and_degenerate_polygons_are_skipped_not_crashed():
    r = {"contacts": [None, _sq(0, 0), np.zeros((0, 2))],
         "leads": [_sq(900, 900), None, _sq(0, 0)]}
    vs = drc.check_device(r)                     # contact 1 vs lead 2 is the only real pair
    assert all(v.i != v.j for v in vs)


def test_pad_rects_resolves_the_overloaded_pads_name():
    """`pads` means different things in the two forms, and they are not interchangeable:
    the engine dict holds landing RECTANGLES there, while the cockpit's namespace holds
    detected Pad OBJECTS and keeps the rectangles in `padrects`. Preferring "pads" on a
    namespace hands geometry code a Pad and dies deep inside a float()."""
    from types import SimpleNamespace

    assert drc.pad_rects({"pads": [(1.0, 2.0, 3.0, 4.0)]}) == [(1.0, 2.0, 3.0, 4.0)]
    ns = SimpleNamespace(pads=[SimpleNamespace(bbox=(9.0, 9.0, 1.0, 1.0))],
                         padrects=[(5.0, 6.0, 7.0, 8.0)])
    assert drc.pad_rects(ns) == [(5.0, 6.0, 7.0, 8.0)], "namespace must prefer padrects"


def test_clearance_catches_shapes_too_close_to_lift_off():
    """Disjoint polygons still merge if they are closer than the process can resolve."""
    r = {"contacts": [_sq(0, 0), _sq(14, 0)], "leads": [_sq(0, 0), _sq(14, 0)]}
    assert drc.check_device(r) == []                       # 4 px apart: not a hard short
    vs = drc.check_device(r, clearance=6.0)                # but under a 6 px min-gap it is
    assert "contact-contact" in {v.kind for v in vs}


def test_violation_point_lands_between_the_two_shapes():
    r = {"contacts": [_sq(0, 0), _sq(5, 0)], "leads": [_sq(0, 0), _sq(5, 0)]}
    v = [x for x in drc.check_device(r) if x.kind == "contact-contact"][0]
    assert 0.0 <= v.point[0] <= 15.0 and 0.0 <= v.point[1] <= 10.0


def test_format_violations_is_ascii_for_the_cp936_console():
    r = {"contacts": [_sq(0, 0), _sq(5, 0)], "leads": [_sq(0, 0), _sq(5, 0)]}
    s = drc.format_violations(drc.check_device(r))
    s.encode("gbk")                              # raises if a non-GBK char sneaks in
    assert "DRC violation" in s


# ------------------------------------------------- the cross-pattern invariant

class _Src:
    shape = (8000, 8000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), 210, np.uint8)


_KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)
_PATTERNS = ["fet2", "fet3", "hall"] + sorted(G.ETCH_SHAPES)


def _corpus(n=10):
    rng = np.random.default_rng(11)
    out = [np.array([[0., 0.], [480., 0.], [240., 415.7]]),          # equilateral
           np.array([[0., 0.], [480., 0.], [0., 360.]]),             # right
           np.array([[0., 0.], [600., 0.], [300., 90.]])]            # elongated
    for _ in range(n):
        L = rng.uniform(220, 800)
        W = rng.uniform(90, 700)
        out.append(np.array([[0., 0.], [L, 0.], [rng.uniform(0, L), W]]))
    return [t + np.array([2500., 2500.]) for t in out]


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_every_pattern_generates_drc_clean_devices(pattern):
    """No shipping pattern may hand back a device whose terminals are already connected.

    A refusal is fine (nothing to short); a SUCCESSFUL device with a short is not. This is
    the assertion that fails the day a depth/offset constant regresses -- the class of bug
    that hid in _gen_hall's 0.6/0.8 contact depths for the life of the repo.
    """
    ok = 0
    for tri in _corpus():
        d = G.generate_electrode_polys(_Src(), tri, pattern=pattern, pads=[],
                                       virtual_pads=True, **_KW)
        if not d.get("leads"):
            continue                                    # honest refusal
        ok += 1
        vs = drc.check_device(d)
        assert not vs, (f"{pattern} on triangle {tri.tolist()}: "
                        f"{drc.format_violations(vs)}")
    assert ok, f"{pattern} refused every triangle -- the check above proved nothing"


def test_the_hall_bar_specifically_is_clean_end_to_end():
    """The regression this module was written for."""
    tri = np.array([[0., 0.], [480., 0.], [240., 415.7]]) + np.array([2500., 2500.])
    d = G.generate_electrode_polys(_Src(), tri, pattern="hall", pads=[],
                                   virtual_pads=True, **_KW)
    assert len(d["contacts"]) == 6
    assert drc.check_device(d) == []
