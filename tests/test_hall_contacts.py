"""Hall contacts must never touch each other: two stripes that meet inside the flake
galvanically short their terminals, and a shorted V+/V- pair still routes, still exports,
and produces a confident-looking "Hall voltage" that is a measurement of the metal.

Before the depth caps in ``_gen_hall``, the equilateral case below built all six contacts
into ONE connected blob (7 overlapping pairs): each transverse probe went 0.8*Wd deep from
BOTH faces at the same station (1.6*Wd > Wd -- shorted on every flake, any aspect ratio),
and the 0.6*Wd longitudinal stripes met in the middle of any flake squatter than 1.2:1.
"""
from __future__ import annotations

import numpy as np
import pytest

import beamxplorer.electrodes.generate as G
from beamxplorer.electrodes.geometry import polygons_overlap

KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)
SIDE = 480.0


class Src:
    shape = (4000, 4000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), 210, np.uint8)


def _pairwise_overlaps(contacts):
    cons = [np.asarray(c, float) for c in contacts]
    return [(i, j) for i in range(len(cons)) for j in range(i + 1, len(cons))
            if polygons_overlap(cons[i], cons[j], 0.0)]


TRIANGLES = {
    # the reported worst case: squat flake, both failure modes at once
    "equilateral": np.array([[0.0, 0.0], [SIDE, 0.0], [SIDE / 2, SIDE * np.sqrt(3) / 2]]),
    "right": np.array([[0.0, 0.0], [480.0, 0.0], [0.0, 360.0]]),
    "skewed": np.array([[0.0, 0.0], [500.0, 0.0], [420.0, 140.0]]),
    # elongated: the regime where the uncapped 0.6*Wd longitudinal depth was already fine
    "elongated": np.array([[0.0, 0.0], [600.0, 0.0], [300.0, 90.0]]),
}


def _rot(v, deg):
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return v @ R.T


@pytest.mark.parametrize("name", sorted(TRIANGLES))
def test_hall_contacts_do_not_overlap(name):
    d = G.generate_electrode_polys(Src(), TRIANGLES[name], pattern="hall", pads=[],
                                   virtual_pads=True, **KW)
    # a refusal would make the overlap check vacuous -- these flakes must all generate
    assert len(d["contacts"]) == 6, (name, d["msg"])
    assert _pairwise_overlaps(d["contacts"]) == [], name


def test_hall_contacts_do_not_overlap_rotated():
    tri = _rot(TRIANGLES["equilateral"], 37.0) + np.array([900.0, 700.0])
    d = G.generate_electrode_polys(Src(), tri, pattern="hall", pads=[],
                                   virtual_pads=True, **KW)
    assert len(d["contacts"]) == 6, d["msg"]
    assert _pairwise_overlaps(d["contacts"]) == []


def test_too_small_for_separated_contacts_refuses_honestly():
    """When no depth can keep the six stripes apart, the answer is an explicit refusal --
    never a device whose terminals are pre-shorted."""
    tiny = TRIANGLES["equilateral"] * (30.0 / SIDE)
    d = G.generate_electrode_polys(Src(), tiny, pattern="hall", pads=[],
                                   virtual_pads=True, **KW)
    assert not d["leads"]
    assert "Hall contacts" in d["msg"]
