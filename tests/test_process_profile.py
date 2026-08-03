"""The process profile: the physical numbers, in microns, in one place.

The value of this module is entirely in it agreeing with the code that already converts
µm to pixels. A second conversion path that disagrees with the first is worse than no
profile at all -- you would design against one set of numbers and fabricate with another.
So the load-bearing test here is the one pinning `resolve()` to the AutoDraw tab's own
arithmetic.
"""
from __future__ import annotations

import json

import pytest

from beamxplorer.electrodes import process as P


def test_defaults_reproduce_todays_shipped_values():
    """Adopting a profile must change nothing until you change the profile. These are the
    values `prefs.BUILTIN` has always carried."""
    from beamxplorer import prefs

    d = P.default_profile()
    assert d.wire_um == prefs.BUILTIN["wire_um"]
    assert d.gap_um == prefs.BUILTIN["gap_um"]
    assert d.overhang_um == prefs.BUILTIN["overhang_um"]
    assert d.wide_mult == prefs.BUILTIN["wide_mult"]


def test_resolve_matches_the_autodraw_tabs_own_arithmetic():
    """The whole point: one conversion, not two that drift. The tab computes
    wire_px = max(0.5, wire_um * ppu) and gap_px = max(1.0, gap_um * ppu)."""
    prof = P.ProcessProfile(name="t", wire_um=1.5, gap_um=2.0, overhang_um=7.0,
                            wide_mult=10.0)
    ppu = 2.0
    got = prof.resolve(ppu)
    assert got["wire_px"] == pytest.approx(max(0.5, 1.5 * ppu))
    assert got["gap_px"] == pytest.approx(max(1.0, 2.0 * ppu))
    assert got["overhang_px"] == pytest.approx(7.0 * ppu)
    assert got["wide_mult"] == 10.0


def test_resolve_applies_the_same_floors_the_tab_does():
    """A tiny wire at a coarse scale must not resolve to a sub-pixel width."""
    prof = P.ProcessProfile(name="t", wire_um=0.01, gap_um=0.01)
    got = prof.resolve(1.0)
    assert got["wire_px"] == 0.5 and got["gap_px"] == 1.0


def test_resolve_refuses_a_nonsense_scale():
    with pytest.raises(ValueError, match="ppu must be positive"):
        P.default_profile().resolve(0.0)


def test_the_pad_grid_pitch_is_pad_plus_gap():
    d = P.default_profile()
    assert (d.pad_um, d.pad_gap_um) == (150.0, 100.0)
    assert d.pad_pitch_um == 250.0
    assert d.pad_array_kwargs() == {"pad": 150.0, "gap": 100.0}
    assert d.pad_array_kwargs(ppu=2.0) == {"pad": 300.0, "gap": 200.0}


def test_pad_array_kwargs_drive_the_real_generator():
    """It must actually feed testpattern.pad_array, not just look like it would."""
    from beamxplorer.electrodes import testpattern as tp

    a = tp.pad_array(3, 3, **P.default_profile().pad_array_kwargs(), skip_center=True)
    assert len(a) == 8


def test_blank_shape_limits_are_omitted_not_sent_as_zero():
    """Blank means 'fit the largest that fits' -- sending 0 asks for a degenerate shape."""
    assert P.ProcessProfile(name="t").shape_params(2.0) == {}
    p = P.ProcessProfile(name="t", min_feature_um=0.6, edge_clearance_um=1.5)
    assert p.shape_params(2.0) == {"min_width": 1.2, "margin": 3.0}


# ------------------------------------------------------------- the DRC clearance

def test_drc_clearance_is_off_by_default():
    """Raising it changes which designs get flagged, so it must be a deliberate act."""
    assert P.default_profile().liftoff_min_gap_um == 0.0
    assert P.default_profile().drc_clearance_px(2.0) == 0.0


def test_a_liftoff_gap_makes_the_drc_ask_the_stronger_question():
    """Two shapes 4 px apart are not a hard short, but they merge under a 6 px min-gap."""
    import numpy as np
    from beamxplorer.electrodes import drc

    def sq(x0, y0, w=10.0):
        return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + w], [x0, y0 + w]], float)

    device = {"contacts": [sq(0, 0), sq(14, 0)], "leads": [sq(0, 0), sq(14, 0)]}
    prof = P.ProcessProfile(name="t", liftoff_min_gap_um=3.0)
    ppu = 2.0
    assert prof.drc_clearance_px(ppu) == 6.0
    assert drc.check_device(device) == []                       # not a hard short
    assert drc.check_device(device, clearance=prof.drc_clearance_px(ppu))


# ----------------------------------------------------------------- round tripping

def test_round_trips_through_json(tmp_path):
    prof = P.BUILTIN_PROFILES["405nm-liftoff"]
    f = tmp_path / "proc.json"
    prof.save(f)
    assert P.ProcessProfile.load(f) == prof
    assert json.loads(f.read_text(encoding="utf-8"))["schema"] == P.SCHEMA


def test_an_unknown_key_is_refused_rather_than_ignored(tmp_path):
    """A typo'd key would otherwise leave the real value at its default, and you would
    fabricate against a number you thought you had changed."""
    with pytest.raises(ValueError, match="unknown key"):
        P.ProcessProfile.from_dict({"name": "t", "wire_umm": 2.0})


def test_with_values_varies_one_field_and_refuses_a_typo():
    p = P.default_profile()
    assert p.with_values(wire_um=3.0).wire_um == 3.0
    assert p.wire_um == 1.0, "profiles are immutable"
    with pytest.raises(ValueError, match="unknown profile field"):
        p.with_values(wire_umm=3.0)


def test_builtin_profiles_are_self_consistent():
    for name, prof in P.BUILTIN_PROFILES.items():
        assert prof.name == name
        assert prof.wire_um > 0 and prof.gap_um > 0
        assert prof.pad_pitch_um > prof.pad_um
        r = prof.resolve(2.0)
        assert r["wire_px"] > 0 and r["gap_px"] > 0
        if prof.min_feature_um is not None:
            assert prof.min_feature_um <= prof.wire_um, (
                f"{name}: a min feature above the wire width would refuse its own wires")
