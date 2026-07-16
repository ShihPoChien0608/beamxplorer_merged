"""recognize.py routes through the ONE electrode engine, not a copy of it.

recognize.py used to carry its own byte-identical duplicate of
``beamxplorer/electrodes/generate.py`` -- ~1280 lines, 27 of 29 functions identical once
imports were rewired. That is not a style complaint: it silently broke twice. A pad
provenance change had to be applied to both copies to take effect, and the etch shapes and
virtual pads landed in the package copy only, so ``recognize.py --gui`` and its autogen
quietly built older devices than the SDK did, with no error anywhere.

These tests pin the property that prevents a third time: same objects, one registry.
"""
from __future__ import annotations

import ast

import numpy as np
import pytest

import recognize as R
import beamxplorer.electrodes.generate as G


def test_recognize_uses_the_generator_object_itself():
    """Not "an equivalent function" -- the same object. Anything weaker is a copy again."""
    assert R.generate_electrode_polys is G.generate_electrode_polys
    assert R._bridge_components is G._bridge_components
    assert R._route_n is G._route_n
    assert R.detect_pads_in_region is G.detect_pads_in_region
    assert R.ETCH_SHAPES is G.ETCH_SHAPES


def test_recognize_does_not_redefine_the_engine():
    """The structural claim, checked against the source: recognize.py must not define a
    top-level function that generate.py already owns. This is the test that fails if someone
    pastes the engine back in."""
    gen_funcs = {n.name for n in ast.parse(open(G.__file__, encoding="utf-8").read()).body
                 if isinstance(n, ast.FunctionDef)}
    rec_funcs = {n.name for n in ast.parse(open(R.__file__, encoding="utf-8").read()).body
                 if isinstance(n, ast.FunctionDef)}
    assert not (gen_funcs & rec_funcs), ("recognize.py re-defines engine functions: %s"
                                         % sorted(gen_funcs & rec_funcs))


def test_the_new_shapes_are_reachable_from_recognize():
    assert {"rect_bar", "cross", "ribbon", "corbino"} <= set(R.ETCH_SHAPES)


def test_gui_pattern_list_and_engine_registry_agree():
    """The drift that let this file offer a different device set than the engine could build.
    ``_check_pattern_registry`` runs at import; call it directly so the failure is legible."""
    R._check_pattern_registry()
    assert set(R.ELECTRODE_PATTERNS.values()) >= set(R.ETCH_SHAPES)
    assert R.ELECTRODE_PATTERNS["Hall bar + etch"] == "hallbar"


def test_recognize_only_surface_survived_the_deletion():
    """The de-dup deleted 1294 lines; everything that is genuinely recognize.py's must remain."""
    for name in ("load_image", "recognize", "open_source", "resolve_source", "list_samples",
                 "diagnose_generation", "build_electrode_layout", "autogen",
                 "_exposure_pathpatch", "_diagnose_collisions", "_summarize_diagnosis"):
        assert callable(getattr(R, name)), name
    assert R._LIFTOFF_GAP_UM == 0.6
    assert callable(R._ArraySource)


def test_tuning_levers_live_on_the_engine():
    """They moved WITH the engine. Rebinding a name on recognize.py would not reach the
    engine's own globals, so the levers must be reached through the module object."""
    assert R._gen is G
    assert G._ROUTE_N_CORRIDORS is True
    assert G._FETN_PITCH_FACTORS


def test_census_and_tools_entry_points_still_exist():
    """census.py imports recognize for open_source; tools/ for load_image. Neither touched
    the engine, so the de-dup must not have disturbed them."""
    assert callable(R.open_source)
    assert callable(R.load_image)


# ------------------------------------------------- the features arrive through recognize

@pytest.fixture(scope="module")
def chip():
    from beamxplorer.electrodes import detect_contact_pads, _imageops as io
    arr, _info = R.load_image("beamxplorer/electrodes/data/sample_chip.bmp")
    u8, d = io.read_gray(arr)
    pads = detect_contact_pads(d, 0.85, 0.004)
    det = R.recognize(arr, method="v2")
    pad_c = np.mean([np.asarray(p.center, float) for p in pads], axis=0)
    v = min([np.asarray(t, float) for t in det.vertices],
            key=lambda t: float(np.hypot(*(t.mean(0) - pad_c))))
    return R._ArraySource(u8), v, pads


def test_chip_routes_through_recognize(chip):
    src, v, pads = chip
    d = R.generate_electrode_polys(src, v, pattern="fet2", pads=pads, wire_px=2.6,
                                   gap_px=6.0, timeout_s=30)
    assert d["leads"], d["msg"]


def test_virtual_pads_reach_recognize(chip):
    """The point of the port: a padless substrate now routes from recognize.py too."""
    src, v, _pads = chip
    d = R.generate_electrode_polys(src, v, pattern="fet2", pads=[], virtual_pads=True,
                                   wire_px=2.6, gap_px=6.0, timeout_s=30)
    assert d["leads"]
    assert all(b is not None for b in d["detected"])


def test_etch_around_reaches_recognize(chip):
    src, v, pads = chip
    d = R.generate_electrode_polys(src, v, pattern="fet2", pads=pads, etch_around=True,
                                   wire_px=2.6, gap_px=6.0, timeout_s=30)
    assert d["leads"] and d["exposure"] and d["channel"]


def test_diagnostics_still_drive_the_shared_engine(chip):
    """recognize.py's diagnose_generation calls engine privates; the de-dup must not have
    stranded them."""
    src, v, pads = chip
    r = R.diagnose_generation(src, v, pattern="fet2", pads=pads, wire_px=2.6, gap_px=6.0)
    assert set(r) >= {"trials", "result", "forced", "collisions", "summary", "ok"}
