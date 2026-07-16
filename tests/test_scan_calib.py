"""Camera<->stage calibration, the stitched mosaic's pixel<->stage map, and the
AutoDraw tab's scan wiring.

The bug these guard: ``_do_scan`` used to synthesise ``M = diag(upp, -upp)`` from
the µm/px scale alone. That matrix asserts the camera is exactly square to the
stage. The rig's own ``phase1_calib.json`` says otherwise (it measures a ~0.03°
rotation, unequal col/row scale and a slight skew), and because ``stitch_scan``
anchors every tile with M -- the phase-correlation refinement is routinely
rejected on a periodic pad lattice -- that error is not noise that averages out
but a constant that accumulates into drift across the mosaic.

The scan tests run against the built-in SimServer, whose camera returns the same
frame regardless of stage position. That is not a limitation here, it is the
point: identical tiles give the phase correlation nothing to lock onto, so the
scan falls back to M-anchoring -- exactly the regime the fix is about.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from beamxplorer import autorun as ar

CALIB = Path(__file__).resolve().parents[1] / "notebooks" / "phase1_calib.json"


@pytest.fixture(scope="module")
def sim():
    from beamxplorer.gui.simserver import SimServer
    s = SimServer(port=0)
    s.start()
    yield s
    s.stop()


@pytest.fixture
def bx(sim):
    from beamxplorer import BeamXplorer
    c = BeamXplorer(host="127.0.0.1", port=sim.port, transport="tcp", timeout=5.0)
    c.connect()
    yield c
    try:
        c.close()
    except Exception:
        pass


# ------------------------------------------------------------ load_calib

def test_load_calib_reads_the_rig_matrix():
    assert CALIB.is_file(), "the repo ships a measured phase1_calib.json"
    info = ar.load_calib(CALIB)
    assert info["M_lin"].shape == (2, 2)
    assert info["det"] < 0, "image y is down: the map must include the reflection"
    assert abs(info["rotation_deg"]) > 0.01, "the rig measured a real rotation"
    assert 0.4 < info["um_per_px"] < 0.6
    assert "rot" in info["summary"]


def test_load_calib_carries_the_rotation_a_scale_only_M_throws_away():
    """The heart of the fix: off-diagonal terms exist and are NOT zero."""
    info = ar.load_calib(CALIB)
    M = info["M_lin"]
    assert M[0, 1] != 0.0 and M[1, 0] != 0.0
    scale_only = ar.M_lin_from_scale(info["um_per_px"])
    assert scale_only[0, 1] == 0.0 and scale_only[1, 0] == 0.0
    # ...and the two matrices genuinely disagree about where a far pixel lands
    far = np.array([1600.0, 900.0])
    assert np.linalg.norm(M @ far - scale_only @ far) > 0.3   # microns


def test_load_calib_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="no such calibration file"):
        ar.load_calib(tmp_path / "nope.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        ar.load_calib(bad)

    nom = tmp_path / "nom.json"
    nom.write_text(json.dumps({"umPerPx": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match='missing the "M" key'):
        ar.load_calib(nom)

    sing = tmp_path / "sing.json"
    sing.write_text(json.dumps({"M": [[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]]}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="singular"):
        ar.load_calib(sing)


def test_M_lin_from_scale():
    M = ar.M_lin_from_scale(0.5)
    assert np.allclose(M, [[0.5, 0.0], [0.0, -0.5]])
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            ar.M_lin_from_scale(bad)


# ------------------------------------------------ mosaic pixel<->stage map

@pytest.mark.parametrize("use_calib", [False, True])
def test_mosaic_roundtrip_is_exact(use_calib):
    """stage_of / pixel_of must invert each other exactly -- including under a
    rotated calibration, which is the whole point of loading one."""
    M_lin = ar.load_calib(CALIB)["M_lin"] if use_calib else ar.M_lin_from_scale(0.51)
    m = ar.mosaic_from_image(np.zeros((400, 600), np.uint8), M_lin,
                             um_per_px=0.51, stage_ref=(1234.5, -678.25))
    pts = np.array([[0.0, 0.0], [599.0, 399.0], [123.4, 56.7], [299.5, 199.5]])
    back = m.pixel_of(m.stage_of(pts))
    assert np.allclose(back, pts, atol=1e-9)
    # and the single-point form keeps its shape
    one = m.stage_of((10.0, 20.0))
    assert one.shape == (2,)
    assert np.allclose(m.pixel_of(one), [10.0, 20.0], atol=1e-9)


def test_mosaic_stage_of_matches_the_calibration():
    """A pixel offset from the reference maps by M_lin exactly."""
    M_lin = ar.load_calib(CALIB)["M_lin"]
    m = ar.mosaic_from_image(np.zeros((200, 200), np.uint8), M_lin,
                             um_per_px=0.51, pix_ref=(0.0, 0.0), stage_ref=(0.0, 0.0))
    d = m.stage_of((100.0, 50.0))
    assert np.allclose(d, M_lin @ np.array([100.0, 50.0]))


# ------------------------------------------------------- stitch_scan (sim)

def test_stitch_scan_preserves_the_calibration_and_roundtrip(bx):
    """A scan driven with the real calibration must keep that exact map on the
    mosaic, and the mosaic's round-trip must still be exact."""
    M = ar.load_calib(CALIB)["M"]                  # 2x3, as the tab passes it
    M_lin = ar.M_lin_from_calib(M)
    mosaic = ar.stitch_scan(bx, M, grid=(2, 2), overlap=0.3, center=True,
                            square=True, autofocus="off", settle=0.0,
                            downsample=4)
    assert np.allclose(mosaic.M_lin, M_lin), "the scan must not re-synthesise M"
    assert mosaic.image.ndim == 2 and mosaic.image.size > 0
    assert len(mosaic.tiles) == 4
    assert all("refined" in t for t in mosaic.tiles)

    pts = np.array([[0.0, 0.0], [10.0, 20.0],
                    [float(mosaic.image.shape[1] - 1),
                     float(mosaic.image.shape[0] - 1)]])
    assert np.allclose(mosaic.pixel_of(mosaic.stage_of(pts)), pts, atol=1e-7)

    # the anchor is exact by construction: tile 0's centre pixel IS its stage pos
    assert np.allclose(mosaic.stage_of(mosaic.pix_ref), mosaic.stage_ref, atol=1e-9)


def test_scan_on_a_featureless_field_falls_back_to_M(bx):
    """The sim returns a position-independent frame, so the correlation cannot
    lock: tiles must be M-anchored, which is precisely why M must be measured."""
    M = ar.load_calib(CALIB)["M"]
    mosaic = ar.stitch_scan(bx, M, grid=(2, 1), overlap=0.3, center=True,
                            square=True, autofocus="off", settle=0.0,
                            downsample=4)
    assert not any(t["refined"] for t in mosaic.tiles)
    # ...and self-calibration must then REFUSE rather than echo M back
    assert ar.fit_M_lin_from_scan(mosaic) is None


def test_fit_M_lin_from_scan_recovers_a_known_map():
    """With refined tiles the fit inverts back to the matrix that placed them."""
    M_lin = ar.load_calib(CALIB)["M_lin"]
    M_inv = np.linalg.inv(M_lin)
    stages = np.array([[0.0, 0.0], [700.0, 0.0], [0.0, 500.0], [700.0, 500.0]])
    tiles = [{"off": M_inv @ s, "stage": s, "refined": True} for s in stages]
    mosaic = ar.mosaic_from_image(np.zeros((10, 10), np.uint8), M_lin, um_per_px=0.5)
    mosaic.tiles = tiles
    got = ar.fit_M_lin_from_scan(mosaic)
    assert got is not None
    assert np.allclose(got, M_lin, atol=1e-6)


def test_fit_M_lin_from_scan_refuses_degenerate_input():
    M_lin = ar.M_lin_from_scale(0.5)
    mosaic = ar.mosaic_from_image(np.zeros((10, 10), np.uint8), M_lin, um_per_px=0.5)
    mosaic.tiles = []
    assert ar.fit_M_lin_from_scan(mosaic) is None
    # collinear stage moves cannot determine a 2-D map
    mosaic.tiles = [{"off": np.array([i * 10.0, 0.0]), "stage": np.array([i * 5.0, 0.0]),
                     "refined": True} for i in range(4)]
    assert ar.fit_M_lin_from_scan(mosaic) is None


# ------------------------------------------------------------- the GUI tab

@pytest.fixture(scope="module")
def cockpit(sim):
    """One withdrawn cockpit for the module (no mainloop; `root.update()` pumps it).

    Module-scoped deliberately: a fresh Tk root + CockpitApp per test churns TCP
    connections against the sim and the later ones intermittently fail to connect
    in time. Reusing one app makes the suite deterministic; the tests below set
    every field they depend on, so there is no shared state to leak.
    """
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except Exception as e:                     # headless: no display
        pytest.skip(f"no Tk display: {e}")
    root.withdraw()
    from beamxplorer.gui.app import CockpitApp
    app = CockpitApp(root, host="127.0.0.1", port=sim.port, transport="tcp",
                     autoconnect=True)
    deadline = time.time() + 20.0
    while time.time() < deadline and not app.bridge.connected:
        root.update()
        time.sleep(0.02)
    # Not connecting is a real failure, not a reason to quietly skip: these tests
    # exist to catch the scan handing stitch_scan the wrong matrix.
    assert app.bridge.connected, "cockpit failed to connect to the SimServer"
    yield app, root
    try:
        app.bridge.close()
    except Exception:
        pass
    root.destroy()


def _autodraw_tab(app):
    for attr in vars(app).values():
        if type(attr).__name__ == "AutoDrawTab":
            return attr
    for tab in getattr(app, "tabs", {}).values() if isinstance(
            getattr(app, "tabs", None), dict) else getattr(app, "tabs", []):
        if type(tab).__name__ == "AutoDrawTab":
            return tab
    pytest.skip("AutoDraw tab not found on the cockpit")


def test_tab_loads_the_calibration(cockpit):
    app, root = cockpit
    tab = _autodraw_tab(app)
    tab._calib.var.set(str(CALIB))
    info = tab._show_calib()
    assert info is not None
    assert abs(info["rotation_deg"]) > 0.01
    assert info["M_lin"].shape == (2, 2)


def test_tab_reports_an_unusable_calibration_instead_of_guessing(cockpit, tmp_path):
    app, root = cockpit
    tab = _autodraw_tab(app)
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    tab._calib.var.set(str(bad))
    assert tab._show_calib() is None
    info, why = tab._load_calib()
    assert info is None and "JSON" in why


def test_scan_passes_the_calibrated_M_to_stitch_scan(cockpit, monkeypatch):
    """The regression guard: _do_scan must hand stitch_scan the MEASURED matrix,
    not a rotation-free one rebuilt from the scale field."""
    app, root = cockpit
    tab = _autodraw_tab(app)
    seen = {}

    def fake_stitch(bx_, M, **kw):
        seen["M"] = np.asarray(M, float)
        raise RuntimeError("stop here - M captured")

    monkeypatch.setattr(tab._mods["autorun"], "stitch_scan", fake_stitch)
    tab._calib.var.set(str(CALIB))
    tab._show_calib()
    tab._do_scan()
    deadline = time.time() + 10.0
    while time.time() < deadline and "M" not in seen:
        root.update()
        time.sleep(0.02)
    assert "M" in seen, "stitch_scan was never called"
    expect = ar.load_calib(CALIB)["M"]
    assert np.allclose(seen["M"], expect), "the scan dropped the calibration"
    assert seen["M"][0, 1] != 0.0, "the camera rotation was thrown away"


def test_scan_without_calibration_still_runs_on_the_scale(cockpit, monkeypatch):
    """No calibration is a warning, not a failure -- an uncalibrated rig must
    still be able to scan."""
    app, root = cockpit
    tab = _autodraw_tab(app)
    seen = {}

    def fake_stitch(bx_, M, **kw):
        seen["M"] = np.asarray(M, float)
        raise RuntimeError("stop here - M captured")

    monkeypatch.setattr(tab._mods["autorun"], "stitch_scan", fake_stitch)
    tab._calib.var.set("")
    tab._upp.set("0.5")
    tab._do_scan()
    deadline = time.time() + 10.0
    while time.time() < deadline and "M" not in seen:
        root.update()
        time.sleep(0.02)
    assert "M" in seen
    assert np.allclose(seen["M"], [[0.5, 0.0], [0.0, -0.5]])
