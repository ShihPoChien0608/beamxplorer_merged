"""AutoDraw project files (``.adproj``) and the chip-relative device id.

Two properties matter here and neither is visible from the outside:

**Loading redraws; it never re-routes.** A project stores the geometry, not the
click that produced it, because the operator's hand corrections are exactly what
a re-route would throw away. The GUI half of that claim is in
``test_autodraw_tab.py``; the serialization half is here — geometry has to
survive the JSON round-trip bit-for-bit, or "redraw" restores the wrong shape.

**A wrong chip site is worse than no chip site.** After exposure the sample is
unmounted for development and lift-off, so stage coordinates are gone; the
fiducial-relative site is the only way back to a device. ``fit_grid`` will
happily fit a lattice through mis-detected peaks, and nothing downstream can
tell that frame from a good one — so ``fit_chip_grid`` must refuse it rather
than hand back confident nonsense.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beamxplorer import project
from beamxplorer.electrodes import coordmap

SAMPLE = (Path(__file__).resolve().parents[1] / "beamxplorer" / "electrodes" /
          "data" / "sample_chip.bmp")


@pytest.fixture(scope="module")
def sample_chip():
    Image = pytest.importorskip("PIL.Image")
    if not SAMPLE.exists():
        pytest.skip(f"sample chip not present: {SAMPLE}")
    return np.asarray(Image.open(SAMPLE).convert("L"))


def _clean_grid(pitch=(100.0, 80.0), n=4, origin=(50.0, 40.0)):
    a = np.array([pitch[0], 0.0])
    b = np.array([0.0, pitch[1]])
    o = np.array(origin, float)
    centres = [o + c * a + r * b for r in range(n) for c in range(n)]
    g = coordmap.fit_grid(np.asarray(centres, float))
    assert g is not None, "fit_grid failed on a clean synthetic lattice"
    return g


# ------------------------------------------------------- numpy <-> plain JSON

def test_jsonify_makes_numpy_serializable():
    o = {"a": np.array([[1.0, 2.0], [3.0, 4.0]]), "b": np.float64(2.5),
         "c": [np.int64(3)], "d": np.bool_(True)}
    j = project.jsonify(o)
    json.dumps(j)                                   # must not raise
    assert j["a"] == [[1.0, 2.0], [3.0, 4.0]]
    assert isinstance(j["b"], float) and j["b"] == 2.5
    assert j["c"] == [3] and j["d"] is True


def test_geom_round_trip_restores_the_shapes_callers_expect():
    """Overlays index polys as arrays and pads as ``[x, y, w, h]`` tuples; the
    reload has to hand back those types, not lists of lists."""
    geom = {"contacts": [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])],
            "leads": [], "channel": [], "etch": [], "exposure": [],
            "pads": [(1.0, 2.0, 3.0, 4.0)], "detected": [(5.0, 6.0, 7.0, 8.0)]}
    back = project.geom_to_numpy(project.jsonify(geom))
    assert isinstance(back["contacts"][0], np.ndarray)
    assert back["contacts"][0].shape == (3, 2)
    assert back["pads"] == [(1.0, 2.0, 3.0, 4.0)]
    assert back["detected"] == [(5.0, 6.0, 7.0, 8.0)]
    assert back["leads"] == [] and back["exposure"] == []


def test_geom_round_trip_is_exact():
    """The point of storing geometry: a hand-moved vertex must come back at the
    coordinate the operator left it at, not near it."""
    lead = np.array([[17.5, 18.25], [30.0, 20.0], [30.0, 22.5], [17.5, 20.75]])
    back = project.geom_to_numpy(project.jsonify({"leads": [lead]}))
    assert np.array_equal(back["leads"][0], lead)


# ------------------------------------------------------------ save / load

def test_save_load_round_trip(tmp_path):
    tri = np.array([[10.0, 10.0], [30.0, 10.0], [20.0, 30.0]])
    devs = [{"triangle": tri, "outline": None,
             "geom": {"leads": [np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])],
                      "pads": [(1.0, 2.0, 3.0, 4.0)]},
             "eparams": {"wire_um": 1.0}, "epattern": "fet2",
             "forced": True, "edited": True}]
    proj = project.build(image="C:/x/img.png", scale=0.5076,
                         params={"wire_um": 1.0}, pattern="fet2",
                         devices=devs, grid=None)
    p = tmp_path / "s.adproj"
    project.save(p, proj)
    got = project.load(p)

    assert got["format"] == project.FORMAT
    assert got["pattern"] == "fet2" and got["scale"] == 0.5076
    d = got["devices"][0]
    assert d["elec_forced"] is True and d["elec_edited"] is True
    assert d["epattern"] == "fet2" and d["eparams"]["wire_um"] == 1.0
    assert np.allclose(np.asarray(d["triangle"], float), tri)
    assert d["centre_px"] == [20.0, 50.0 / 3.0]
    g = project.geom_to_numpy(d["geom"])
    assert g["leads"][0].shape == (3, 2)
    assert g["pads"] == [(1.0, 2.0, 3.0, 4.0)]


def test_load_rejects_a_file_that_is_not_a_project(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(ValueError):
        project.load(p)


def test_load_rejects_a_newer_schema(tmp_path):
    """Better to refuse than to silently drop fields this build cannot read."""
    p = tmp_path / "future.adproj"
    p.write_text(json.dumps({"format": project.FORMAT,
                             "version": project.VERSION + 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        project.load(p)


def test_default_path_sits_next_to_the_image():
    assert project.default_path("C:/x/frame.png").endswith("frame.adproj")


# --------------------------------------------------- the chip-relative site id

def test_site_id_re_derives_the_device_pixel():
    """The whole purpose: after a re-mount and re-scan, ``pixel_of(site) +
    offset`` has to land back on the device."""
    g = _clean_grid()
    node = np.asarray(g.pixel_of(2, 1), float).ravel()
    centre = (float(node[0]) + 7.0, float(node[1]) + 3.0)

    s = project.site_of(centre, g)
    assert (s["col"], s["row"]) == (2, 1)
    assert s["serial"] == 1 * g.cols + 2
    assert s["offset_px"] == pytest.approx([7.0, 3.0])

    re_node = np.asarray(g.pixel_of(s["col"], s["row"]), float).ravel()
    assert re_node[0] + s["offset_px"][0] == pytest.approx(centre[0])
    assert re_node[1] + s["offset_px"][1] == pytest.approx(centre[1])


def test_site_of_without_a_grid_is_none_not_a_guess():
    assert project.site_of((10.0, 10.0), None) is None


def test_build_stamps_a_site_on_each_device():
    g = _clean_grid()
    node = np.asarray(g.pixel_of(0, 1), float).ravel()
    tri = np.array([[node[0] - 10, node[1] - 10], [node[0] + 10, node[1] - 10],
                    [node[0], node[1] + 20]])
    proj = project.build(image=None, scale=0.5, params={}, pattern="fet2",
                         devices=[{"triangle": tri, "geom": {}}], grid=g)
    site = proj["devices"][0]["site"]
    assert site is not None and (site["col"], site["row"]) == (0, 1)


def test_build_without_a_grid_leaves_the_site_empty():
    """No fiducials in frame is normal, not an error — the device is still
    saved, just without a way back to it."""
    proj = project.build(image=None, scale=0.5, params={}, pattern="fet2",
                         devices=[{"triangle": np.array([[0.0, 0.0], [10.0, 0.0],
                                                         [5.0, 10.0]]),
                                   "geom": {}}], grid=None)
    assert proj["devices"][0]["site"] is None
    assert proj["devices"][0]["centre_px"] is not None


# ------------------------------------------------------ fitting the fiducials

def test_blank_frame_has_no_fiducial_grid():
    assert project.fit_chip_grid(np.zeros((300, 300), np.uint8)) is None


def test_bright_fiducials_are_found():
    """The bug this guards: ``detect_crosses`` defaults to ``polarity="dark"``,
    and the marks on a real chip are BRIGHT. With the wrong polarity the matched
    filter locks onto dozens of substrate features instead, and the site id
    silently degrades to None on every save."""
    n, pitch, arm, w = 700, 200, 14, 3
    img = np.full((n, n), 40, np.uint8)
    for r in range(3):
        for c in range(3):
            cx, cy = 120 + c * pitch, 120 + r * pitch
            img[cy - w:cy + w, cx - arm:cx + arm] = 230       # bright cross
            img[cy - arm:cy + arm, cx - w:cx + w] = 230
    g = project.fit_chip_grid(img, arm_px=arm, width_px=w)
    assert g is not None, "bright fiducials must be found (polarity='auto')"
    assert g.residual_px < 0.05 * min(g.pitch)


def test_real_chip_yields_a_usable_site(sample_chip):
    """End to end on real data: the sample chip's marks are bright, and its
    lattice must fit tightly enough to trust."""
    g = project.fit_chip_grid(sample_chip)
    assert g is not None, "no fiducial grid on the real sample chip"
    pitch = min(g.pitch)
    assert g.residual_px < 0.05 * pitch

    node = np.asarray(g.pixel_of(1, 1), float).ravel()
    centre = (float(node[0]) + 12.0, float(node[1]) - 7.0)
    s = project.site_of(centre, g)
    assert (s["col"], s["row"]) == (1, 1)
    assert s["offset_px"] == pytest.approx([12.0, -7.0])


def _grid(residual, pitch=75.0, n=8):
    return coordmap.GridMap(a=np.array([pitch, 0.0]), b=np.array([0.0, pitch]),
                            origin=np.zeros(2), cols=n, rows=n,
                            index=np.zeros((n, 2), int), residual_px=residual)


@pytest.fixture
def _four_crosses(monkeypatch):
    """Enough detections to reach the fit, so the tests below isolate the fit's
    own quality check."""
    fake = [SimpleNamespace(xy=np.array([float(i) * 75.0, 0.0]), score=1.0)
            for i in range(8)]
    monkeypatch.setattr(coordmap, "detect_crosses", lambda *a, **k: fake)
    return fake


def test_a_fitted_noise_lattice_is_refused(_four_crosses, monkeypatch):
    """The guard that matters, pinned at the threshold.

    ``fit_grid`` returns a lattice even when fitted through mis-detected peaks.
    Measured on the real sample chip: the true fiducial grid fits at
    residual/pitch ~= 0.001, while searching it for DARK crosses (its marks are
    bright) finds ~64 spurious peaks that still fit a 29x26 "lattice" at ~0.33.
    Accepting that would stamp confidently wrong sites onto every device —
    undetectable once the chip is unmounted, which is the one moment the id
    exists for.
    """
    monkeypatch.setattr(coordmap, "fit_grid",
                        lambda *a, **k: _grid(residual=24.4))    # 0.33 of pitch
    assert project.fit_chip_grid(np.zeros((100, 100), np.uint8)) is None


def test_a_tight_lattice_is_accepted(_four_crosses, monkeypatch):
    """The other side of the same threshold: a real fit must not be thrown away."""
    good = _grid(residual=1.18)                                  # 0.016 of pitch
    monkeypatch.setattr(coordmap, "fit_grid", lambda *a, **k: good)
    assert project.fit_chip_grid(np.zeros((100, 100), np.uint8)) is good


def test_a_degenerate_pitch_is_refused(_four_crosses, monkeypatch):
    monkeypatch.setattr(coordmap, "fit_grid",
                        lambda *a, **k: _grid(residual=0.0, pitch=0.0))
    assert project.fit_chip_grid(np.zeros((100, 100), np.uint8)) is None


def test_fit_chip_grid_never_raises_on_junk_input():
    """Tracing fiducials is a bonus on every save; it must never be what breaks
    one."""
    assert project.fit_chip_grid(np.zeros((4, 4), np.uint8)) is None
    assert project.fit_chip_grid(np.full((50, 50), 255, np.uint8)) is None
