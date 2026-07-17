"""A click grows the flake under it — not the field it sits in.

The operator reported recognition "taking a large area", with a screenshot: the
picked triangle and traced outline both spanning ~700 px across a field of ~40 px
flakes, and electrodes routed to that fiction. Internally consistent, completely
wrong, and it looks like a device — which is what makes it dangerous.

Cause: image-global quantities driving a click-local decision.

* ``bg = np.median(img)`` — on a dense map the "background" was measured over a
  whole chip of flakes, pads and marks rather than the substrate beside the
  flake, so the seed->background gap shrank and the tolerance loosened.
* ``max_area_frac=0.7`` — the only runaway guard, and relative to the image, so
  it permitted a blob 70% of whatever it was handed. Against a ~2 k px flake that
  is not a guard.
* The caller's only check was "does the outline contain the triangle's centroid",
  which a blob covering most of the frame passes trivially.

Measured on the real map, a single click grew to 489 k px — 1723x its own picked
triangle. These pin the bounds that stop it.
"""
from __future__ import annotations

import numpy as np
import pytest

from beamxplorer.electrodes import smartselect as ss


def _dense_field(n=9, step=60, size=18, bg=185, fg=140):
    """A bright substrate tiled with dark blobs ~step apart — the geometry that
    makes a flood run away: many similar objects, narrow gaps."""
    H = W = n * step
    img = np.full((H, W), bg, np.uint8)
    for iy in range(n):
        for ix in range(n):
            cy, cx = iy * step + step // 2, ix * step + step // 2
            img[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2] = fg
    return img


def _bridged_cluster(n=5, step=60, size=18, bg=200, bridge=168, fg=140):
    """A bright substrate with a CLUSTER of blobs joined by a mid-tone bridge.

    Sized so the leak is the dangerous kind: big enough to be nonsense (~30 k px,
    >10x a real blob) but well under ``max_area_frac * H * W``, so the existing
    relative guard waves it through. That is the case the reported bug was — a
    blob 1723x its triangle that no bound refused. A leak that swallows the whole
    image would be caught by the old guard and would prove nothing.
    """
    H = W = 600
    img = np.full((H, W), bg, np.uint8)
    o = (H - n * step) // 2
    img[o:o + n * step, o:o + n * step] = bridge        # the connecting substrate
    for iy in range(n):
        for ix in range(n):
            cy, cx = o + iy * step + step // 2, o + ix * step + step // 2
            img[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2] = fg
    return img


# ------------------------------------------------------ local background

def test_local_background_reads_the_substrate_beside_the_click():
    """Not the whole image: on a dense field the global median is dragged toward
    the objects, which is what collapsed the seed->background gap."""
    img = _dense_field()
    seed = (270, 270)                      # on a blob
    local = ss.local_background(img, seed)
    assert local > float(img[seed[1], seed[0]]), (
        "background must read brighter than the dark object under the click")
    assert local >= 180, f"local background {local} looks like it sampled objects"


def test_local_background_falls_back_when_the_annulus_is_off_the_image():
    img = _dense_field()
    v = ss.local_background(img, (2, 2), radii=(4000, 8000))
    assert v == pytest.approx(float(np.median(img)))


# ------------------------------------------------------ the absolute ceiling

def test_max_area_px_refuses_a_runaway():
    """The bound that actually stopped the reported bug. max_area_frac cannot:
    it is a fraction of the image, so it scales with whatever it is handed."""
    img = _bridged_cluster()
    seed = (300, 300)
    # tol=35 reaches the 168 bridge from the 140 blob but not the 200 substrate,
    # so the fill takes the whole cluster and stops — a big, plausible-looking,
    # completely wrong object.
    leaked = ss.smart_select(img, seed, tolerance=35)
    assert leaked is not None, "fixture produced nothing — the test proves nothing"
    assert leaked.sum() > 20_000, f"leak only {leaked.sum()} px — not a runaway"
    assert leaked.sum() < 0.7 * img.size, (
        "leak exceeds max_area_frac, so the OLD guard would catch it and this "
        "test would pass without the new ceiling")
    bounded = ss.smart_select(img, seed, tolerance=35, max_area_px=2_000)
    assert bounded is None, "an absolute ceiling must refuse the runaway"


def test_max_area_px_does_not_refuse_a_real_object():
    img = _dense_field()
    m = ss.smart_select(img, (270, 270), max_area_px=2_000)
    assert m is not None, "the ceiling must not reject a legitimate flake"
    assert m.sum() < 2_000


def test_the_tighter_of_the_two_ceilings_wins():
    img = _bridged_cluster()
    m = ss.smart_select(img, (300, 300), tolerance=35,
                        max_area_frac=0.9, max_area_px=2_000)
    assert m is None, "max_area_px must bind even when max_area_frac is loose"


# ------------------------------------------------- the caller's cross-check

def test_outline_vs_triangle_ratio_catches_what_containment_cannot():
    """The guard that was missing. A leaked blob contains the triangle's centroid
    trivially, so containment alone passed it; area disagrees loudly."""
    from beamxplorer.gui.tabs.autodraw_tab import _OUTLINE_MAX_TRI_RATIO, _poly_area

    tri = np.array([[100.0, 100.0], [140.0, 100.0], [120.0, 135.0]])
    # A blob 40x the triangle, centred on it — passes containment, fails area.
    c = tri.mean(0)
    big = np.array([[c[0] - 200, c[1] - 200], [c[0] + 200, c[1] - 200],
                    [c[0] + 200, c[1] + 200], [c[0] - 200, c[1] + 200]])
    ratio = _poly_area(big) / _poly_area(tri)
    assert ratio > _OUTLINE_MAX_TRI_RATIO, (
        f"fixture blob is only {ratio:.1f}x the triangle — not a leak")

    # An honest outline: modestly larger than its inscribed triangle.
    honest = np.array([[95.0, 95.0], [145.0, 95.0], [145.0, 140.0], [95.0, 140.0]])
    assert _poly_area(honest) / _poly_area(tri) < _OUTLINE_MAX_TRI_RATIO, (
        "a real outline must not be mistaken for a leak")


def test_the_click_ceiling_is_small_against_the_crop():
    """A sanity bound on the constant itself: it must be a small slice of the
    click window, or it is decorative."""
    from beamxplorer.gui.tabs.autodraw_tab import _CLICK_WIN, _SMART_MAX_AREA_PX
    assert _SMART_MAX_AREA_PX < 0.25 * (2 * _CLICK_WIN) ** 2


# ------------------------------------- the click path's equilateral gate

def test_the_click_picker_rejects_a_sliver_fit():
    """The batch detector has gated on interior angles [37,83] since the V2
    tuning that took precision 46%->65% — it is what rejects sliver / merged-clump
    / grid-cross-spanning fits. The CLICK picker never had it, so it accepted
    them and handed them to the router as a device.

    score/residual cannot see this: a three-line fit across two touching flakes
    is a GOOD fit to the WRONG object. Shape is what disagrees.
    """
    from beamxplorer.electrodes import triangles_v2 as T2

    # A long thin bar: any triangle fitted to it is a sliver.
    img = np.full((300, 300), 0.85)
    # 60 x 200 bar. Measured: the ungated picker fits it with interior angles
    # [0, 90, 90] -- a perfectly degenerate sliver, and a HIGH-scoring fit, which
    # is the point: score/residual are happy, the shape is nonsense.
    img[120:180, 60:260] = 0.35
    seed = (150, 150)
    loose = T2.pick_triangle_by_click_v2(img, seed, angle_min=0, angle_max=180)
    gated = T2.pick_triangle_by_click_v2(img, seed)
    if loose is None:
        pytest.skip("fixture produced no fit even ungated — proves nothing")
    ang = T2._interior_angles_deg(np.asarray(loose, float))
    assert not np.all((ang > 37) & (ang < 83)), (
        f"fixture fit is equilateral {np.round(ang)} — not a sliver")
    assert gated is None, (
        f"the gate passed a sliver with angles {np.round(ang)}")


def test_the_click_gate_matches_the_batch_gate():
    """Same band, or the two paths disagree about what a flake is."""
    import inspect
    from beamxplorer.electrodes import triangles_v2 as T2
    click = inspect.signature(T2.pick_triangle_by_click_v2).parameters
    batch = inspect.signature(T2.detect_material_triangles_v2).parameters
    assert click["angle_min"].default == batch["angle_min"].default
    assert click["angle_max"].default == batch["angle_max"].default
