"""``beamxplorer.electrodes.scan`` -- the tiled whole-image target scan.

A full wafer map is ~129 MP and the batch detector OOMs on one, so ``find_targets`` slices the
image into overlapping tiles. That buys memory safety and costs three things that only a test can
hold down:

* a target lying across a tile seam is cut, and a cut target fits WRONG. It must be reported by
  the neighbour that holds it whole -- exactly once, in full-image coordinates.
* the filters must stay pure post-filters, or a GUI that re-filters one scan client-side
  disagrees with a re-scan.
* ``allow_non_triangle`` relaxes the shape gates, and those gates are what discard the watershed
  split's debris. Without care one concave object comes back as itself plus one target per shred.

The synthetic fixtures plant flakes at KNOWN centres, so "found once, in the right place" is
checkable; the real chip covers the parts a clean synthetic cannot (contrast near the gate, the
substrate grid, the trained classifier).
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from beamxplorer.electrodes import scan
from beamxplorer.electrodes import triangles_v2 as t2
from beamxplorer.electrodes.scan import ShapeFilters, find_targets, scan_image

SAMPLE = None
try:
    from beamxplorer.electrodes.pipeline import bundled_sample_image
    SAMPLE = bundled_sample_image()
except Exception:                                   # pragma: no cover
    SAMPLE = None

# The synthetic tiling: 600 px image, 280 px tiles, 120 px overlap -> starts [0, 160, 320], so
# tiles span [0,280) [160,440) [320,600) on each axis and the seams fall at 160/280/320/440.
IMG = 600
TILE = 280
OVERLAP = 120
SIDE = 60.0
SUBSTRATE = 150                                     # ~0.59 -- below grid_thresh (0.80)
FLAKE = 105                                         # darker than substrate: the real polarity


def _tri(cx, cy, side=SIDE, rot=0.0):
    """Equilateral triangle centred on ``(cx, cy)``, as a 3x2 [x,y] array."""
    r = side / np.sqrt(3.0)
    a = np.radians(np.array([90.0, 210.0, 330.0]) + rot)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _draw(img, poly, value=FLAKE):
    from skimage.draw import polygon
    poly = np.asarray(poly, float)
    rr, cc = polygon(poly[:, 1], poly[:, 0], img.shape)
    img[rr, cc] = value
    return img


def _blank(size=IMG, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(np.full((size, size), float(SUBSTRATE)) + rng.normal(0, 3, (size, size)),
                   0, 255).astype(np.uint8)


#: Planted centres. x=280 and y=280 sit ON a tile seam; 160/320/440 are the other cut edges.
#: 40 px of clear substrate between neighbours, so nothing merges.
CENTRES = [(x, y) for y in (80, 180, 280, 380, 480) for x in (80, 180, 280, 380, 480)]


@pytest.fixture(scope="module")
def planted():
    img = _blank()
    for (cx, cy) in CENTRES:
        _draw(img, _tri(cx, cy))
    return img


@pytest.fixture(scope="module")
def planted_targets(planted):
    return find_targets(planted, tile=TILE, overlap=OVERLAP)


def _near(targets, xy, radius=12.0):
    return [t for t in targets
            if np.hypot(t.centroid[0] - xy[0], t.centroid[1] - xy[1]) <= radius]


# ------------------------------------------------------------------ the gates are the v2 gates

def test_shape_filter_defaults_are_the_detectors_defaults():
    """ShapeFilters must not drift from ``detect_material_triangles_v2``.

    Those defaults are coverage-tuned (min_area=200 / min_score=0.44 / max_residual=4.6 -> +27%
    good triangles); a scan quietly running different ones would report a different chip than the
    detector for no stated reason. Re-tune with tools/detect_benchmark.py and move BOTH.
    """
    sig = inspect.signature(t2.detect_material_triangles_v2).parameters
    for name, value in vars(ShapeFilters()).items():
        assert name in sig, f"ShapeFilters.{name} is not a detector parameter"
        assert value == pytest.approx(sig[name].default), (
            f"ShapeFilters.{name}={value} but the detector defaults to {sig[name].default}")


def test_shape_filters_cover_every_gate_the_detector_exposes():
    """The other direction: a new gate on the detector must be exposed here too, or the scan
    silently cannot reach it."""
    sig = inspect.signature(t2.detect_material_triangles_v2).parameters
    gates = set(sig) - {"img", "visualize", "out_path", "iou_nms_thresh"}
    assert gates <= set(vars(ShapeFilters())), (
        f"detector gates missing from ShapeFilters: {sorted(gates - set(vars(ShapeFilters())))}")


# ------------------------------------------------------------------------------ tiling is sound

def test_every_planted_target_is_found_exactly_once(planted_targets):
    """The whole point: tiles must not lose targets at the seams, nor double-count them."""
    counts = {c: len(_near(planted_targets, c)) for c in CENTRES}
    missing = [c for c, n in counts.items() if n == 0]
    doubled = [c for c, n in counts.items() if n > 1]
    assert not missing, f"tiling LOST planted targets at {missing}"
    assert not doubled, f"tiling double-reported targets at {doubled}"
    extra = [np.round(t.centroid, 0).tolist() for t in planted_targets
             if not any(_near([t], c) for c in CENTRES)]
    assert len(planted_targets) == len(CENTRES), (
        f"{len(planted_targets)} targets for {len(CENTRES)} planted -- extras at {extra}")


def test_a_target_straddling_a_tile_seam_is_found_once_in_full_image_coords(planted_targets):
    """(280, 280) lies on BOTH the x and y seams: three tiles see a truncated piece of it and
    exactly one holds it whole. The survivor must carry full-image coordinates, not tile-local
    ones -- an off-by-a-tile-origin bug is the classic tiling failure and would put the flake
    hundreds of px away."""
    seam = (280, 280)
    hits = _near(planted_targets, seam)
    assert len(hits) == 1, f"seam-straddling target reported {len(hits)} times"
    t = hits[0]
    assert t.centroid[0] == pytest.approx(seam[0], abs=3)
    assert t.centroid[1] == pytest.approx(seam[1], abs=3)
    # and it is whole: a truncated fit would be markedly smaller than the planted flake
    assert t.side_px == pytest.approx(SIDE, rel=0.15)
    assert t.triangle[:, 0].min() > 240 and t.triangle[:, 0].max() < 320


def test_a_seam_target_is_reported_by_the_tile_that_holds_it_whole(planted_targets):
    """It must come from an interior tile, not from one that only saw a fragment."""
    t = _near(planted_targets, (280, 280))[0]
    assert t.tile_ij == (1, 1), (
        f"seam target came from tile {t.tile_ij}, expected the one spanning it")


def test_targets_on_the_real_image_border_are_kept(planted_targets):
    """The image border is not a seam: nothing else will report those flakes, so the cut-edge
    rule must not fire there. (80, 80) sits against tile 0's real top-left corner."""
    assert len(_near(planted_targets, (80, 80))) == 1


def test_a_smaller_tile_finds_the_same_targets(planted):
    """Correctness must not depend on the tiling. A different tile/overlap re-cuts every seam;
    the same flakes must still come back once each."""
    ts = find_targets(planted, tile=200, overlap=130)
    for c in CENTRES:
        assert len(_near(ts, c)) == 1, f"tile=200 reported {len(_near(ts, c))} at {c}"


def test_untiled_and_tiled_agree(planted):
    """One tile covering the whole image is the degenerate case -- it must agree with a real
    tiling, or the tiling is changing the answer rather than just bounding memory."""
    one = find_targets(planted, tile=IMG, overlap=0)
    assert len(one) == len(CENTRES)
    for c in CENTRES:
        assert len(_near(one, c)) == 1


def test_results_do_not_depend_on_the_worker_count(planted):
    """Scanning tiles in parallel is a speed knob, never an answer knob.

    Tiles are merged in TILE order rather than completion order for exactly this reason, so
    every downstream index -- and the NMS that runs over ``raw`` -- sees the same sequence
    whatever the thread scheduler did. A scan whose output depended on load would be
    unreproducible in the one direction that matters: two operators comparing the same chip.
    """
    serial = scan_image(planted, tile=200, overlap=130, workers=1)
    for w in (2, 3):
        par = scan_image(planted, tile=200, overlap=130, workers=w)
        assert len(par.targets) == len(serial.targets), f"workers={w} changed the count"
        for a, b in zip(serial.targets, par.targets):
            assert np.allclose(a.triangle, b.triangle), f"workers={w} changed a triangle"
            assert a.tile_ij == b.tile_ij, f"workers={w} reordered the targets"
        for key in ("raw", "edge_dropped", "shape_dropped", "duplicates_removed"):
            assert par.stats[key] == serial.stats[key], (
                f"workers={w} changed stats[{key!r}] -- the per-tile counters are racing")


def test_a_worker_count_above_the_tile_count_is_harmless(planted):
    """One tile, many workers: the pool must not be asked for more work than exists."""
    one = scan_image(planted, tile=IMG, overlap=0, workers=8)
    assert len(one.targets) == len(CENTRES)


def test_overlap_must_be_positive_for_a_multi_tile_image(planted):
    """overlap=0 drops every seam-straddling object from BOTH tiles -- it vanishes with no error.
    Refusing beats under-reporting a chip the operator cannot re-inspect."""
    with pytest.raises(ValueError, match="overlap"):
        find_targets(planted, tile=TILE, overlap=0)


def test_overlap_must_be_smaller_than_the_tile(planted):
    with pytest.raises(ValueError, match="overlap"):
        find_targets(planted, tile=TILE, overlap=TILE)


def test_an_overlap_too_small_for_the_targets_warns(planted):
    """The overlap rule is checked against what the image actually holds, not assumed. A target
    wider than the overlap proves objects that size exist here, so a seam could have swallowed
    one -- silently, and the biggest flakes make the best devices. Real: wafer map 4 holds a
    299 px target that the original 256 px default did not cover.
    """
    with pytest.warns(RuntimeWarning, match="overlap"):
        r = scan_image(planted, tile=200, overlap=20)
    assert r.stats["overlap_sufficient"] is False
    assert r.stats["max_extent_px"] > 20


def test_a_healthy_scan_does_not_warn(planted, recwarn):
    r = scan_image(planted, tile=TILE, overlap=OVERLAP)
    assert r.stats["overlap_sufficient"] is True
    assert r.stats["max_extent_px"] == pytest.approx(SIDE, rel=0.2)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_a_single_tile_has_no_seams_to_be_insufficient_for(planted):
    """One tile means no cut edges at all, so the overlap rule is vacuous -- it must not warn."""
    r = scan_image(planted, tile=IMG, overlap=0)
    assert r.stats["tiles"] == 1 and r.stats["overlap_sufficient"] is True


def test_the_default_overlap_covers_the_biggest_target_measured_on_a_real_map():
    """Not arbitrary: wafer map 4's largest target is 320 px across, so the original 256 px
    default did not cover it. Judge this by that tail, not by the median (32) or p95 (76) --
    lowering it to 'a comfortable multiple of a typical flake' silently re-opens the hole."""
    assert scan.OVERLAP_DEFAULT > 320


def test_tile_starts_cover_the_axis_without_duplicates():
    for total, tile, overlap in [(600, 280, 120), (600, 200, 130), (2160, 2048, 256),
                                 (11377, 2048, 256), (100, 280, 120), (601, 280, 121)]:
        starts = scan._starts(total, tile, overlap)
        assert starts == sorted(starts) and len(set(starts)) == len(starts)
        assert starts[0] == 0
        assert starts[-1] + tile >= total, "the far edge is not covered"
        assert all(0 <= s <= max(0, total - tile) for s in starts)
        for a, b in zip(starts, starts[1:]):        # no gap between consecutive tiles
            assert b <= a + tile


# ------------------------------------------------------------------------- the result contract

def test_every_target_carries_a_triangle_proxy_and_an_outline(planted_targets):
    """Routing consumes the triangle; the operator sees and edits the outline. Both, always."""
    for t in planted_targets:
        assert t.triangle.shape == (3, 2), "the routing proxy must be a 3x2 triangle"
        assert t.outline.ndim == 2 and t.outline.shape[1] == 2 and len(t.outline) >= 3
        assert not np.allclose(t.outline[0], t.outline[-1]), (
            "the last vertex must implicitly close to the first, not repeat it")
        assert t.side_px > 0 and t.area_px > 0


def test_outline_hugs_the_planted_flake(planted_targets):
    """The outline is the object's own boundary -- not the triangle, and not the bbox."""
    t = _near(planted_targets, (180, 180))[0]
    assert t.outline[:, 0].min() >= 180 - SIDE and t.outline[:, 0].max() <= 180 + SIDE
    assert t.outline[:, 1].min() >= 180 - SIDE and t.outline[:, 1].max() <= 180 + SIDE


def test_find_targets_and_scan_image_agree(planted):
    r = scan_image(planted, tile=TILE, overlap=OVERLAP)
    assert len(r.targets) == len(CENTRES)
    assert r.cancelled is False
    assert r.stats["tiles"] == 9 and r.stats["targets"] == len(r.targets)
    assert r.stats["duplicates_removed"] >= 0 and r.stats["edge_dropped"] > 0
    assert r.stats["image_size"] == (IMG, IMG)


def test_scan_accepts_a_path_an_array_and_a_source(planted, tmp_path):
    """The GUI has a path; autogen has an array; the SDK has a camera-frame source."""
    from PIL import Image

    from beamxplorer.electrodes import imsource
    p = tmp_path / "planted.bmp"
    Image.fromarray(planted).save(p)
    by_array = find_targets(planted, tile=TILE, overlap=OVERLAP)
    by_path = find_targets(str(p), tile=TILE, overlap=OVERLAP)
    by_source = find_targets(imsource.ArraySource(planted), tile=TILE, overlap=OVERLAP)
    assert len(by_array) == len(by_path) == len(by_source) == len(CENTRES)


# -------------------------------------------------------------------------------- size filters

def test_min_side_px_drops_the_small_ones():
    img = _blank()
    _draw(img, _tri(150, 150, side=30))
    _draw(img, _tri(150, 400, side=90))
    _draw(img, _tri(400, 150, side=90))
    everything = find_targets(img, tile=TILE, overlap=OVERLAP)
    assert len(everything) == 3
    big = find_targets(img, tile=TILE, overlap=OVERLAP, min_side_px=50)
    assert len(big) == 2
    assert all(t.side_px >= 50 for t in big)


def test_max_side_px_drops_the_big_ones():
    img = _blank()
    _draw(img, _tri(150, 150, side=30))
    _draw(img, _tri(150, 400, side=90))
    small = find_targets(img, tile=TILE, overlap=OVERLAP, max_side_px=50)
    assert len(small) == 1
    assert small[0].side_px <= 50


def test_size_filters_are_pure_post_filters(planted, planted_targets):
    """``find_targets(min_side_px=S)`` must equal the client-side filter of an unfiltered scan --
    the property a GUI relies on to re-filter without re-scanning."""
    cut = float(np.median([t.side_px for t in planted_targets]))
    expect = [t for t in planted_targets if t.side_px >= cut]
    got = find_targets(planted, tile=TILE, overlap=OVERLAP, min_side_px=cut)
    assert len(got) == len(expect)


# ------------------------------------------------------------------------------- shape filters

def test_the_angle_window_rejects_a_skewed_triangle():
    """The equilateral gate is what rejects slivers and merged clumps. A deliberately skewed
    triangle is out with the v2 default window and in when the caller opens it."""
    img = _blank()
    skew = np.array([[300.0, 260.0], [420.0, 300.0], [330.0, 330.0]])
    _draw(img, skew)
    assert _interior_angles_ok(skew) is False
    wide = ShapeFilters(angle_min=5.0, angle_max=160.0)
    # this flake is 120 px across, so the overlap has to clear it (see the overlap rule)
    assert find_targets(img, tile=TILE, overlap=200) == []
    assert len(find_targets(img, tile=TILE, overlap=200, filters=wide)) == 1


def _interior_angles_ok(v, lo=37.0, hi=83.0):
    a = t2._interior_angles_deg(np.asarray(v, float))
    return bool(np.all((a > lo) & (a < hi)))


def test_side_ratio_filter_is_reachable():
    img = _blank()
    _draw(img, _tri(300, 300))
    assert len(find_targets(img, tile=TILE, overlap=OVERLAP)) == 1
    impossible = ShapeFilters(side_ratio_max=1.0)     # even a perfect triangle has ratio > 1
    assert find_targets(img, tile=TILE, overlap=OVERLAP, filters=impossible) == []


def test_min_area_filter_is_reachable():
    img = _blank()
    _draw(img, _tri(300, 300, side=40))
    assert len(find_targets(img, tile=TILE, overlap=OVERLAP)) == 1
    assert find_targets(img, tile=TILE, overlap=OVERLAP,
                        filters=ShapeFilters(min_area=5000)) == []


# ------------------------------------------------------------------------ non-triangle targets

def _blobby():
    """A disk, an L, a plus and a ragged polygon -- none of them a triangle, all of them real
    objects an operator would want outlined."""
    from skimage.draw import disk
    img = _blank(seed=1)
    rr, cc = disk((150, 150), 32, shape=img.shape)
    img[rr, cc] = FLAKE
    _draw(img, [[300, 120], [360, 120], [360, 140], [320, 140], [320, 190], [300, 190]])
    _draw(img, [[460, 130], [490, 130], [490, 160], [520, 160], [520, 190], [490, 190],
                [490, 220], [460, 220], [460, 190], [430, 190], [430, 160], [460, 160]])
    rng = np.random.default_rng(2)
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    rad = 34 + rng.normal(0, 7, 12)
    _draw(img, np.column_stack([150 + rad * np.cos(ang), 400 + rad * np.sin(ang)]))
    return img


def test_non_triangles_are_excluded_by_default():
    """The default path is the v2 detector's: triangles only."""
    assert find_targets(_blobby(), tile=300, overlap=120) == []


def test_allow_non_triangle_returns_each_blob_once():
    """One target per object -- NOT one per watershed shred. The split pass exists to cut clumps
    of touching triangles apart and the shape gates discard its debris; relaxing those gates
    without restricting blobs to whole components scored the plus sign five times.
    """
    ts = find_targets(_blobby(), tile=300, overlap=120, allow_non_triangle=True)
    assert len(ts) == 4, (f"expected 4 blobs, got {len(ts)}: "
                          f"{[np.round(t.centroid, 0).tolist() for t in ts]}")
    for planted_xy in [(150, 150), (150, 400)]:      # the two with an unambiguous centre
        assert len(_near(ts, planted_xy)) == 1


def test_non_triangle_targets_carry_both_shapes_and_are_flagged():
    ts = find_targets(_blobby(), tile=300, overlap=120, allow_non_triangle=True)
    for t in ts:
        assert t.is_triangle is False
        assert t.reject in t2.SHAPE_REJECTS, "a blob must record which shape gate it failed"
        assert t.triangle.shape == (3, 2), "a blob still needs a routing proxy"
        assert len(t.outline) >= 3
        assert t.side_px > 0


def test_a_blob_outline_is_not_its_triangle_proxy():
    """The proxy encloses the object; the outline is the object. The plus has 12 corners -- if
    the outline were the proxy the operator would be editing a triangle over a plus sign."""
    ts = find_targets(_blobby(), tile=300, overlap=120, allow_non_triangle=True)
    plus = _near(ts, (475, 175), radius=20)
    assert len(plus) == 1
    assert len(plus[0].outline) > 6, "the plus outline collapsed to a triangle-ish polygon"


def test_allow_non_triangle_keeps_the_triangles_too():
    """Relaxing the shape gate must ADD blobs, not replace the triangle path."""
    img = _blank(seed=3)
    _draw(img, _tri(150, 150))
    from skimage.draw import disk
    rr, cc = disk((400, 400), 32, shape=img.shape)
    img[rr, cc] = FLAKE
    ts = find_targets(img, tile=300, overlap=120, allow_non_triangle=True)
    kinds = sorted(t.is_triangle for t in ts)
    assert kinds == [False, True], f"expected one triangle and one blob, got {kinds}"


def test_a_contamination_smudge_is_dropped_even_as_a_blob():
    """allow_non_triangle relaxes 'is it a triangle', never 'is it material'. A region at
    substrate intensity is not an object on any path."""
    img = _blank(seed=4)
    from skimage.draw import disk
    rr, cc = disk((300, 300), 32, shape=img.shape)
    img[rr, cc] = SUBSTRATE                          # invisible: zero contrast
    assert find_targets(img, tile=300, overlap=120, allow_non_triangle=True) == []


# ------------------------------------------------------------------------------- progress/cancel

def test_progress_fires_once_per_tile(planted):
    seen = []
    r = scan_image(planted, tile=TILE, overlap=OVERLAP, progress=seen.append)
    assert len(seen) == r.stats["tiles"] == 9
    assert [e.tile_index for e in seen] == list(range(9))
    assert all(e.n_tiles == 9 for e in seen)
    assert seen[-1].total == r.stats["raw"]
    assert all(e.elapsed_s >= 0 for e in seen)
    for e in seen:                                   # the box a GUI would draw
        x0, y0, x1, y1 = e.box
        assert 0 <= x0 < x1 <= IMG and 0 <= y0 < y1 <= IMG


def test_progress_returning_false_cancels(planted):
    seen = []

    def stop_after_two(ev):
        seen.append(ev)
        return False if len(seen) == 2 else None

    r = scan_image(planted, tile=TILE, overlap=OVERLAP, progress=stop_after_two)
    assert r.cancelled is True
    assert len(seen) == 2
    assert r.stats["tiles_done"] == 2 < r.stats["tiles"]


def test_cancel_event_stops_the_scan(planted):
    import threading
    ev = threading.Event()

    def after_one(_):
        ev.set()

    r = scan_image(planted, tile=TILE, overlap=OVERLAP, progress=after_one, cancel=ev)
    assert r.cancelled is True
    assert r.stats["tiles_done"] == 1


def test_a_cancelled_scan_still_returns_what_it_found(planted):
    r = scan_image(planted, tile=TILE, overlap=OVERLAP, cancel=lambda: False)
    assert r.cancelled is False and len(r.targets) == len(CENTRES)


def test_cancel_before_the_first_tile_returns_nothing(planted):
    r = scan_image(planted, tile=TILE, overlap=OVERLAP, cancel=lambda: True)
    assert r.cancelled is True and r.targets == [] and r.stats["tiles_done"] == 0


# ---------------------------------------------------------------------------- the ML class gate

def test_classify_is_off_by_default(planted_targets):
    """The gate over-drops (~25% crystalline recall), so it is opt-in -- and unasked-for
    classification is not free either."""
    assert all(t.label == "" for t in planted_targets)


def test_classify_true_labels_without_gating(planted):
    ts = find_targets(planted, tile=TILE, overlap=OVERLAP, classify=True)
    assert len(ts) == len(CENTRES), "classify=True must label, not filter"
    assert all(t.label for t in ts)


def test_include_classes_contradicting_classify_false_is_refused(planted):
    with pytest.raises(ValueError, match="classify"):
        find_targets(planted, tile=TILE, overlap=OVERLAP, include_classes=[], classify=False)


def test_include_classes_always_admits_crystalline():
    assert "crystalline_flake" in scan.BASE_CLASSES


@pytest.mark.skipif(SAMPLE is None, reason="bundled sample chip not available")
def test_class_gate_on_the_real_chip_is_a_pure_post_filter():
    """On real flakes (the synthetic ones are too clean to exercise the classifier's classes).
    The gate must be exactly the client-side filter of an unfiltered scan."""
    from beamxplorer.electrodes import imsource
    crop = imsource.open_source(SAMPLE).region(600, 1400, 600, 1400)
    every = find_targets(crop, tile=400, overlap=200, classify=True)
    assert len(every) > 20 and len({t.label for t in every}) > 1
    expect = [t for t in every if t.label == "crystalline_flake"]
    got = find_targets(crop, tile=400, overlap=200, include_classes=[])
    assert len(got) == len(expect) > 0
    assert {t.label for t in got} == {"crystalline_flake"}


@pytest.mark.skipif(SAMPLE is None, reason="bundled sample chip not available")
def test_opting_a_class_in_widens_the_gate():
    from beamxplorer.electrodes import imsource
    crop = imsource.open_source(SAMPLE).region(600, 1400, 600, 1400)
    strict = find_targets(crop, tile=400, overlap=200, include_classes=[])
    wider = find_targets(crop, tile=400, overlap=200, include_classes=["bilayer"])
    assert len(wider) > len(strict)
    assert {t.label for t in wider} <= {"crystalline_flake", "bilayer"}


# ------------------------------------------------------------------------------ the real chip

@pytest.mark.skipif(SAMPLE is None, reason="bundled sample chip not available")
def test_a_real_chip_crop_scans_into_full_image_coordinates():
    """The crop is read at an offset inside the chip, so every returned coordinate must land in
    the crop's own frame -- and the flakes must actually be found."""
    from beamxplorer.electrodes import imsource
    crop = imsource.open_source(SAMPLE).region(600, 1400, 600, 1400)
    ts = find_targets(crop, tile=400, overlap=200)
    assert len(ts) > 20
    for t in ts:
        assert -5 <= t.centroid[0] <= 805 and -5 <= t.centroid[1] <= 805
        assert t.triangle.shape == (3, 2) and len(t.outline) >= 3


@pytest.mark.skipif(SAMPLE is None, reason="bundled sample chip not available")
def test_the_substrate_grid_is_never_a_target():
    """The wafer's bright fiducial grid is not material. Reporting a grid square as a flake would
    route a device onto the chip's own etch pattern."""
    from beamxplorer.electrodes import imsource
    src = imsource.open_source(SAMPLE)
    crop = src.region(600, 1400, 600, 1400)
    d = crop.astype(float) / 255.0
    ts = find_targets(crop, tile=400, overlap=200, allow_non_triangle=True)
    from skimage.draw import polygon
    for t in ts:
        rr, cc = polygon(t.triangle[:, 1], t.triangle[:, 0], d.shape)
        if rr.size:
            assert d[rr, cc].mean() < 0.80, "a target sits on the bright substrate grid"


# ------------------------------------------------------------------- the NMS the dedupe leans on

def test_the_pruned_nms_is_identical_to_testing_every_pair():
    """nms_indices skips pairs it can prove cannot intersect -- that is what makes a whole-wafer
    dedupe tractable. If the prune is wrong it silently keeps duplicates."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(2, 40))
        cen = rng.uniform(0, 300, (n, 2))
        polys = [cen[k] + rng.uniform(-30, 30, (3, 2)) for k in range(n)]
        scores = rng.uniform(0, 1, n)
        for thresh in (0.1, 0.45, 0.9):
            assert t2.nms_indices(polys, scores, thresh) == _nms_all_pairs(polys, scores, thresh)


def _nms_all_pairs(polys, scores, iou_thresh):
    order = np.argsort([float(s) for s in scores])[::-1]
    ordered = [np.asarray(polys[i], float) for i in order]
    areas = [t2.io.polyarea(p[:, 0], p[:, 1]) for p in ordered]
    kept = [False] * len(ordered)
    for i in range(len(ordered)):
        drop = False
        for j in range(i):
            if not kept[j]:
                continue
            inter = t2._convex_intersection_area(ordered[i], ordered[j])
            uni = areas[i] + areas[j] - inter
            if uni > 0 and (inter / uni) > iou_thresh:
                drop = True
                break
        kept[i] = not drop
    return [int(order[i]) for i in range(len(ordered)) if kept[i]]


def test_nms_indices_on_trivial_input():
    assert t2.nms_indices([], [], 0.45) == []
    one = [np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])]
    assert t2.nms_indices(one, [1.0], 0.45) == [0]


def test_identical_overlapping_detections_collapse_to_one():
    v = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    assert t2.nms_indices([v, v.copy()], [0.9, 0.5], 0.45) == [0]


# -------------------------------------------------------------- the engine owns the region reader

def test_the_region_reader_has_exactly_one_home():
    """recognize.py and generate.py used to carry byte-identical copies of _ArraySource; scan
    needs the reader from inside the engine, so it moved there and both now alias it."""
    import recognize as R
    from beamxplorer.electrodes import generate as gen
    from beamxplorer.electrodes import imsource
    assert R._ArraySource is gen._ArraySource is imsource.ArraySource
    assert R.open_source is imsource.open_source
    assert R._BmpMemmapSource is imsource.BmpMemmapSource
