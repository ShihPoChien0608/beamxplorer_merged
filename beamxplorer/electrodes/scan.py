"""Whole-image TILED target scan: find every candidate flake and return it WITH ITS OUTLINE.

Not to be confused with the other "scan"s in this codebase, which are about moving the STAGE:
``autorun.scan_and_run`` / ``stitch_scan`` drive the rig across a chip and stitch a mosaic, and
``coordmap.scan_chip`` reads the pad lattice and alignment crosses out of a frame. This module
never touches hardware -- it reads one image that already exists and reports the flakes in it.

The batch detector (:func:`triangles_v2.detect_material_triangles_v2`) cannot be pointed at a real
wafer map: it builds several full-frame masks plus a watershed distance transform, so a ~129 MP
frame exhausts memory. This module slices the image into OVERLAPPING TILES, reads each one
memory-boundedly through an :mod:`imsource` region source (a raw 8-bit BMP is paged straight off
disk -- a tile costs its own size in RAM, not the file's), detects per tile, maps results back to
full-image coordinates, and de-duplicates across the overlaps.

What comes back is EVERY passing target with both shapes it needs::

    target.triangle   3x2 [x,y]  the routing proxy -- what the generator consumes
    target.outline    Nx2 [x,y]  the true mask outline -- what the operator sees and edits

Routing is NOT run here and is not implied: outline everything first, route later, explicitly.

Filters
-------
Three gates, each independently controllable:

1. **Shape** (:class:`ShapeFilters`) -- the v2 detector's own acceptance gates (side ratio,
   interior-angle window, solidity, fit residual, ...), exposed as knobs. The defaults ARE the v2
   defaults; they are coverage-tuned and a test pins them to the detector's signature. Benchmark
   with ``tools/detect_benchmark.py`` before moving any of them.
2. **Size** -- ``min_side_px`` / ``max_side_px`` on the triangle proxy's mean side, plus
   ``ShapeFilters.min_area`` / ``max_area_frac`` on the mask.
3. **Class (ML)** -- ``include_classes`` gates on :mod:`flake_classifier`, the same gate
   ``recognize.autogen(--include-class)`` applies. **It defaults OFF**, deliberately: the
   crystalline-vs-broken/polycrystal split is weak (~25% crystalline recall), so a strict
   crystalline gate over-drops real flakes. Material-vs-contamination is the reliable axis
   (~92%). The caller opts in.

Shape gates run per candidate, inside detection, because they are the detector's own. Size and
class run AFTER de-duplication -- the order autogen uses -- which makes them pure post-filters::

    find_targets(src, min_side_px=S, include_classes=C)
        == [t for t in find_targets(src, classify=True) if t.side_px >= S and t.label in allowed]

so a GUI can re-filter one scan client-side instead of re-scanning. Gating before the NMS breaks
that: dropping a target lets its duplicate survive, so a filter could ADD targets.

Non-triangular targets
----------------------
``allow_non_triangle=True`` keeps irregular / broken / polycrystalline objects that the three-line
fit rejects. They still carry a triangle proxy (``recognizer.mask_to_triangle`` -- the enclosing
triangle) so routing has something to consume, and ``is_triangle`` says which kind you have. Only
gates that ask "is this a triangle?" are relaxed; the contrast gate ("is this material at all?")
still applies, measured over the object's MASK rather than a triangle that does not fit it.

Tiling correctness
------------------
A target straddling a tile seam is detected in a truncated, WRONG shape. So a detection touching a
tile's CUT edge is dropped -- an edge shared with a neighbour, never the image border, where
objects are real and kept. The neighbour tile, which contains that object whole, reports it. This
is why **overlap must exceed the largest target's diameter**: an object of diameter ``d`` is fully
inside some tile iff ``overlap >= d`` (tile ``T``, stride ``S = T - overlap``; containment needs
``T - S >= d``). ``overlap=0`` on a multi-tile image provably loses every seam-straddling object,
so it is refused rather than silently under-reporting.

That rule is CHECKED, not assumed: a scan that finds a target wider than its own overlap warns
(``stats["overlap_sufficient"]``), because objects that size demonstrably exist in this image and
the seams did not guarantee them. It is a real failure mode, not a hypothetical -- wafer map 4
holds a **320 px** target, which a 256 px overlap does not cover, and the biggest flakes make the
best devices. Judge the overlap by that tail, never by the median (32) or the p95 (76). Raising it
is usually free because the tile count is quantised, which is why the default is 448.

Anything still found twice (an object sitting in an overlap band is scanned by both tiles) is
removed by the same triangle-IoU NMS the v2 detector uses, over the triangle proxies.

    >>> from beamxplorer.electrodes.scan import find_targets
    >>> targets = find_targets("map.bmp")                      # every triangle, with outlines
    >>> targets = find_targets("map.bmp", allow_non_triangle=True, min_side_px=20)
    >>> targets = find_targets("map.bmp", include_classes=[])  # ML gate on: crystalline only
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import _imageops as io
from . import imsource
from . import recognizer
from . import triangles_v2 as t2

#: Classes the ML gate always allows; ``include_classes`` adds to this (mirrors autogen).
BASE_CLASSES = ("crystalline_flake",)

#: Default tile side (px). 2048 keeps one tile's float64 working set near 33 MB; the full 129 MP
#: frame the batch detector wants is 2.4 GB before it builds a single mask.
TILE_DEFAULT = 2048

#: Default overlap (px) -- MUST exceed the largest target's diameter (see the module docstring).
#: Measured on wafer map 4 (129 MP, 5962 targets): extents run median 32, p95 76, p99 124, but
#: max **320**. The p95 makes 256 look generous; the tail is what breaks the tiling, and 256 did
#: not cover that 320 px target. 448 leaves 128 px of headroom and is FREE: the tile count is
#: quantised, so 384 and 448 give the identical 49 / 64 / 64 tiles on maps 4 / 1 / 2 (512 would
#: cost map 4 a whole extra row). :func:`scan_image` warns if an image holds bigger targets still.
OVERLAP_DEFAULT = 448


@dataclass
class ShapeFilters:
    """The v2 detector's acceptance gates, as filters.

    **Every default here is the corresponding default of**
    :func:`triangles_v2.detect_material_triangles_v2` -- they were coverage-tuned together
    (``min_area=200``, ``min_score=0.44``, ``max_residual=4.6`` -> +27% good triangles) and
    ``tests/test_scan_tiling.py`` fails if the two drift apart. Change them per call, not here.
    """
    min_area: float = 200.0          # mask px; smaller regions are noise
    max_area_frac: float = 0.12      # of the TILE, not the whole image
    solidity_gate: float = 0.65      # segmentation-level convexity gate
    side_ratio_max: float = 2.4      # longest/shortest side
    min_score: float = 0.44          # three-line fit inlier fraction
    max_residual: float = 4.6        # mean boundary-to-edge distance, px
    min_fill_ratio: float = 0.70     # fitted-triangle area / mask area
    min_contrast: float = 0.03       # |object - substrate| intensity, [0,1]
    angle_min: float = 37.0          # equilateral window, degrees
    angle_max: float = 83.0
    grid_thresh: float = 0.80        # substrate fiducial grid mask; NEVER a target
    tophat_radius: float = 250.0     # illumination flattening


@dataclass
class Target:
    """One candidate flake, in FULL-IMAGE pixel coordinates (``[x, y] == [col, row]``, 0-based).

    Polygons are ``Nx2``; the last vertex implicitly closes to the first.
    """
    triangle: np.ndarray             # 3x2 routing proxy (CCW)
    outline: np.ndarray              # Nx2 true mask outline -- the editable shape
    centroid: np.ndarray             # [x, y]
    side_px: float                   # mean side of the triangle proxy
    label: str                       # classifier class ("" when not classified)
    score: float                     # v2 three-line-fit inlier fraction (see note)
    tile_ij: Tuple[int, int]         # (row, col) of the tile that reported it
    is_triangle: bool = True         # False = irregular blob kept by allow_non_triangle
    area_px: float = 0.0             # mask area
    reject: str = ""                 # for a non-triangle: the gate its triangle fit failed


@dataclass
class ScanProgress:
    """One event per finished tile, handed to the ``progress`` callback."""
    tile_index: int                  # 0-based, in scan order
    n_tiles: int
    tile_ij: Tuple[int, int]         # (row, col)
    box: Tuple[int, int, int, int]   # (x0, y0, x1, y1) full-image px
    found: int                       # targets this tile kept (before global de-duplication)
    total: int                       # running total, same basis
    elapsed_s: float


@dataclass
class ScanResult:
    targets: List[Target] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    cancelled: bool = False


def _starts(total: int, tile: int, overlap: int) -> List[int]:
    """Tile origins along one axis. The last tile is pulled flush with the far edge rather than
    left as a sliver, so every tile is full-size and no strip is scanned at reduced context."""
    if total <= tile:
        return [0]
    stride = tile - overlap
    out = []
    x = 0
    while x + tile < total:
        out.append(x)
        x += stride
    out.append(total - tile)
    return out


def _is_cancelled(cancel) -> bool:
    """``cancel`` may be a ``threading.Event`` (or anything with ``is_set``) or a predicate."""
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    return bool(cancel())


def _touches_cut_edge(c, tw: int, th: int, cut, margin: int) -> bool:
    """True if candidate ``c``'s bbox reaches a seam this tile shares with a neighbour.

    ``cut`` is ``(left, top, right, bottom)``: True where the tile was cut, False at the real
    image border (objects there are whole and must be kept).
    """
    bx0 = float(c.offset[0]); by0 = float(c.offset[1])
    bx1 = bx0 + c.mask.shape[1]; by1 = by0 + c.mask.shape[0]
    left, top, right, bottom = cut
    return bool((left and bx0 <= margin) or (top and by0 <= margin)
                or (right and bx1 >= tw - margin) or (bottom and by1 >= th - margin))


def _mean_side(v) -> float:
    v = np.asarray(v, float)
    return float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))


def _extent(v) -> float:
    """Widest bbox span of a polygon -- the 'diameter' the overlap rule is about."""
    v = np.asarray(v, float)
    return float(max(np.ptp(v[:, 0]), np.ptp(v[:, 1])))


def _check_overlap_was_enough(targets, overlap: int, n_tiles: int, stats: dict) -> None:
    """Verify the rule the tiling rests on, instead of assuming it.

    ``overlap`` must exceed the largest target's diameter, or an object that big lying across a
    seam is cut by every tile that sees it and dropped by all of them -- it vanishes silently, and
    the biggest flakes are the ones an operator most wants. The scan cannot see what it lost, but
    it CAN see how big the objects in this image actually are: if any SURVIVING target is wider
    than the overlap, then objects that size exist here and the tiling did not guarantee them at
    the seams. That is a real warning, not a hypothetical -- wafer map 4's largest target is
    320 px across, which a 256 px overlap does not cover.
    """
    extents = [_extent(t.triangle) for t in targets]
    max_extent = max(extents) if extents else 0.0
    stats["max_extent_px"] = max_extent
    ok = n_tiles <= 1 or max_extent < overlap          # one tile has no seams
    stats["overlap_sufficient"] = bool(ok)
    if not ok:
        warnings.warn(
            f"overlap={overlap}px is smaller than the largest target found ({max_extent:.0f}px): "
            f"a target that big lying across a tile seam is dropped by every tile and lost "
            f"WITHOUT a trace. Re-scan with overlap > {max_extent:.0f} (and note the tile count "
            f"is quantised -- a larger overlap is often free).",
            RuntimeWarning, stacklevel=3)


#: Tiles scanned at once when ``workers=None``. **1 = serial, today's behaviour.**
#:
#: Parallelism here is a MEMORY trade, and the measurement says the trade is not obviously
#: worth taking by default. On a 42 MP synthetic map (16 tiles, tracemalloc peak)::
#:
#:     workers   peak MB   targets
#:        1        415      2191      <- identical output at every setting
#:        2        765      2191
#:        3       1121      2191
#:        6       2202      2191
#:
#: Peak scales very nearly linearly -- about +350 MB per worker at this map size. The
#: ceiling on this scan is memory, not CPU (a 129 MP map is ~730 MB serial, against 2.4 GB
#: for a single full-frame float64 copy), so a default of 3 would put the rig near 2 GB for
#: a speedup nobody has cleanly measured at scan level yet: the wall-clock column of that
#: run was taken with a test suite running alongside it and is not trustworthy. What IS
#: measured is a 2.25x on ``segment_triangles`` across 4 threads on a quiet machine -- a
#: micro-benchmark of one stage, not a scan.
#:
#: So the knob exists, is tested to be answer-neutral, and stays OFF until someone runs the
#: scan-level benchmark on a quiet machine and watches the RSS on a real map.
WORKERS_DEFAULT = 1


def _resolve_workers(workers, n_tiles: int) -> int:
    """How many tiles to scan at once. ``None`` = the measured default, capped by the work
    actually available and by the machine; ``<= 1`` keeps the serial path."""
    if workers is None:
        workers = WORKERS_DEFAULT
    workers = int(workers)
    if workers <= 1 or n_tiles <= 1:
        return 1
    import os
    return max(1, min(workers, n_tiles, os.cpu_count() or 1))


def _scan_tile(tile_u8, f: ShapeFilters, *, origin, tile_ij, cut, cut_margin,
               allow_non_triangle, classify_on, model, stats) -> List[Target]:
    """Detect in ONE tile; return targets already lifted into full-image coordinates.

    Applies the SHAPE gates (they are the detector's own, and belong with the fit) and labels
    each target when asked, but does NOT apply the size or class filters -- those run after the
    global de-duplication, where autogen applies them. See :func:`scan_image`.
    """
    img_u8, img_d = io.read_gray(tile_u8)
    th, tw = img_d.shape
    substrate_i = t2.substrate_intensity(img_d, f.grid_thresh)
    cands = t2.segment_triangles(img_d, min_area=f.min_area, max_area_frac=f.max_area_frac,
                                 grid_thresh=f.grid_thresh, tophat_radius=f.tophat_radius,
                                 solidity_gate=f.solidity_gate)
    off = np.array([origin[0], origin[1]], float)
    out: List[Target] = []
    for c in cands:
        if _touches_cut_edge(c, tw, th, cut, cut_margin):
            stats["edge_dropped"] += 1          # the neighbouring tile owns this one
            continue

        ev = t2.evaluate_triangle_candidate(
            c, img_d, substrate_i, min_score=f.min_score, max_residual=f.max_residual,
            side_ratio_max=f.side_ratio_max, min_fill_ratio=f.min_fill_ratio,
            min_contrast=f.min_contrast, angle_min=f.angle_min, angle_max=f.angle_max)

        if ev.ok:
            tri = ev.vertices
            is_triangle = True
            reject = ""
        elif allow_non_triangle and ev.reject in t2.SHAPE_REJECTS and not c.split:
            # A blob is taken only from a WHOLE component, never a watershed sub-region. The
            # split pass exists to cut clumps of touching TRIANGLES apart, and the shape gates
            # are what discard its debris -- relax them and a single concave object comes back
            # as itself plus one target per shred (a plus sign scored 5). Containment cannot
            # undo that: the enclosing triangle of a concave shape does not even cover its own
            # arms, so a shred can have ZERO overlap with its parent's proxy. The cost is that
            # two TOUCHING irregular objects stay merged as one blob; the split pass cannot
            # separate them without the gates to keep it honest.
            if not t2.mask_contrast_ok(img_d, c.mask, c.offset, substrate_i, f.min_contrast):
                stats["contrast_dropped"] += 1      # not material, on any path
                continue
            tri = recognizer.mask_to_triangle(c.mask, c.offset)
            if tri is None:
                stats["shape_dropped"] += 1
                continue
            is_triangle = False
            reject = ev.reject
        else:
            stats["shape_dropped"] += 1
            continue

        outline = recognizer.mask_to_polygon(c.mask, c.offset)
        if outline is None:
            stats["shape_dropped"] += 1
            continue

        label = ""
        if classify_on:
            from . import flake_classifier as fc
            # uint8, NOT the [0,1] float: census.object_features histograms on a 0..255 scale,
            # and this is the array autogen's gate classifies.
            if is_triangle:
                label = fc.classify_triangle(img_u8, tri, model)[0]
            else:
                label = fc.classify_mask(img_u8, c.mask, c.offset, model)[0]

        out.append(Target(triangle=np.asarray(tri, float) + off,
                          outline=np.asarray(outline, float) + off,
                          centroid=np.asarray(c.centroid, float) + off,
                          side_px=_mean_side(tri), label=label, score=float(ev.score),
                          tile_ij=tile_ij, is_triangle=is_triangle,
                          area_px=float(c.area), reject=reject))
    return out


def scan_image(source, *, tile: int = TILE_DEFAULT, overlap: int = OVERLAP_DEFAULT,
               filters: Optional[ShapeFilters] = None,
               include_classes: Optional[Sequence[str]] = None,
               classify: Optional[bool] = None,
               min_side_px: float = 0.0, max_side_px: float = 0.0,
               allow_non_triangle: bool = False,
               iou_nms_thresh: float = 0.45, cut_margin: int = 2,
               progress: Optional[Callable[[ScanProgress], object]] = None,
               cancel=None, workers: Optional[int] = None) -> ScanResult:
    """Tiled scan of a whole image -> :class:`ScanResult` (targets + stats + cancelled).

    :func:`find_targets` is the same thing returning just the list; use this one when you want the
    stats or need to know whether a cancel landed.

    Parameters
    ----------
    source : path, ndarray, or any region source (``shape`` + ``region(x0,x1,y0,y1)``).
        A path to a flat 8-bit BMP is read straight off disk, tile by tile -- the memory-bounded
        path for a 129 MP map. Anything else is decoded once.
    tile, overlap : tile side and overlap, px. ``overlap`` MUST exceed the largest target's
        diameter or seam-straddling objects are lost; see the module docstring.
    filters : :class:`ShapeFilters` -- the v2 shape gates. ``None`` = the v2 defaults.
    include_classes : ``None`` (default) leaves the ML class gate OFF. A sequence turns it ON,
        keeping ``crystalline_flake`` plus the named classes -- ``[]`` means crystalline only.
        Deliberately opt-in: crystalline recall is only ~25%, so the gate over-drops.
    classify : force labelling on/off. ``None`` = label iff a class gate was requested. ``True``
        labels every target without gating (the GUI can colour by class and let the user decide).
    min_side_px, max_side_px : mean-side bounds on the triangle proxy; 0 = unbounded.
    allow_non_triangle : keep irregular objects the three-line fit rejects.
    iou_nms_thresh : triangle-IoU above which two detections are the same object.
    cut_margin : px of slack on the touching-a-seam test.
    progress : called with a :class:`ScanProgress` after each tile. Returning ``False`` cancels.
    cancel : a ``threading.Event`` (or predicate) polled before each tile.
    workers : tiles scanned at once. ``None`` = :data:`WORKERS_DEFAULT`, ``1`` = serial.
        Threads, not processes -- the heavy stages release the GIL. **Results do not depend
        on this**: tiles are merged in tile order, so any setting gives byte-identical
        output. It costs memory, which is what bounds this scan, so the default is modest.
    """
    src = imsource.as_source(source)
    H, W = int(src.shape[0]), int(src.shape[1])
    f = filters or ShapeFilters()

    tile = int(tile)
    overlap = int(overlap)
    if tile < 16:
        raise ValueError(f"tile must be >= 16 px (got {tile})")
    if not (0 <= overlap < tile):
        raise ValueError(f"overlap must be in [0, tile) (got overlap={overlap}, tile={tile})")

    xs = _starts(W, tile, overlap)
    ys = _starts(H, tile, overlap)
    if overlap <= 0 and len(xs) * len(ys) > 1:
        # Not a style preference: with no overlap every seam cuts objects that no other tile
        # holds whole, so they are dropped by BOTH tiles and vanish without a trace.
        raise ValueError(
            "overlap=0 loses every target straddling a tile seam; it must exceed the largest "
            f"target's diameter (image {W}x{H} needs {len(xs)}x{len(ys)} tiles of {tile} px)")

    if include_classes is not None and classify is False:
        raise ValueError("classify=False contradicts include_classes=... (the class gate needs "
                         "the classifier); pass include_classes=None to disable the gate")
    classify_on = bool(classify) if classify is not None else (include_classes is not None)
    allowed = None
    if include_classes is not None:
        allowed = set(BASE_CLASSES) | {str(c) for c in include_classes}
    model = None
    if classify_on:
        from . import flake_classifier as fc
        model = fc.get_model()

    stats = {"edge_dropped": 0, "shape_dropped": 0, "size_dropped": 0,
             "class_dropped": 0, "contrast_dropped": 0}
    raw: List[Target] = []
    t0 = time.time()
    n_tiles = len(xs) * len(ys)
    cancelled = False
    k = 0

    jobs = [(i, j, x0, y0, min(x0 + tile, W), min(y0 + tile, H))
            for i, y0 in enumerate(ys) for j, x0 in enumerate(xs)]
    n_workers = _resolve_workers(workers, n_tiles)

    def _run(job):
        """One tile, with its OWN stats dict. Threads share ``stats`` otherwise, and
        ``d[k] += 1`` is a read-modify-write that can interleave -- silently losing counts
        in exactly the diagnostics you would reach for when a scan looks wrong."""
        i, j, x0, y0, x1, y1 = job
        local = {"edge_dropped": 0, "shape_dropped": 0, "size_dropped": 0,
                 "class_dropped": 0, "contrast_dropped": 0}
        arr = src.region(x0, x1, y0, y1)
        found = _scan_tile(arr, f, origin=(x0, y0), tile_ij=(i, j),
                           cut=(x0 > 0, y0 > 0, x1 < W, y1 < H), cut_margin=cut_margin,
                           allow_non_triangle=allow_non_triangle,
                           classify_on=classify_on, model=model, stats=local)
        return found, local

    def _accept(job, found, local):
        """Merge one finished tile. Called only from the calling thread."""
        nonlocal k
        for key, v in local.items():
            stats[key] = stats.get(key, 0) + v
        raw.extend(found)
        k += 1
        if progress is None:
            return True
        i, j, x0, y0, x1, y1 = job
        ev = ScanProgress(tile_index=k - 1, n_tiles=n_tiles, tile_ij=(i, j),
                          box=(x0, y0, x1, y1), found=len(found), total=len(raw),
                          elapsed_s=time.time() - t0)
        return progress(ev) is not False

    if n_workers <= 1:
        for job in jobs:
            if _is_cancelled(cancel):
                cancelled = True
                break
            found, local = _run(job)
            if not _accept(job, found, local):
                cancelled = True
                break
    else:
        # Tiles are independent, so they parallelise -- and the heavy stages (skimage
        # segmentation, the cv2 image ops, numpy) release the GIL, so THREADS are enough:
        # measured 2.25x on 4 threads with byte-identical candidates, and no pickling of
        # tile arrays the way a process pool would need.
        #
        # Run in WAVES of ``n_workers`` rather than submitting every tile at once. Peak
        # memory is what bounds this scan (a 129 MP map is ~730 MB at one tile in flight),
        # so concurrency has to be a hard ceiling on tiles ALIVE, not just on tiles running.
        # Waves also make cancellation exact: nothing is queued that we then have to unwind.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for start in range(0, len(jobs), n_workers):
                if _is_cancelled(cancel):
                    cancelled = True
                    break
                wave = jobs[start:start + n_workers]
                for job, (found, local) in zip(wave, list(ex.map(_run, wave))):
                    # Merged in WAVE order, not completion order, so ``raw`` -- and every
                    # downstream index -- is identical to what the serial path produces.
                    if cancelled:
                        break
                    if not _accept(job, found, local):
                        cancelled = True
                if cancelled:
                    break

    # De-duplicate across the overlaps with the v2 detector's own triangle-IoU NMS. A triangle
    # outranks a blob for the same object (+1 puts every triangle above every score in [0,1]),
    # so where both paths saw one flake the fitted triangle is what survives.
    deduped = raw
    if len(raw) > 1:
        scores = [t.score + (1.0 if t.is_triangle else 0.0) for t in raw]
        keep = t2.nms_indices([t.triangle for t in raw], scores, iou_nms_thresh)
        deduped = [raw[i] for i in sorted(keep)]     # back into scan order for the GUI

    # Size and class are POST-filters, applied after de-duplication -- the order autogen uses
    # (detect -> min_side_px -> class gate). It also makes them pure: the result is exactly
    # ``[t for t in find_targets(classify=True) if <filter>]``, so a GUI can re-filter a single
    # scan client-side and get the same answer as a re-scan. Gating before the NMS would not:
    # dropping a target lets its duplicate survive, so filtering could ADD targets.
    targets = []
    for t in deduped:
        if (min_side_px and t.side_px < min_side_px) or (max_side_px and t.side_px > max_side_px):
            stats["size_dropped"] += 1
            continue
        if allowed is not None and t.label not in allowed:
            stats["class_dropped"] += 1
            continue
        targets.append(t)

    # Did the overlap actually cover the objects in THIS image? Measured, not assumed.
    _check_overlap_was_enough(deduped, overlap, n_tiles, stats)

    stats.update(tiles=n_tiles, tiles_done=k, tile_px=tile, overlap=overlap,
                 image_size=(W, H), raw=len(raw), targets=len(targets),
                 duplicates_removed=len(raw) - len(deduped),
                 triangles=sum(1 for t in targets if t.is_triangle),
                 non_triangles=sum(1 for t in targets if not t.is_triangle),
                 classified=classify_on, cancelled=cancelled,
                 include_classes=(None if include_classes is None else list(include_classes)),
                 elapsed_s=time.time() - t0)
    return ScanResult(targets=targets, stats=stats, cancelled=cancelled)


def find_targets(source, *, tile: int = TILE_DEFAULT, overlap: int = OVERLAP_DEFAULT,
                 filters: Optional[ShapeFilters] = None,
                 include_classes: Optional[Sequence[str]] = None,
                 classify: Optional[bool] = None,
                 min_side_px: float = 0.0, max_side_px: float = 0.0,
                 allow_non_triangle: bool = False,
                 iou_nms_thresh: float = 0.45, cut_margin: int = 2,
                 progress: Optional[Callable[[ScanProgress], object]] = None,
                 cancel=None, workers: Optional[int] = None) -> List[Target]:
    """Every candidate target in ``source``, with outlines, in full-image pixel coordinates.

    The list is in scan order (tile by tile, top-left first). Routing is not run. See
    :func:`scan_image` for the parameters and for the stats/cancelled detail this drops.
    """
    return scan_image(source, tile=tile, overlap=overlap, filters=filters,
                      include_classes=include_classes, classify=classify,
                      min_side_px=min_side_px, max_side_px=max_side_px,
                      allow_non_triangle=allow_non_triangle, iou_nms_thresh=iou_nms_thresh,
                      cut_margin=cut_margin, progress=progress, cancel=cancel,
                      workers=workers).targets
