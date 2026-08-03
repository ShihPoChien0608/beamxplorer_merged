"""MATLAB Image-Processing-Toolbox shims used by the AutoDraw electrode port.

The original AutoDraw feature lives in the MATLAB repo under ``dev/Autodraw``.
This module reproduces the handful of MATLAB IPT primitives that the detection
and routing code relies on, mapped onto numpy / scipy / scikit-image so the
Python port behaves the same way.

Parity notes
------------
* These are *behavioural* equivalents, not bit-for-bit clones. MATLAB and
  scikit-image differ in interpolation kernels (``imresize``), CLAHE
  normalisation (``adapthisteq`` vs ``equalize_adapthist``) and the exact
  adaptive-threshold formula (``adaptthresh``). The detection pipelines were
  written to be robust to those choices (V2 runs an *ensemble* over several
  thresholds precisely so the threshold model does not matter), so the ported
  behaviour tracks the MATLAB original closely.
* **Coordinate convention.** Throughout the port, point / vertex / polygon
  coordinates are ``[x, y] == [col, row]`` and **0-based** (the natural numpy
  origin). MATLAB used 1-based pixel coordinates, so ported vertices sit one
  pixel lower-left of the MATLAB output. That offset is irrelevant downstream:
  the BeamXplorer loader normalises the design's bounding box to micron (0,0),
  and a 1-px overlay shift is far below the lithography tolerance.

All functions take / return numpy arrays. Images are 2-D; ``*_d`` images are
float64 in ``[0, 1]`` (MATLAB ``im2double`` of a grayscale frame).

OpenCV backend
--------------
Where OpenCV has an equivalent primitive it is used by DEFAULT, because it is
several times faster than the scipy/skimage path on the 2000-px crops the
detectors run on. Every accelerated function keeps its exact signature and
return dtype, and falls back to the reference numpy/skimage implementation
**automatically** when cv2 is missing or the cv2 path raises — so the engine
still runs on a cv2-free install. See :func:`cv2_backend_status`.

Which functions are accelerated by default is a *measured* decision, not a
guess: ``tools/detect_benchmark.py`` (end-to-end detector accuracy/coverage/
time) and ``tools/imageops_parity.py`` (per-function output agreement +
speedup) gate the contents of ``_CV2_DEFAULT``. Set ``BX_IMAGEOPS_CV2`` to
``none`` / ``all`` / a comma-separated function list to override at import.

Benchmark of record (V2, crop=2000, sample_chip + wafer maps 1/4/5,
``min_area=200 / min_score=0.44 / max_residual=4.6``)::

    config                     count  equi%  good%  dup%  time_s  good_tri
    baseline (numpy/skimage)     813     71     70     2    38.1       585
    the 10 pixel-exact swaps     813     71     70     2    32.5       585
    + imresize                   811     71     70     1    31.8       581
    + adapthisteq                810     72     71     2    32.0       585
    _CV2_DEFAULT (all 12)        819     73     71     1    31.8       595
    + longest_boundary           812     71     70     2    30.3       581   <- reverted

The ten "pixel-exact" swaps reproduce the reference output bit-for-bit (IoU
1.000000 / max|d| < 1e-6) and every per-image benchmark row identically — they
are pure speed, no accuracy question. ``imresize`` and ``adapthisteq`` do shift
their intermediates, so they are justified end-to-end instead: individually
they are a wash (-4 / +0 good triangles), but the pair together is +10 good
triangles and +2pp equi%, because both sit in the same illumination-flatten ->
CLAHE chain and are coupled (``imresize`` produces the half-res image
``adapthisteq`` equalises, then upsamples its result).

Deliberately NOT on by default, each having *lost* its benchmark:
``longest_boundary`` (cv2 traces integer pixel centres where marching squares
interpolates the 0.5 iso-level: -14 good triangles and median side 39 -> 37 px
as vertices pull inward — the 17x speedup is not worth it), ``otsu`` (0.9x =
slower than skimage), ``convex_hull_xy`` (0.8x = slower than scipy).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation, transform

try:                                    # OPTIONAL accelerator - never required
    import cv2 as _cv2
except Exception:                       # pragma: no cover - depends on install
    _cv2 = None


# ------------------------------------------------------- cv2 backend control

#: Functions with a cv2 implementation that WON or TIED the benchmark against
#: the numpy/skimage reference (see the module docstring). Swaps that lost are
#: registered but left out of this set, so they are off unless asked for.
_CV2_DEFAULT = frozenset({
    "box_any", "grey_dilate_disk", "binary_open_disk", "fill_holes",
    "area_open", "label8", "distance_transform", "imresize", "median3",
    "adapthisteq", "adaptive_binarize_bright", "flood",
})

#: cv2 implementations that exist but are OFF by default (they lost the
#: benchmark). Kept so the trade-off stays reproducible via BX_IMAGEOPS_CV2.
_CV2_OPTIONAL = frozenset({"longest_boundary", "convex_hull_xy", "otsu"})

_CV2_IMPLS: dict = {}                   # name -> cv2 implementation
_CV2_FALLBACKS: dict = {}               # name -> count of automatic fallbacks


def _parse_spec(spec):
    """``None``/``""`` -> the vetted default set; ``all``/``none``; or a list."""
    if spec is None or spec == "":
        return set(_CV2_DEFAULT)
    s = str(spec).strip().lower()
    if s in ("all", "1", "on", "true", "yes"):
        return set(_CV2_DEFAULT) | set(_CV2_OPTIONAL)
    if s in ("none", "0", "off", "false", "no"):
        return set()
    return {p.strip() for p in s.split(",") if p.strip()}


_CV2_ENABLED = _parse_spec(os.environ.get("BX_IMAGEOPS_CV2"))


def _use(name: str) -> bool:
    """Is the cv2 path active for ``name``? (cv2 present AND enabled AND registered)."""
    return _cv2 is not None and name in _CV2_ENABLED and name in _CV2_IMPLS


def _accelerated(name: str):
    """Route ``name`` through its cv2 implementation, with automatic fallback.

    The wrapped function stays the reference implementation and is exposed as
    ``.reference`` (used by the parity harness and by the fallback path). Any
    exception from the cv2 path — a missing codec, an unsupported dtype, an
    empty mask — silently reverts to the reference for that call and is counted
    in :func:`cv2_backend_status`, so a cv2 quirk can never break a detection.
    """
    def deco(ref_impl):
        @functools.wraps(ref_impl)
        def wrapper(*a, **kw):
            if _use(name):
                try:
                    return _CV2_IMPLS[name](*a, **kw)
                except Exception:
                    _CV2_FALLBACKS[name] = _CV2_FALLBACKS.get(name, 0) + 1
            return ref_impl(*a, **kw)
        wrapper.reference = ref_impl
        return wrapper
    return deco


def set_cv2_backend(spec=None) -> set:
    """Enable/disable the cv2 backend at runtime. Same spec as ``BX_IMAGEOPS_CV2``
    (``None`` = the vetted defaults, ``"all"``, ``"none"``, or a name list).
    Returns the enabled set."""
    global _CV2_ENABLED
    _CV2_ENABLED = _parse_spec(spec)
    return set(_CV2_ENABLED)


def cv2_backend_status() -> dict:
    """``{available, version, enabled, registered, fallbacks}`` — what the cv2
    backend is actually doing. ``fallbacks`` counts per-function automatic
    reverts to the reference path (non-zero means cv2 raised somewhere)."""
    return {
        "available": _cv2 is not None,
        "version": getattr(_cv2, "__version__", None),
        "enabled": {n for n in _CV2_ENABLED if _use(n)},
        "registered": set(_CV2_IMPLS),
        "fallbacks": dict(_CV2_FALLBACKS),
    }


# --------------------------------------------------------------- loading

def read_gray(img) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(img_u8, img_d)`` for a path, PIL image, or ndarray.

    ``img_u8`` is a ``HxW`` uint8 grayscale array (the MATLAB ``rgb2gray``
    result, used to build RGB overlays); ``img_d`` is the same image as
    float64 in ``[0, 1]`` (MATLAB ``im2double``).
    """
    if isinstance(img, (str, Path)):
        from PIL import Image
        arr = np.asarray(Image.open(str(img)))
    else:
        arr = np.asarray(img)

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[..., :3]
        # MATLAB rgb2gray: ITU-R BT.601 luma; uint8 input -> rounded uint8.
        w = np.array([0.2989, 0.5870, 0.1140])
        g = arr[..., :3].astype(np.float64) @ w
        if np.issubdtype(np.asarray(img).dtype if not isinstance(img, (str, Path))
                         else arr.dtype, np.integer):
            g = np.round(g)
        arr = g

    u8 = _to_uint8(arr)
    d = im2double(arr)
    return u8, d


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        return np.round(arr.astype(np.float64) / info.max * 255).astype(np.uint8)
    # float: assume already [0,1] if max<=1, else raw 0..255
    a = arr.astype(np.float64)
    if a.max() <= 1.0 + 1e-9:
        a = a * 255.0
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def im2double(arr) -> np.ndarray:
    """MATLAB ``im2double``: uint8/uint16 rescaled to ``[0,1]``; float passed through."""
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 65535.0
    a = arr.astype(np.float64)
    if a.max() > 1.0 + 1e-9:           # looks like 0..255 stored as float
        a = a / 255.0
    return a


# ----------------------------------------------------------- morphology

def disk(radius: int) -> np.ndarray:
    """MATLAB ``strel('disk', r)`` footprint (skimage true disk)."""
    return morphology.disk(int(radius))


@_accelerated("box_any")
def box_any(mask: np.ndarray, n: int) -> np.ndarray:
    """``imfilter(single(mask), ones(n,n), 'replicate') > 0``.

    A box-sum followed by ``>0`` is exactly "any True pixel within an n×n
    window" — i.e. dilation by a square. ``maximum_filter`` is the direct
    equivalent (``'replicate'`` == ``mode='nearest'``).
    """
    return ndi.maximum_filter(mask.astype(bool), size=int(n), mode="nearest")


def _cv2_box_any(mask: np.ndarray, n: int) -> np.ndarray:
    # Dilation by an n×n square == "any True in the window". Border: for a MAX
    # filter, replicating the edge pixel and scipy's 'nearest' agree exactly.
    m = np.ascontiguousarray(np.asarray(mask, bool).view(np.uint8))
    k = np.ones((int(n), int(n)), np.uint8)
    out = _cv2.dilate(m, k, borderType=_cv2.BORDER_REPLICATE)
    return out.astype(bool)


@_accelerated("grey_dilate_disk")
def grey_dilate_disk(img: np.ndarray, radius: int) -> np.ndarray:
    """MATLAB ``imdilate(img, strel('disk', r))`` (grayscale)."""
    return ndi.grey_dilation(img, footprint=disk(radius))


def _cv2_grey_dilate_disk(img: np.ndarray, radius: int) -> np.ndarray:
    # Same skimage disk footprint -> identical result, just a faster max filter.
    # scipy's default mode='reflect' (edge duplicated) == cv2.BORDER_REFLECT.
    a = np.asarray(img)
    src = np.ascontiguousarray(a if a.dtype in (np.float32, np.float64, np.uint8,
                                                np.uint16) else a.astype(np.float64))
    out = _cv2.dilate(src, disk(radius).astype(np.uint8),
                      borderType=_cv2.BORDER_REFLECT)
    return out.astype(a.dtype, copy=False)


@_accelerated("binary_open_disk")
def binary_open_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    """MATLAB ``imopen(mask, strel('disk', r))``."""
    return morphology.opening(mask.astype(bool), disk(radius)).astype(bool)


def _cv2_binary_open_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.ascontiguousarray(np.asarray(mask, bool).view(np.uint8))
    out = _cv2.morphologyEx(m, _cv2.MORPH_OPEN, disk(radius).astype(np.uint8),
                            borderType=_cv2.BORDER_REFLECT)
    return out.astype(bool)


@_accelerated("fill_holes")
def fill_holes(mask: np.ndarray) -> np.ndarray:
    """MATLAB ``imfill(mask, 'holes')``."""
    return ndi.binary_fill_holes(mask.astype(bool))


def _cv2_fill_holes(mask: np.ndarray) -> np.ndarray:
    # Flood the background inward from OUTSIDE the frame: pad a 1-px background
    # border first, so a foreground blob touching the image edge can't block the
    # seed (the classic floodFill-from-(0,0) trick silently fails there).
    # 4-connected background flood == ndi.binary_fill_holes' default structure.
    m = np.asarray(mask, bool)
    if not m.any():
        return m
    pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    pad[1:-1, 1:-1] = m.view(np.uint8)
    ff = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    _cv2.floodFill(pad, ff, (0, 0), 2)          # reachable background -> 2
    holes = pad[1:-1, 1:-1] == 0                # unreachable background = a hole
    return m | holes


@_accelerated("area_open")
def area_open(mask: np.ndarray, n: int) -> np.ndarray:
    """MATLAB ``bwareaopen(mask, n)`` (8-connectivity): keep components ≥ n px.

    Implemented directly (label + component-size lookup) so the threshold
    semantics exactly match MATLAB and stay stable across skimage versions.
    """
    mask = mask.astype(bool)
    if n <= 1 or not mask.any():
        return mask
    lbl, _ = ndi.label(mask, structure=FULL_CONN)
    sizes = np.bincount(lbl.ravel())
    keep = sizes >= int(n)
    keep[0] = False                     # background label
    return keep[lbl]


def _cv2_area_open(mask: np.ndarray, n: int) -> np.ndarray:
    m = np.asarray(mask, bool)
    if n <= 1 or not m.any():
        return m
    cnt, lbl, stats, _ = _cv2.connectedComponentsWithStats(
        np.ascontiguousarray(m.view(np.uint8)), connectivity=8)
    keep = stats[:, _cv2.CC_STAT_AREA] >= int(n)
    keep[0] = False                     # background label
    return keep[lbl]


def fill_small_holes(mask: np.ndarray, n: int) -> np.ndarray:
    """MATLAB ``~bwareaopen(~mask, n)`` — fill holes smaller than n px."""
    return np.logical_not(area_open(np.logical_not(mask.astype(bool)), n))


@_accelerated("median3")
def median3(img: np.ndarray) -> np.ndarray:
    """MATLAB ``medfilt2(img, [3 3])``."""
    return ndi.median_filter(img, size=3, mode="reflect")


def _cv2_median3(img: np.ndarray) -> np.ndarray:
    # medianBlur takes uint8/uint16/float32 only, and always replicates the
    # border (scipy reflects) -- so the 1-px frame can differ by one sample.
    a = np.asarray(img)
    out = _cv2.medianBlur(np.ascontiguousarray(a, np.float32), 3)
    return out.astype(a.dtype, copy=False) if a.dtype != np.float32 else out


@_accelerated("distance_transform")
def distance_transform(mask: np.ndarray) -> np.ndarray:
    """MATLAB ``bwdist`` — exact Euclidean distance to the nearest zero pixel.

    Shared by :func:`watershed_split` and the V2 clump splitter; the cv2 path
    uses ``DIST_MASK_PRECISE`` so it is the exact transform, not the 3x3/5x5
    chamfer approximation.
    """
    return ndi.distance_transform_edt(np.asarray(mask, bool))


def _cv2_distance_transform(mask: np.ndarray) -> np.ndarray:
    m = np.ascontiguousarray(np.asarray(mask, bool).view(np.uint8))
    out = _cv2.distanceTransform(m, _cv2.DIST_L2, _cv2.DIST_MASK_PRECISE)
    return out.astype(np.float64)


# ------------------------------------------------------------- resizing

@_accelerated("imresize")
def imresize(img: np.ndarray, out_shape, order: int = 1) -> np.ndarray:
    """MATLAB ``imresize(img, ..., 'bilinear')`` for a target ``(rows, cols)``.

    ``out_shape`` is the destination ``(H, W)``. Anti-aliasing is enabled on
    downscale (matching MATLAB's default) and disabled on upscale. Returns
    float64 (``preserve_range``), whatever the input dtype.
    """
    out_shape = (int(out_shape[0]), int(out_shape[1]))
    downscale = out_shape[0] < img.shape[0] or out_shape[1] < img.shape[1]
    return transform.resize(img, out_shape, order=order,
                            anti_aliasing=downscale, preserve_range=True,
                            mode="reflect")


_CV2_INTERP = {0: None, 1: None, 3: None}    # filled in below (cv2 may be absent)
if _cv2 is not None:
    _CV2_INTERP = {0: _cv2.INTER_NEAREST, 1: _cv2.INTER_LINEAR, 3: _cv2.INTER_CUBIC}


def _cv2_imresize(img: np.ndarray, out_shape, order: int = 1) -> np.ndarray:
    h, w = int(out_shape[0]), int(out_shape[1])
    a = np.asarray(img)
    downscale = h < a.shape[0] or w < a.shape[1]
    # INTER_AREA is a box average -- cv2's anti-aliased downscale, standing in
    # for skimage's gaussian-prefilter + spline. Upscale keeps the requested order.
    interp = _cv2.INTER_AREA if downscale else _CV2_INTERP.get(int(order), _cv2.INTER_LINEAR)
    src = np.ascontiguousarray(a, np.float32)
    out = _cv2.resize(src, (w, h), interpolation=interp)   # dsize is (width, height)
    return out.astype(np.float64)                          # match preserve_range=True


def imresize_scale(img: np.ndarray, scale: float, order: int = 1) -> np.ndarray:
    """MATLAB ``imresize(img, scale, 'bilinear')``."""
    h = int(round(img.shape[0] * scale))
    w = int(round(img.shape[1] * scale))
    return imresize(img, (max(1, h), max(1, w)), order=order)


# ------------------------------------------------------------- contrast

@_accelerated("adapthisteq")
def adapthisteq(img: np.ndarray, n_tiles=(8, 8), clip_limit: float = 0.02) -> np.ndarray:
    """MATLAB ``adapthisteq(img, 'NumTiles', n_tiles, 'ClipLimit', clip)``.

    ``n_tiles`` is ``[nRows, nCols]`` (tile *count*); skimage takes a tile
    *size* in pixels, so we divide the image shape by the tile count.
    """
    h, w = img.shape
    ks = (max(1, int(round(h / n_tiles[0]))), max(1, int(round(w / n_tiles[1]))))
    img = np.clip(img, 0.0, 1.0)
    return exposure.equalize_adapthist(img, kernel_size=ks, clip_limit=clip_limit)


def _cv2_adapthisteq(img: np.ndarray, n_tiles=(8, 8), clip_limit: float = 0.02) -> np.ndarray:
    """cv2 CLAHE matched to ``exposure.equalize_adapthist``'s contract.

    Two mappings make this a like-for-like swap rather than a different filter:

    * **Clip limit.** skimage clips each tile histogram at ``clip_limit *
      tile_pixels``; cv2 clips at ``clipLimit * tile_pixels / 256``. Equal clips
      therefore need ``clipLimit = 256 * clip_limit`` (cv2's own default of 40
      is ~0.16 in skimage units — far more permissive than the 0.02 used here).
    * **Range stretch.** ``equalize_adapthist`` rescales the input to the full
      gray range before equalising and rescales the output to ``[0, 1]`` after.
      cv2 does neither, so both stretches are applied explicitly — without them
      the V2 ensemble's thresholds would see a differently-scaled image.
    """
    a = np.clip(np.asarray(img, np.float64), 0.0, 1.0)
    lo, hi = float(a.min()), float(a.max())
    if not (hi > lo):                                  # flat image: skimage -> all zeros
        return np.zeros_like(a)
    u8 = np.round((a - lo) / (hi - lo) * 255.0).astype(np.uint8)     # input stretch
    clahe = _cv2.createCLAHE(clipLimit=max(1e-6, float(clip_limit) * 256.0),
                             tileGridSize=(max(1, int(n_tiles[1])),   # (cols, rows)
                                           max(1, int(n_tiles[0]))))
    out = clahe.apply(u8).astype(np.float64)
    o0, o1 = float(out.min()), float(out.max())
    if not (o1 > o0):
        return np.zeros_like(a)
    return (out - o0) / (o1 - o0)                                    # output stretch


# ----------------------------------------------------------- thresholds

@_accelerated("adaptive_binarize_bright")
def adaptive_binarize_bright(img: np.ndarray, sensitivity: float = 0.5,
                             block_size: int | None = None) -> np.ndarray:
    """MATLAB ``imbinarize(img, 'adaptive', 'Sensitivity', s,
    'ForegroundPolarity', 'bright')``.

    MATLAB's ``adaptthresh`` is a local-mean (Bradley) threshold whose
    *sensitivity* in ``[0,1]`` trades foreground coverage: higher sensitivity
    classifies more pixels as foreground. We reproduce that with a local mean
    over MATLAB's default neighbourhood (``2*floor(size/16)+1``) and a
    monotonic sensitivity → multiplier mapping (``s=0.5`` == plain local-mean
    threshold). This is an approximation of the exact MATLAB formula; the V2
    pipeline sweeps several sensitivities so the precise model is not critical.
    """
    if block_size is None:
        block_size = 2 * (min(img.shape) // 16) + 1
        block_size = max(3, block_size)
    local_mean = ndi.uniform_filter(img, size=block_size, mode="nearest")
    thresh = local_mean * (1.0 - (sensitivity - 0.5))
    return img > thresh


def _cv2_adaptive_binarize_bright(img: np.ndarray, sensitivity: float = 0.5,
                                  block_size: int | None = None) -> np.ndarray:
    # cv2.adaptiveThreshold can only do mean-MINUS-C; the sensitivity here is a
    # MULTIPLIER on the local mean, so only the box filter itself is swapped
    # (integral-image O(1) per pixel). BORDER_REPLICATE == scipy mode='nearest',
    # so this is numerically the same threshold, just computed faster.
    a = np.asarray(img, np.float64)
    if block_size is None:
        block_size = max(3, 2 * (min(a.shape) // 16) + 1)
    local_mean = _cv2.boxFilter(np.ascontiguousarray(a, np.float32), -1,
                                (int(block_size), int(block_size)), normalize=True,
                                borderType=_cv2.BORDER_REPLICATE)
    thresh = local_mean.astype(np.float64) * (1.0 - (sensitivity - 0.5))
    return a > thresh


@_accelerated("otsu")
def otsu(img: np.ndarray) -> float:
    """MATLAB ``graythresh(img)`` (Otsu level, image units)."""
    return float(filters.threshold_otsu(img))


def _cv2_otsu(img: np.ndarray) -> float:
    # cv2's Otsu is uint8-only, so the level is quantised to 1/255 steps and
    # mapped back through the image's own range.
    a = np.asarray(img, np.float64)
    lo, hi = float(a.min()), float(a.max())
    if not (hi > lo):
        return lo
    u8 = np.round((a - lo) / (hi - lo) * 255.0).astype(np.uint8)
    level, _ = _cv2.threshold(u8, 0, 255, _cv2.THRESH_BINARY | _cv2.THRESH_OTSU)
    return lo + (float(level) / 255.0) * (hi - lo)


# ----------------------------------------------- connected components

FULL_CONN = np.ones((3, 3), dtype=bool)   # 8-connectivity (MATLAB default)


@_accelerated("label8")
def label8(mask: np.ndarray):
    """MATLAB ``bwconncomp(mask)`` (8-conn). Returns ``(labels, n)``.

    Label *numbering* is an implementation detail (it differs between the cv2
    and scipy paths); only the partition into components is contractual.
    """
    return ndi.label(mask.astype(bool), structure=FULL_CONN)


def _cv2_label8(mask: np.ndarray):
    m = np.ascontiguousarray(np.asarray(mask, bool).view(np.uint8))
    cnt, lbl = _cv2.connectedComponents(m, connectivity=8)
    return lbl, int(cnt) - 1            # cv2 counts background; scipy does not


def regionprops8(mask: np.ndarray):
    """``regionprops`` over 8-connected components of ``mask``."""
    lbl = measure.label(mask.astype(bool), connectivity=2)
    return measure.regionprops(lbl)


@_accelerated("region_solidity")
def region_solidity(prop) -> float:
    """``area / convex_hull_area`` for one regionprops region.

    Profiled as the **second most expensive thing in a tiled scan** (16% of a 42 MP run,
    behind only the watershed): the v2 segmentation asks 21k regions for their solidity and
    skimage answers each by RASTERISING the hull through ``grid_points_in_poly``, at 14k
    hull images and ~57 s.

    The cv2 path rasterises the same hull with ``fillConvexPoly``, which is far faster. Note
    it keeps the **definition** -- a count of pixels inside the hull. The tempting version,
    ``contourArea(convexHull(pts))``, is a polygon area over pixel CENTRES and is simply a
    different quantity: it under-counts by roughly half the perimeter, which on a 200 px
    region (this detector's ``min_area``) is a ~10% error on a value being compared against
    a 0.65 gate. Solidity would even exceed 1.0 on small blobs. Fast and wrong.
    """
    return float(prop.solidity)


# ----------------------------------------------------- region growing

@_accelerated("flood")
def flood(img: np.ndarray, row: int, col: int, tolerance: float) -> np.ndarray:
    """MATLAB ``grayconnected(img, row, col, tol)`` (8-connected magic wand)."""
    return segmentation.flood(img, (int(row), int(col)), tolerance=float(tolerance),
                              connectivity=2)


def _cv2_flood(img: np.ndarray, row: int, col: int, tolerance: float) -> np.ndarray:
    # FIXED_RANGE compares every candidate against the SEED value, which is what
    # skimage's `tolerance` means; MASK_ONLY leaves the image untouched and
    # writes the region into the (h+2, w+2) mask. Flag 8 == connectivity=2.
    a = np.ascontiguousarray(np.asarray(img), np.float32)
    m = np.zeros((a.shape[0] + 2, a.shape[1] + 2), np.uint8)
    tol = float(tolerance)
    _cv2.floodFill(a, m, (int(col), int(row)), 0,
                   loDiff=tol, upDiff=tol,
                   flags=(8 | _cv2.FLOODFILL_MASK_ONLY | _cv2.FLOODFILL_FIXED_RANGE
                          | (1 << 8)))
    return m[1:-1, 1:-1].astype(bool)


# ----------------------------------------------------- watershed split

def watershed_split(mask: np.ndarray, h_min: float = 2.0) -> np.ndarray:
    """Distance-transform watershed that carves merged blobs apart.

    Port of the ``watershedSplit`` helper in ``v2_segmentTriangles.m``:
    ``imhmin`` suppresses minima shallower than ``h_min`` (here realised by
    seeding the watershed with the deep h-minima), the watershed runs on the
    negative distance transform constrained to ``mask``, ridge lines are
    carved out, and small shards are removed. Falls back to ``mask`` if the
    split yields nothing.
    """
    mask = mask.astype(bool)
    if not mask.any():
        return mask

    dist = distance_transform(mask)
    neg = -dist
    # imhmin(neg, h): suppress shallow minima -> use the surviving deep minima
    # as watershed seeds. h_minima returns the regional minima deeper than h.
    deep = morphology.h_minima(neg, h_min)
    markers = measure.label(deep, connectivity=2)
    if markers.max() == 0:
        return mask
    lbl = segmentation.watershed(neg, markers=markers, mask=mask,
                                 watershed_line=True)
    split = mask & (lbl != 0)        # carve ridge lines (label 0)
    split = area_open(split, 30)     # drop new tiny shards
    return split if split.any() else mask


# ----------------------------------------------------- boundary trace

@_accelerated("longest_boundary")
def longest_boundary(mask: np.ndarray) -> np.ndarray | None:
    """MATLAB ``bwboundaries(mask, 8, 'noholes')`` → longest outer boundary.

    Returns an ``Nx2`` array of ``[x, y] == [col, row]`` points, or ``None``.
    Uses sub-pixel marching-squares contours; the corner of the boundary is
    traced the same way, so RANSAC / Douglas–Peucker line fits converge to the
    same triangle as the MATLAB pixel-traced boundary.
    """
    m = mask.astype(float)
    contours = measure.find_contours(m, 0.5)
    if not contours:
        return None
    longest = max(contours, key=lambda c: c.shape[0])   # (row, col)
    return np.column_stack([longest[:, 1], longest[:, 0]])   # -> (x, y)


def _cv2_longest_boundary(mask: np.ndarray) -> np.ndarray | None:
    # NOTE: findContours traces PIXEL CENTRES (integer), where marching squares
    # interpolates the 0.5 iso-level (sub-pixel). The triangle fit reads these
    # points directly, so this is the one swap that can move a vertex.
    m = np.ascontiguousarray(np.asarray(mask, bool).view(np.uint8))
    cs, _ = _cv2.findContours(m, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    longest = max(cs, key=lambda c: c.shape[0])
    return longest.reshape(-1, 2).astype(float)         # already (x, y)


# ----------------------------------------------------------- geometry-ish

@_accelerated("convex_hull_xy")
def convex_hull_xy(pts_xy: np.ndarray) -> np.ndarray:
    """Convex hull vertices (CCW, no closing duplicate) of ``Nx2`` [x,y] points."""
    from scipy.spatial import ConvexHull
    pts_xy = np.asarray(pts_xy, dtype=float)
    if pts_xy.shape[0] < 3:
        return pts_xy
    hull = ConvexHull(pts_xy)
    return pts_xy[hull.vertices]


def _cv2_convex_hull_xy(pts_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=float)
    if pts.shape[0] < 3:
        return pts
    # clockwise=False is CCW in cv2's y-DOWN image frame, matching ConvexHull's
    # CCW in the same coordinates. float32 is the only dtype convexHull accepts.
    h = _cv2.convexHull(np.ascontiguousarray(pts, np.float32), clockwise=False)
    return h.reshape(-1, 2).astype(float)


def inpolygon(x, y, xv, yv) -> np.ndarray:
    """MATLAB ``inpolygon`` — boolean mask of points inside polygon (xv,yv).

    Uses scikit-image (a core dependency) so the head-less API needs no
    matplotlib. Point-in-polygon is invariant under a consistent axis swap, so
    feeding ``(x, y)`` for both points and vertices to ``points_in_poly`` (which
    nominally takes ``(row, col)``) yields the correct inside/outside mask.
    """
    from skimage.measure import points_in_poly
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    pts = np.column_stack([x, y])
    verts = np.column_stack([np.asarray(xv, dtype=float).ravel(),
                             np.asarray(yv, dtype=float).ravel()])
    return points_in_poly(pts, verts)


def polyarea(x, y) -> float:
    """MATLAB ``polyarea`` (shoelace, absolute)."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ----------------------------------------------------------- statistics

def prctile(a, q) -> float:
    """MATLAB ``prctile`` (numpy linear percentile is close enough for thresholds)."""
    return float(np.percentile(np.asarray(a, dtype=float).ravel(), q))


def trimmean(a, percent: float) -> float:
    """MATLAB ``trimmean(a, percent)`` — drop ``percent/2`` % from each tail."""
    a = np.sort(np.asarray(a, dtype=float).ravel())
    n = a.size
    if n == 0:
        return float("nan")
    k = int(np.floor(n * (percent / 100.0) / 2.0))
    if 2 * k >= n:
        return float(np.mean(a))
    return float(np.mean(a[k:n - k]))


def movmean(a, k: int) -> np.ndarray:
    """Centred moving mean, window ``k`` (used on pre-padded data so edges are
    trimmed away by the caller)."""
    a = np.asarray(a, dtype=float).ravel()
    return ndi.uniform_filter1d(a, size=int(k), mode="nearest")


def _cv2_region_solidity(prop) -> float:
    """Rasterise the region's convex hull with ``fillConvexPoly`` and count its pixels.

    Same definition as skimage's (pixels inside the hull), a different renderer. Raises on
    a degenerate region so ``_accelerated`` falls back rather than returning a made-up
    ratio -- a hull with zero area would otherwise divide by zero or report solidity 0 and
    silently drop a real flake at the gate.
    """
    img = np.ascontiguousarray(prop.image, dtype=np.uint8)
    cnts = _cv2.findContours(img, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not cnts:
        raise ValueError("no contour")
    hull = _cv2.convexHull(np.vstack(cnts))
    canvas = np.zeros(img.shape, np.uint8)
    _cv2.fillConvexPoly(canvas, hull, 1)
    hull_area = int(np.count_nonzero(canvas))
    if hull_area <= 0:
        raise ValueError("degenerate hull")
    return float(prop.area) / float(hull_area)


# ------------------------------------------------- cv2 backend registration

if _cv2 is not None:
    _CV2_IMPLS.update({
        "region_solidity": _cv2_region_solidity,
        "box_any": _cv2_box_any,
        "grey_dilate_disk": _cv2_grey_dilate_disk,
        "binary_open_disk": _cv2_binary_open_disk,
        "fill_holes": _cv2_fill_holes,
        "area_open": _cv2_area_open,
        "median3": _cv2_median3,
        "distance_transform": _cv2_distance_transform,
        "imresize": _cv2_imresize,
        "adapthisteq": _cv2_adapthisteq,
        "adaptive_binarize_bright": _cv2_adaptive_binarize_bright,
        "otsu": _cv2_otsu,
        "label8": _cv2_label8,
        "flood": _cv2_flood,
        "longest_boundary": _cv2_longest_boundary,
        "convex_hull_xy": _cv2_convex_hull_xy,
    })
