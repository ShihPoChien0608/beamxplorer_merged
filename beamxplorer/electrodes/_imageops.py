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
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation, transform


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


def box_any(mask: np.ndarray, n: int) -> np.ndarray:
    """``imfilter(single(mask), ones(n,n), 'replicate') > 0``.

    A box-sum followed by ``>0`` is exactly "any True pixel within an n×n
    window" — i.e. dilation by a square. ``maximum_filter`` is the direct
    equivalent (``'replicate'`` == ``mode='nearest'``).
    """
    return ndi.maximum_filter(mask.astype(bool), size=int(n), mode="nearest")


def grey_dilate_disk(img: np.ndarray, radius: int) -> np.ndarray:
    """MATLAB ``imdilate(img, strel('disk', r))`` (grayscale)."""
    return ndi.grey_dilation(img, footprint=disk(radius))


def binary_open_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    """MATLAB ``imopen(mask, strel('disk', r))``."""
    return morphology.opening(mask.astype(bool), disk(radius)).astype(bool)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """MATLAB ``imfill(mask, 'holes')``."""
    return ndi.binary_fill_holes(mask.astype(bool))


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


def fill_small_holes(mask: np.ndarray, n: int) -> np.ndarray:
    """MATLAB ``~bwareaopen(~mask, n)`` — fill holes smaller than n px."""
    return np.logical_not(area_open(np.logical_not(mask.astype(bool)), n))


def median3(img: np.ndarray) -> np.ndarray:
    """MATLAB ``medfilt2(img, [3 3])``."""
    return ndi.median_filter(img, size=3, mode="reflect")


# ------------------------------------------------------------- resizing

def imresize(img: np.ndarray, out_shape, order: int = 1) -> np.ndarray:
    """MATLAB ``imresize(img, ..., 'bilinear')`` for a target ``(rows, cols)``.

    ``out_shape`` is the destination ``(H, W)``. Anti-aliasing is enabled on
    downscale (matching MATLAB's default) and disabled on upscale.
    """
    out_shape = (int(out_shape[0]), int(out_shape[1]))
    downscale = out_shape[0] < img.shape[0] or out_shape[1] < img.shape[1]
    return transform.resize(img, out_shape, order=order,
                            anti_aliasing=downscale, preserve_range=True,
                            mode="reflect")


def imresize_scale(img: np.ndarray, scale: float, order: int = 1) -> np.ndarray:
    """MATLAB ``imresize(img, scale, 'bilinear')``."""
    h = int(round(img.shape[0] * scale))
    w = int(round(img.shape[1] * scale))
    return imresize(img, (max(1, h), max(1, w)), order=order)


# ------------------------------------------------------------- contrast

def adapthisteq(img: np.ndarray, n_tiles=(8, 8), clip_limit: float = 0.02) -> np.ndarray:
    """MATLAB ``adapthisteq(img, 'NumTiles', n_tiles, 'ClipLimit', clip)``.

    ``n_tiles`` is ``[nRows, nCols]`` (tile *count*); skimage takes a tile
    *size* in pixels, so we divide the image shape by the tile count.
    """
    h, w = img.shape
    ks = (max(1, int(round(h / n_tiles[0]))), max(1, int(round(w / n_tiles[1]))))
    img = np.clip(img, 0.0, 1.0)
    return exposure.equalize_adapthist(img, kernel_size=ks, clip_limit=clip_limit)


# ----------------------------------------------------------- thresholds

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


def otsu(img: np.ndarray) -> float:
    """MATLAB ``graythresh(img)`` (Otsu level, image units)."""
    return float(filters.threshold_otsu(img))


# ----------------------------------------------- connected components

FULL_CONN = np.ones((3, 3), dtype=bool)   # 8-connectivity (MATLAB default)


def label8(mask: np.ndarray):
    """MATLAB ``bwconncomp(mask)`` (8-conn). Returns ``(labels, n)``."""
    return ndi.label(mask.astype(bool), structure=FULL_CONN)


def regionprops8(mask: np.ndarray):
    """``regionprops`` over 8-connected components of ``mask``."""
    lbl = measure.label(mask.astype(bool), connectivity=2)
    return measure.regionprops(lbl)


# ----------------------------------------------------- region growing

def flood(img: np.ndarray, row: int, col: int, tolerance: float) -> np.ndarray:
    """MATLAB ``grayconnected(img, row, col, tol)`` (8-connected magic wand)."""
    return segmentation.flood(img, (int(row), int(col)), tolerance=float(tolerance),
                              connectivity=2)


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

    dist = ndi.distance_transform_edt(mask)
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


# ----------------------------------------------------------- geometry-ish

def convex_hull_xy(pts_xy: np.ndarray) -> np.ndarray:
    """Convex hull vertices (CCW, no closing duplicate) of ``Nx2`` [x,y] points."""
    from scipy.spatial import ConvexHull
    pts_xy = np.asarray(pts_xy, dtype=float)
    if pts_xy.shape[0] < 3:
        return pts_xy
    hull = ConvexHull(pts_xy)
    return pts_xy[hull.vertices]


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
