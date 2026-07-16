"""Pluggable flake recogniser — one dispatch over ``method='v1' | 'v2' | 'dl'``.

The classical detectors (``triangles_v1`` V1, ``triangles_v2`` V2) fit a
*triangle*; the ``'dl'`` method runs an optional deep-learning / prompt
segmenter (:mod:`autodraw.dl_backends`) that returns an **arbitrary flake mask**
and then derives both a general polygon and a best-fit triangle from it. The
triangle keeps the existing triangle-anchored router/patterns working unchanged;
the mask/polygon is available for shape-agnostic device placement and for the
"crystalline flake = target vs irregular = contamination" classification the
project proposal calls for.

This module is part of the head-less core — it imports only numpy / scipy /
scikit-image (already required) and pulls in the heavy DL deps **lazily**, only
when ``method='dl'`` is actually used. So ``import autodraw`` stays clean and the
classical paths never touch OpenCV/torch.

Public API
----------
* :func:`pick_triangle` — unified click picker; drop-in for the V1/V2 pickers,
  returns a ``3x2`` ``[x,y]`` triangle (or ``None``) for every method.
* :func:`segment_flake` — the richer result: mask + polygon + triangle + a
  target/contamination classification + which backend ran.
* :func:`mask_to_polygon` / :func:`mask_to_triangle` — mask -> geometry the
  router consumes.
* :func:`classify_flake` — crystalline (target) vs irregular (contamination).
* :func:`detect_flakes` — batch detection; V1/V2 as before, ``'dl'`` refines
  classical seeds with the segmenter and drops contamination.

Coordinates are ``[x, y] == [col, row]``, 0-based; polygons are ``Nx2``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import _imageops as io
from .triangles_v1 import (_fit_triangle_to_hull, detect_material_triangles,
                           pick_triangle as _pick_triangle_v1)
from .triangles_v2 import (detect_material_triangles_v2,
                           pick_triangle_by_click_v2 as _pick_triangle_v2)

METHODS = ("v1", "v2", "dl")


# --------------------------------------------------------------- data model

@dataclass
class FlakeSegment:
    """One recognised flake. ``triangle`` is the router-ready ``3x2`` fit;
    ``polygon`` is the general (Douglas-Peucker-simplified) outline; ``mask`` is
    the raw boolean segmentation (``None`` for the classical triangle methods,
    which never produce a full mask). All coordinates are full-image ``[x,y]``."""
    triangle: Optional[np.ndarray] = None      # 3x2 [x,y] or None
    polygon: Optional[np.ndarray] = None       # Nx2 [x,y] or None
    mask: Optional[np.ndarray] = None          # HxW bool (crop frame) or None
    mask_offset: tuple = (0, 0)                # (col,row) of mask[0,0] in the image
    method: str = ""
    backend: str = ""                          # which DL backend ran ('' for v1/v2)
    label: str = ""                            # crystalline / contamination / ...
    is_target: Optional[bool] = None
    score: float = 0.0                         # segmentation/shape confidence
    features: dict = field(default_factory=dict)
    msg: str = ""

    @property
    def ok(self) -> bool:
        return self.triangle is not None


# ---------------------------------------------------------- mask -> geometry

def mask_to_polygon(mask, offset=(0, 0), *, simplify=0.02, min_pts=3):
    """Largest-contour outline of ``mask`` as an ``Nx2`` ``[x,y]`` polygon,
    Douglas-Peucker-simplified. ``offset`` = ``(col,row)`` added to every point
    (to lift a crop-local mask into image coordinates). ``None`` if empty."""
    from skimage import measure
    mask = np.asarray(mask, bool)
    if not mask.any():
        return None
    conts = measure.find_contours(mask.astype(float), 0.5)
    if not conts:
        return None
    c = max(conts, key=len)                    # (row, col)
    per = float(len(c))
    tol = max(1.0, simplify * per)
    approx = measure.approximate_polygon(c, tolerance=tol)
    if approx.shape[0] > 1 and np.allclose(approx[0], approx[-1]):
        approx = approx[:-1]                    # drop the closing duplicate
    if approx.shape[0] < min_pts:
        approx = c[:: max(1, len(c) // 8)]
    xy = np.column_stack([approx[:, 1], approx[:, 0]]).astype(float)  # -> [x,y]
    return xy + np.asarray(offset, float)


def mask_to_triangle(mask, offset=(0, 0)):
    """Best-fit ``3x2`` ``[x,y]`` triangle (CCW) for ``mask`` — the router-ready
    shape. Convex hull + the same centroid-angular 120-degree vertex pick the
    classical fitter uses, so a clean DL mask of a triangular flake reproduces
    the V1/V2 geometry, while an irregular mask yields its enclosing triangle.
    ``None`` if the mask is too small."""
    mask = np.asarray(mask, bool)
    if mask.sum() < 30:
        return None
    rr, cc = np.nonzero(mask)
    pts = np.column_stack([cc, rr]).astype(float)      # [x,y]
    hull = io.convex_hull_xy(pts)
    centroid = pts.mean(0)
    v = _fit_triangle_to_hull(hull, centroid)
    if v is None:
        return None
    return v + np.asarray(offset, float)


def triangularity(mask) -> float:
    """How triangular a mask is: best-fit-triangle area / convex-hull area in
    ``[0,1]`` (1.0 = a perfect triangle). Used to separate crystalline flakes
    from irregular contamination."""
    mask = np.asarray(mask, bool)
    if mask.sum() < 30:
        return 0.0
    rr, cc = np.nonzero(mask)
    pts = np.column_stack([cc, rr]).astype(float)
    hull = io.convex_hull_xy(pts)
    if hull.shape[0] < 3:
        return 0.0
    v = _fit_triangle_to_hull(hull, pts.mean(0))
    if v is None:
        return 0.0
    h_area = io.polyarea(hull[:, 0], hull[:, 1])
    if h_area <= 0:
        return 0.0
    return float(min(1.0, io.polyarea(v[:, 0], v[:, 1]) / h_area))


# --------------------------------------------------- classification (target?)

def _mask_features(mask, img) -> dict:
    """regionprops shape + grayscale-spread descriptors for one flake mask.
    Self-contained (skimage only) so ``autodraw`` needs no top-level census."""
    from skimage import measure
    from scipy import ndimage as ndi
    mask = np.asarray(mask, bool)
    img = np.asarray(img, float)
    if not mask.any():
        return {}
    props = measure.regionprops(mask.astype(int), intensity_image=img)[0]
    area = float(props.area)
    per = float(props.perimeter) or 1.0
    solidity = float(props.solidity)
    circularity = float(min(1.0, 4.0 * np.pi * area / (per * per)))
    major = float(props.axis_major_length) or 1.0
    minor = float(props.axis_minor_length) or 1e-6
    aspect = float(min(20.0, major / max(minor, 1e-6)))
    vals = img[mask]
    hist = np.bincount(np.clip(vals, 0, 255).astype(np.intp), minlength=256).astype(float)
    p = hist / max(1.0, hist.sum()); nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    ring = ndi.binary_dilation(mask, iterations=4) & ~mask
    sub = float(img[ring].mean()) if ring.any() else float(vals.mean())
    return dict(area=area, solidity=solidity, circularity=circularity, aspect=aspect,
                extent=float(props.extent), eccentricity=float(props.eccentricity),
                intensity=float(vals.mean()), gray_std=float(vals.std()),
                gray_range=float(vals.max() - vals.min()), gray_entropy=entropy,
                contrast=float(vals.mean() - sub), tri=triangularity(mask))


def classify_flake(mask, img):
    """Crystalline flake (**target**) vs irregular remnant (**contamination**).

    Implements the proposal's morphology gate: a crystalline 2D-material flake is
    a *regular*, near-solid, low-texture shape (a triangle or clean polygon),
    whereas transfer/resist remnant is *irregular* (low solidity), heterogeneous
    in grayscale (high entropy / wide range), and non-triangular. Returns
    ``(label, is_target, score, features)`` with ``label`` in
    ``{'crystalline','contamination','ambiguous'}`` and ``score`` in ``[0,1]``
    (confidence in the target/not-target call)."""
    f = _mask_features(mask, img)
    if not f:
        return "ambiguous", None, 0.0, {}
    # Crystalline evidence: solid, regular, triangular, low texture.
    cry = (2.0 * (f["solidity"] > 0.9) + 2.0 * (f["tri"] > 0.75)
           + (f["gray_entropy"] < 3.2) + (f["circularity"] > 0.45)
           + (f["gray_range"] < 90) + (f["aspect"] < 2.2))
    # Contamination evidence: irregular, heterogeneous, non-triangular.
    con = (2.0 * (f["solidity"] < 0.85) + 2.0 * (f["gray_entropy"] > 3.6)
           + (f["tri"] < 0.6) + (f["gray_range"] > 110)
           + (f["circularity"] < 0.35) + (f["aspect"] > 3.0))
    total = cry + con
    if total <= 0:
        return "ambiguous", None, 0.0, f
    if cry >= con:
        return "crystalline", True, round(cry / (total), 2), f
    return "contamination", False, round(con / (total), 2), f


# ------------------------------------------------------- segment / pick (dl)

def _read_u8(img):
    """Uint8 grayscale of an image (path / PIL / float[0,1] / uint8 array)."""
    u8, _ = io.read_gray(img)
    return u8


def segment_flake(img, click_xy, *, method="dl", backend=None, classify=True,
                  allow_classical=True, **backend_kw) -> FlakeSegment:
    """Recognise the flake under ``click_xy`` and return a :class:`FlakeSegment`.

    ``method='v1'``/``'v2'`` run the classical triangle pickers (no mask, no DL
    deps). ``method='dl'`` runs the segmenter backend (see
    :func:`autodraw.dl_backends.resolve_backend`): ``backend`` forces one
    (``'onnx'``, ``'sam'``, ``'mobilesam'``, ``'fastsam'``, ``'grabcut'``); the
    default picks the best available, neural first, falling back to the classical
    ``grabcut`` reference when ``allow_classical`` (so it runs with no model).

    ``img`` should be a **native-resolution crop** around the click (the GUI /
    callers crop huge maps first); ``click_xy`` is in that crop's frame."""
    if method in ("v1", "v2"):
        u8, d = io.read_gray(img)
        v = (_pick_triangle_v2 if method == "v2" else _pick_triangle_v1)(d, click_xy)
        if v is None:
            return FlakeSegment(method=method, msg="no triangle found at that click")
        poly = np.asarray(v, float)
        seg = FlakeSegment(triangle=poly, polygon=poly, method=method, score=1.0)
        return seg

    if method != "dl":
        return FlakeSegment(method=method, msg=f"unknown method '{method}'")

    from . import dl_backends as dlb
    choice = dlb.resolve_backend(backend, allow_classical=allow_classical, **backend_kw)
    if choice.backend is None or not choice.available:
        why = "; ".join(f"{n}: {w}" for n, w in choice.tried if w) or "no backend available"
        return FlakeSegment(method="dl", msg=f"no DL backend available ({why})")

    u8 = _read_u8(img)
    try:
        mask = choice.backend.segment(u8, click_xy)
    except dlb.BackendUnavailable as e:
        return FlakeSegment(method="dl", backend=choice.name, msg=str(e))
    if mask is None or not mask.any():
        return FlakeSegment(method="dl", backend=choice.name,
                            msg=f"{choice.name}: no flake segmented at that click")

    tri = mask_to_triangle(mask)
    poly = mask_to_polygon(mask)
    seg = FlakeSegment(triangle=tri, polygon=poly, mask=mask, method="dl",
                       backend=choice.name, score=float(min(1.0, mask.sum() / max(1, mask.size))))
    seg.score = triangularity(mask)
    if classify:
        label, is_target, cscore, feats = classify_flake(mask, u8.astype(float))
        seg.label = label; seg.is_target = is_target; seg.features = feats
    if tri is None:
        seg.msg = f"{choice.name}: segmented a flake but could not fit a triangle"
    return seg


def pick_triangle(img, click_xy, *, method="v1", backend=None, **kw):
    """Unified click-to-triangle picker over ``method='v1'|'v2'|'dl'``.

    Drop-in for :func:`autodraw.triangles_v1.pick_triangle` /
    :func:`autodraw.triangles_v2.pick_triangle_by_click_v2`: returns a ``3x2``
    ``[x,y]`` triangle or ``None``. ``'dl'`` segments a mask and fits a triangle
    to it (arbitrary/irregular/broken flakes where the three-line fit fails)."""
    if method == "v1":
        u8, d = io.read_gray(img)
        return _pick_triangle_v1(d, click_xy)
    if method == "v2":
        u8, d = io.read_gray(img)
        return _pick_triangle_v2(d, click_xy)
    seg = segment_flake(img, click_xy, method="dl", backend=backend, **kw)
    return seg.triangle


# ------------------------------------------------------------ batch detect

def detect_flakes(img, *, method="v2", backend=None, drop_contamination=False,
                  **kw):
    """Batch flake detection returning a list of :class:`FlakeSegment`.

    ``v1``/``v2`` wrap the existing batch triangle detectors. ``dl`` seeds from
    the V2 candidate centroids and refines each with the segmenter (so it works
    with the click-prompt backends), classifying every mask and — when
    ``drop_contamination`` — discarding irregular remnant. ``img`` must fit in
    memory (crop huge maps first, as the classical detectors already require)."""
    if method in ("v1", "v2"):
        det = detect_material_triangles_v2 if method == "v2" else detect_material_triangles
        r = det(img, **{k: v for k, v in kw.items() if k in _DETECT_KW})
        return [FlakeSegment(triangle=np.asarray(v, float),
                             polygon=np.asarray(v, float), method=method, score=1.0)
                for v in r.vertices]

    if method != "dl":
        return []

    # DL batch: classical candidate centroids -> refine each with the segmenter.
    u8, d = io.read_gray(img)
    seeds = _candidate_seeds(d, **{k: v for k, v in kw.items() if k in _DETECT_KW})
    out = []
    seen = np.zeros(d.shape, bool)
    for (cx, cy) in seeds:
        if seen[int(cy), int(cx)]:
            continue
        seg = segment_flake(u8, (cx, cy), method="dl", backend=backend,
                            allow_classical=kw.get("allow_classical", True))
        if seg.mask is None or not seg.mask.any() or seg.triangle is None:
            continue
        seen |= seg.mask
        if drop_contamination and seg.is_target is False:
            continue
        out.append(seg)
    return out


_DETECT_KW = {"min_area", "max_area_frac", "grid_thresh", "solidity_min",
              "circ_min", "circ_max", "side_ratio_max", "tophat_radius",
              "min_score", "max_residual"}


def _candidate_seeds(img_d, *, grid_thresh=0.80, min_area=200, **_):
    """Centroids of dark, non-grid connected components — cheap prompt seeds for
    the DL batch path (each is fed to the click-prompt segmenter)."""
    from scipy import ndimage as ndi
    img_d = np.asarray(img_d, float)
    grid = io.box_any(img_d > grid_thresh, 21)
    p5 = io.prctile(img_d, 5); p95 = io.prctile(img_d, 95)
    mask = (img_d < p5 + 0.35 * (p95 - p5)) & ~grid
    mask = io.area_open(mask, int(min_area))
    lbl, n = io.label8(mask)
    seeds = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lbl == i)
        if ys.size < min_area:
            continue
        seeds.append((float(xs.mean()), float(ys.mean())))
    return seeds
