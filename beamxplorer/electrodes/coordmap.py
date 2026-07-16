"""Chip-level coordinate mapping + alignment-marker detection (project M2).

The recognition layer between "here is an image" and "here is where every device site sits on the
chip". Two capabilities, both GUI-free and in PIXELS ([col, row]) -- the SDK maps pixels->stage
microns with its CameraStageCalibration:

* :func:`fit_grid` -- fit a 2-D lattice to the detected bright-square array (the periodic contact-pad
  / substrate grid), assign every node an integer ``(col, row)`` index and a row-major ``serial``
  from the upper-left reference, and expose ``pixel_of`` / ``index_of``. This is the GLOBAL
  coordinate frame the proposal's 1.1 asks for.
* :func:`detect_crosses` -- locate ~fixed-size cross (``+``) alignment fiducials to SUB-PIXEL
  precision via matched-filter correlation, for the local writefield refinement of 1.2.

:func:`scan_chip` ties them together into a :class:`ChipMap` (global grid + indexed sites +
alignment crosses). Maps to the proposal's "System Inputs & Recognition" stage.

Head-less: numpy + scipy (+ skimage for peak finding). No matplotlib/tkinter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ============================================================ lattice fitting

@dataclass
class GridMap:
    """A fitted 2-D lattice over node centres.

    ``pixel = origin + col * a + row * b``. ``a`` points roughly +x (image right), ``b`` roughly +y
    (image down), so index ``(0, 0)`` is the upper-left reference node. ``index`` is the ``(col,
    row)`` per input centre (input order); ``residual_px`` is the RMS fit error.
    """
    a: np.ndarray
    b: np.ndarray
    origin: np.ndarray
    cols: int
    rows: int
    index: np.ndarray            # (N, 2) int, aligned to the input centres
    residual_px: float

    @property
    def pitch(self) -> Tuple[float, float]:
        return float(np.hypot(*self.a)), float(np.hypot(*self.b))

    def pixel_of(self, col, row) -> np.ndarray:
        return self.origin + col * self.a + row * self.b

    def index_of(self, xy) -> Tuple[int, int]:
        M = np.column_stack([self.a, self.b])
        ij = np.linalg.solve(M, np.asarray(xy, float) - self.origin)
        return int(round(ij[0])), int(round(ij[1]))

    def serial(self, col, row) -> int:
        """Row-major serial index from the upper-left reference (0-based)."""
        return int(row) * self.cols + int(col)


def _lattice_basis(centers: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Estimate the two primitive lattice vectors from nearest-neighbour difference vectors.

    Folds every NN delta into the half-plane (so ``+v`` / ``-v`` coincide), then greedily clusters
    the deltas in VECTOR space (rotation- and aspect-ratio-robust: no angle histogram, no fixed
    pitch). The basis is the two SHORTEST well-supported, linearly-independent cluster centroids --
    so diagonals (``a+b``, longer, integer combinations) are naturally skipped, and rectangular
    lattices (two different pitches) work. Returns ``(a, b)`` or ``None``.
    """
    from scipy.spatial import cKDTree
    n = len(centers)
    if n < 4:
        return None
    tree = cKDTree(centers)
    k = min(9, n)
    dists, idx = tree.query(centers, k=k)
    nn = float(np.median(dists[:, 1]))               # typical nearest-neighbour spacing
    deltas = []
    for i in range(n):
        for j in range(1, k):
            d = centers[idx[i, j]] - centers[i]
            if np.hypot(*d) < 3.2 * nn:              # generous: keep both axes even if rectangular
                deltas.append(d)
    if len(deltas) < 3:
        return None
    deltas = np.asarray(deltas, float)
    neg = (deltas[:, 0] < 0) | ((np.abs(deltas[:, 0]) < 1e-9) & (deltas[:, 1] < 0))
    deltas[neg] = -deltas[neg]                        # fold to [0, pi)

    tol = 0.3 * nn
    clusters = []                                    # [centroid, members]
    for d in deltas[np.argsort(np.hypot(deltas[:, 0], deltas[:, 1]))]:
        for c in clusters:
            if np.hypot(*(d - c[0])) < tol:
                c[1].append(d); c[0] = np.mean(c[1], axis=0)
                break
        else:
            clusters.append([d.copy(), [d]])
    # A true lattice axis recurs at MOST nodes, so demand high support -- this rejects the short
    # spurious vectors a few stray/outlier points contribute (which would otherwise win by being
    # shorter than the real pitch).
    support = max(4, int(0.25 * n))
    cand = sorted(([float(np.hypot(*c[0])), c[0]] for c in clusters if len(c[1]) >= support),
                  key=lambda t: t[0])
    if len(cand) < 2:
        return None
    a = cand[0][1]
    la = np.hypot(*a)
    for mag, v in cand[1:]:                           # first independent, well-angled partner
        cross = abs(a[0] * v[1] - a[1] * v[0])
        ang = np.degrees(np.arccos(np.clip(abs(np.dot(a, v)) / (la * mag), 0.0, 1.0)))
        if cross > 0.2 * la * mag and 20.0 < ang < 160.0:
            return np.asarray(a, float), np.asarray(v, float)
    return None


def _orient(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sign/label the axes so ``a`` is the more-horizontal one pointing +x and ``b`` the more-
    vertical one pointing +y (image coords: +y is down). Upper-left node becomes ``(0, 0)``."""
    a = a.copy(); b = b.copy()
    if abs(a[0]) < abs(b[0]):                        # a should be the more horizontal axis
        a, b = b, a
    if a[0] < 0:
        a = -a
    if b[1] < 0:
        b = -b
    return a, b


def fit_grid(centers, refine_iters: int = 3) -> Optional[GridMap]:
    """Fit a 2-D lattice to node ``centers`` (Nx2 pixel ``[x, y]``).

    Estimates the basis, assigns integer indices, then alternates least-squares refit of
    ``(origin, a, b)`` with re-indexing so missing/noisy nodes don't bias the frame. Returns a
    :class:`GridMap` (indices shifted so the upper-left reference is ``(0, 0)``) or ``None`` if no
    consistent lattice is found (< 4 nodes, collinear, or residual too large).
    """
    centers = np.asarray(centers, float)
    if centers.shape[0] < 4:
        return None
    basis = _lattice_basis(centers)
    if basis is None:
        return None
    a, b = _orient(*basis)
    origin = centers[np.argmin(centers[:, 0] + centers[:, 1])]  # tentative upper-left

    idx = None
    for _ in range(max(1, refine_iters)):
        M = np.column_stack([a, b])
        if abs(np.linalg.det(M)) < 1e-6:
            return None
        ij = np.linalg.solve(M, (centers - origin).T).T
        idx = np.round(ij).astype(int)
        # reject outliers (spurious detections that snap to a far index) before the refit, so they
        # don't drag the fitted frame: keep points close to their rounded lattice node.
        pitch = 0.5 * (np.hypot(*a) + np.hypot(*b))
        pred = origin + idx[:, 0:1] * a + idx[:, 1:2] * b
        res = np.hypot(*(pred - centers).T)
        inl = res < max(0.4 * pitch, 3.0 * np.median(res) + 1e-9)
        if inl.sum() < 4:
            inl = np.ones(len(idx), bool)
        A = np.column_stack([np.ones(inl.sum()), idx[inl, 0], idx[inl, 1]])
        coef, *_ = np.linalg.lstsq(A, centers[inl], rcond=None)  # rows: origin, a, b (x|y cols)
        origin, a, b = coef[0], coef[1], coef[2]

    a, b = _orient(a, b)
    pitch = 0.5 * (np.hypot(*a) + np.hypot(*b))
    M = np.column_stack([a, b])
    idx = np.round(np.linalg.solve(M, (centers - origin).T).T).astype(int)
    # identify inliers, then shift indices so the upper-left INLIER node is (0, 0) -- an outlier
    # must not define the reference corner.
    pred = origin + idx[:, 0:1] * a + idx[:, 1:2] * b
    res = np.hypot(*(pred - centers).T)
    inl = res < max(0.4 * pitch, 3.0 * np.median(res) + 1e-9)
    if inl.sum() < 4:
        inl = np.ones(len(idx), bool)
    idx -= idx[inl].min(axis=0)
    # final least-squares fit of (origin, a, b) on the inliers for the shifted indices
    A = np.column_stack([np.ones(inl.sum()), idx[inl, 0], idx[inl, 1]])
    coef, *_ = np.linalg.lstsq(A, centers[inl], rcond=None)
    origin, a, b = coef[0], coef[1], coef[2]
    pred = origin + idx[:, 0:1] * a + idx[:, 1:2] * b
    res = np.hypot(*(pred - centers).T)
    inl2 = res < max(0.4 * pitch, 3.0 * np.median(res) + 1e-9)
    residual = float(np.sqrt(np.mean(res[inl2] ** 2))) if inl2.any() else float(np.mean(res))
    if residual > 0.35 * pitch:                      # inconsistent -> not a real lattice
        return None
    return GridMap(a=a, b=b, origin=origin,
                   cols=int(idx[:, 0].max()) + 1, rows=int(idx[:, 1].max()) + 1,
                   index=idx, residual_px=residual)


# ================================================= alignment-cross detection

def _cross_template(arm_px: float, width_px: float) -> np.ndarray:
    """Zero-mean plus-shaped ``+`` matched filter (``+1`` on the cross arms, negative on the
    surrounding box so the response is background-invariant)."""
    arm = max(2, int(round(arm_px)))
    w = max(1, int(round(width_px)))
    size = 2 * arm + 1
    t = np.zeros((size, size), float)
    c = arm
    hw = w // 2
    t[c - hw:c + hw + 1, :] = 1.0                    # horizontal bar
    t[:, c - hw:c + hw + 1] = 1.0                    # vertical bar
    t -= t.mean()                                    # zero-mean -> ignores DC / gradient offset
    return t


def _parabolic_offset(ym: float, y0: float, yp: float) -> float:
    """Sub-sample peak position from three samples (vertex of the fitted parabola), clamped."""
    denom = ym - 2.0 * y0 + yp
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))


@dataclass
class Cross:
    """A detected alignment cross. ``xy`` is the sub-pixel centre ``[col, row]``; ``score`` is the
    matched-filter response (higher = stronger)."""
    xy: np.ndarray
    score: float


def detect_crosses(img, arm_px: float = 20.0, width_px: float = 4.0,
                   polarity: str = "dark", min_sep: Optional[float] = None,
                   rel_thresh: float = 0.45, max_count: int = 64) -> List[Cross]:
    """Locate cross (``+``) alignment fiducials to SUB-PIXEL precision.

    Matched-filters the image with a plus template (:func:`_cross_template`), finds well-separated
    response peaks above ``rel_thresh`` of the maximum, and refines each centre with a parabolic fit
    on the 3x3 response neighbourhood. ``polarity``: ``"dark"`` (fiducial darker than substrate --
    the wafer-map channels/marks), ``"bright"``, or ``"auto"`` (whichever gives the stronger peak).
    ``arm_px`` / ``width_px`` size the template (µm -> px via the scale). Returns :class:`Cross` list
    sorted by score.
    """
    img = np.asarray(img, float)
    if img.max() > 1.5:
        img = img / 255.0
    from scipy.ndimage import correlate
    t = _cross_template(arm_px, width_px)
    cval = float(img.mean())                          # pad with the mean; the zero-mean template

    def response(sign):                               # then contributes ~0 across the border
        return correlate(img, sign * t, mode="constant", cval=cval)

    if polarity == "auto":
        rb, rd = response(+1.0), response(-1.0)
        resp = rb if rb.max() >= rd.max() else rd
    else:
        resp = response(-1.0 if polarity == "dark" else +1.0)

    from skimage.feature import peak_local_max
    sep = int(min_sep) if min_sep else max(3, int(1.5 * arm_px))
    thr = float(resp.max()) * rel_thresh
    peaks = peak_local_max(resp, min_distance=sep, threshold_abs=thr, num_peaks=max_count,
                           exclude_border=max(2, int(arm_px)))   # skip border correlation artifacts

    out: List[Cross] = []
    h, w = resp.shape
    for r, c in peaks:
        dr = _parabolic_offset(resp[r - 1, c], resp[r, c], resp[r + 1, c]) if 0 < r < h - 1 else 0.0
        dc = _parabolic_offset(resp[r, c - 1], resp[r, c], resp[r, c + 1]) if 0 < c < w - 1 else 0.0
        out.append(Cross(xy=np.array([c + dc, r + dr], float), score=float(resp[r, c])))
    out.sort(key=lambda x: -x.score)
    return out


# ==================================================== chip scan orchestration

@dataclass
class ChipMap:
    """A scanned chip: the global lattice, the indexed device sites, and the alignment crosses.

    ``sites`` is a list of ``{col, row, serial, pixel, bbox}`` (serial = row-major from the upper-
    left reference), sorted by serial. All coordinates are pixels ``[col, row]``; the SDK maps them
    to stage microns via its CameraStageCalibration.
    """
    grid: Optional[GridMap]
    sites: List[dict] = field(default_factory=list)
    crosses: List[Cross] = field(default_factory=list)
    n_pads: int = 0
    msg: str = ""

    @property
    def ok(self) -> bool:
        return self.grid is not None and len(self.sites) > 0


def scan_chip(image, *, scale_ppu: float = 1.97, pad_thresh: float = 0.85,
              pad_min_area_frac: float = 0.004, detect_align: bool = True,
              cross_um: float = 20.0, cross_width_um: float = 4.0,
              cross_polarity: str = "dark") -> ChipMap:
    """Scan a chip frame into a :class:`ChipMap` (proposal stage 1: System Inputs & Recognition).

    Detects the bright contact-pad / grid-square array, fits the GLOBAL coordinate lattice
    (:func:`fit_grid`) and assigns every pad a ``(col, row)`` index + row-major serial from the
    upper-left reference, then (optionally) locates the ~``cross_um`` µm alignment crosses to
    sub-pixel (:func:`detect_crosses`) for local-frame refinement. ``image`` is a grayscale array or
    a source with ``.full()`` -- pass a crop/overview for huge maps (full-frame pad detection on a
    ~129 MP map would exhaust memory). ``scale_ppu`` (px/µm) sizes the cross template.
    """
    from .pads import detect_contact_pads
    from ._imageops import read_gray
    arr = image.full() if hasattr(image, "full") else image
    _u8, img_d = read_gray(arr)
    pads = detect_contact_pads(img_d, pad_thresh, pad_min_area_frac)

    grid = fit_grid(np.array([p.center for p in pads])) if len(pads) >= 4 else None
    sites: List[dict] = []
    if grid is not None:
        for k, p in enumerate(pads):
            col, row = int(grid.index[k, 0]), int(grid.index[k, 1])
            sites.append(dict(col=col, row=row, serial=grid.serial(col, row),
                              pixel=(float(p.center[0]), float(p.center[1])),
                              bbox=tuple(float(x) for x in p.bbox)))
        sites.sort(key=lambda s: s["serial"])

    crosses: List[Cross] = []
    if detect_align:
        arm = max(3.0, 0.5 * cross_um * scale_ppu)   # arm = half the cross span
        wid = max(1.0, cross_width_um * scale_ppu)
        crosses = detect_crosses(img_d, arm_px=arm, width_px=wid, polarity=cross_polarity)

    msg = "" if grid is not None else f"no lattice fitted ({len(pads)} pad(s), need >= 4 in a grid)"
    return ChipMap(grid=grid, sites=sites, crosses=crosses, n_pads=len(pads), msg=msg)
