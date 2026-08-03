"""V2 triangle detection — robust ensemble pipeline.

Ports of:
    v2_layerMasks.m         -> layer_masks
    v2_segmentTriangles.m   -> segment_triangles
    v2_fitTriangleRobust.m  -> fit_triangle_robust  (RANSAC 3-line + DP fallback)
    v2_orderCCW.m           -> order_ccw  (re-exported from .geometry)
    v2_detectMaterialTriangles.m -> detect_material_triangles_v2
    v2_pickTriangleByClick.m     -> pick_triangle_by_click_v2

V2 replaces V1's single fixed-sensitivity threshold + centroid-angular vertex
pick with: ensemble segmentation (multi-sensitivity adaptive + Otsu + intensity
k-means layers + watershed split) and geometry-driven acceptance (RANSAC
three-line fit, Douglas–Peucker fallback) with relaxed coarse gates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
from skimage import measure

from . import _imageops as io
from .geometry import order_ccw, point_segment_dist
from .triangles_v1 import DetectResult


# ===================================================================== layers

def _kmeans1d(samples, k, seed=0, replicates=2, max_iter=50):
    """1-D k-means (k-means++ init, Lloyd iterations). Returns ``k`` centers.

    Stand-in for MATLAB ``kmeans(x, k, 'Replicates', 2, 'Start', 'plus')`` on
    pixel intensities. Deterministic given ``seed``; exact cluster boundaries
    need not match MATLAB since the layer masks are one of many ensemble
    members.
    """
    samples = np.asarray(samples, float).ravel()
    rng = np.random.default_rng(seed)
    best_centers, best_inertia = None, np.inf
    for _ in range(replicates):
        centers = [float(samples[rng.integers(len(samples))])]
        for _ in range(1, k):
            d2 = np.min((samples[:, None] - np.array(centers)[None, :]) ** 2, axis=1)
            tot = d2.sum()
            if tot <= 0:
                centers.append(float(samples[rng.integers(len(samples))]))
            else:
                centers.append(float(samples[rng.choice(len(samples), p=d2 / tot)]))
        centers = np.array(centers, float)
        assign = np.zeros(len(samples), int)
        for _ in range(max_iter):
            assign = np.argmin(np.abs(samples[:, None] - centers[None, :]), axis=1)
            new = centers.copy()
            for c in range(k):
                m = assign == c
                if m.any():
                    new[c] = samples[m].mean()
            if np.allclose(new, centers):
                centers = new
                break
            centers = new
        inertia = float(np.sum((samples - centers[assign]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_centers = inertia, centers
    return best_centers


def layer_masks(img_d, grid_mask, k=4):
    """Intensity-cluster masks (``v2_layerMasks``). The brightest cluster is
    assumed substrate and dropped; each darker cluster becomes a candidate
    flake mask. Returns a list of ``HxW`` boolean masks."""
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    valid = ~grid_mask
    if np.count_nonzero(valid) < 1000:
        return []

    idx_valid = np.flatnonzero(valid)
    if idx_valid.size > 200000:
        sub = idx_valid[np.round(np.linspace(0, idx_valid.size - 1, 200000)).astype(int)]
    else:
        sub = idx_valid
    samples = img_d.ravel()[sub]

    try:
        C = _kmeans1d(samples, k, seed=0, replicates=2, max_iter=50)
    except Exception:
        return []
    C = np.sort(C.ravel())

    substrate = C[-1]
    midpoints = (C[:-1] + C[1:]) / 2.0

    masks = []
    for j in range(k - 1):
        lo = 0.0 if j == 0 else midpoints[j - 1]
        hi = midpoints[j]
        m = (img_d >= lo) & (img_d < hi)
        m[grid_mask] = False
        if (substrate - C[j]) < 0.02:
            continue
        m = io.area_open(m, 30)
        m = io.fill_small_holes(m, 30)
        nnz = int(m.sum())
        if nnz < 100:
            continue
        if nnz > 0.9 * rows * cols:
            continue
        masks.append(m)
    return masks


# ================================================================ segment

@dataclass
class Candidate:
    mask: np.ndarray       # bbox-sized boolean crop of the component
    offset: np.ndarray     # [xOff, yOff]; add to crop-local [x,y] -> image coords
    area: float
    centroid: np.ndarray   # [x, y] in full-image coords
    split: bool = False    # True = a watershed SUB-region of a clump, not a whole component


#: Value of ``Candidate.split`` for each :func:`segment_triangles` pass, named for readability.
WHOLE, SPLIT = False, True


def _cleanup_mask(m):
    m = io.area_open(m, 8)
    m = io.fill_small_holes(m, 8)
    return m


def _watershed_peaks(mask, dist, min_distance):
    """Distance-transform watershed seeded at DT peaks — one marker per local
    maximum of the distance transform (~one per convex object). Splits a clump
    of touching triangles into per-triangle regions far better than the
    h-minima split, and is faster. Returns a labelled image (0 = ridge/bg)."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    peaks = peak_local_max(dist, min_distance=int(min_distance), labels=mask,
                           exclude_border=False)
    if peaks.shape[0] == 0:
        return measure.label(mask, connectivity=2)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, peaks.shape[0] + 1)
    return watershed(-dist, markers=markers, mask=mask, watershed_line=True)


def _region_candidate(rr, cc, rows, cols, area, cen_xy, split=WHOLE):
    pad = 2
    r1p = max(0, int(rr.min()) - pad); r2p = min(rows, int(rr.max()) + pad + 1)
    c1p = max(0, int(cc.min()) - pad); c2p = min(cols, int(cc.max()) + pad + 1)
    cm_crop = np.zeros((r2p - r1p, c2p - c1p), bool)
    cm_crop[rr - r1p, cc - c1p] = True
    return Candidate(mask=cm_crop, offset=np.array([c1p, r1p], float),
                     area=float(area), centroid=np.asarray(cen_xy, float), split=split)


def segment_triangles(img_d, *, min_area=300, max_area_frac=0.12, grid_thresh=0.80,
                      tophat_radius=250, solidity_gate=0.65, split_min_dist=None):
    """Ensemble segmentation (``v2_segmentTriangles``, self-corrected). Returns a
    list of :class:`Candidate`.

    Instance separation is the recall bottleneck on dense CVD-triangle fields: a
    clump of touching flakes is one connected component and fits as a single
    skewed triangle. This now splits the mask union with a **distance-transform
    peak-seeded watershed** (`_watershed_peaks`, one marker per DT local maximum,
    spacing auto-scaled to the typical flake inradius) — which yields ~2x the
    candidate regions of the old dual h-minima split, faster. Each split region
    AND each isolated clean component becomes a candidate; the fit + IoU-NMS pick
    the real triangles."""
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    max_area = max_area_frac * rows * cols

    # 1. Grid-bar mask
    raw_bright = img_d > grid_thresh
    grid_mask = io.box_any(raw_bright, 41)

    # 2. Illumination flatten
    dsf = 8
    img_small = io.imresize_scale(img_d, 1.0 / dsf)
    se_rad = max(3, int(round(tophat_radius / dsf)))
    bg_small = io.grey_dilate_disk(img_small, se_rad)
    bg = io.imresize(bg_small, (rows, cols))
    img_bh = np.maximum(0.0, bg - img_d)
    img_bh = io.median3(img_bh)

    # 3. CLAHE
    img_half = io.imresize_scale(img_bh, 0.5)
    n_tiles = np.maximum([2, 2], np.round(np.array(img_half.shape) / 100)).astype(int)
    img_half = io.adapthisteq(img_half, n_tiles=tuple(n_tiles), clip_limit=0.02)
    img_enh = io.imresize(img_half, (rows, cols))

    # 4. Ensemble of masks -> union
    masks = []
    for sens in (0.40, 0.55, 0.70):
        m = io.adaptive_binarize_bright(img_enh, sensitivity=sens)
        m[grid_mask] = False
        masks.append(_cleanup_mask(m))

    try:
        t_g = io.otsu(img_bh)
        m_g = img_bh > t_g
        m_g[grid_mask] = False
        masks.append(_cleanup_mask(m_g))
    except Exception:
        pass

    try:
        for layer in layer_masks(img_d, grid_mask, 4):
            m_l = _cleanup_mask(layer)
            if m_l.any():
                masks.append(m_l)
    except Exception:
        pass

    mask_union = np.zeros((rows, cols), bool)
    for m in masks:
        mask_union |= m

    # 5. Pass 1 — isolated singles from the raw ensemble masks (the original
    # workhorse: an un-touching triangle is already its own component). Deduped
    # across the ensemble by the accepted-pixel overlap gate.
    cands = []
    accepted = np.zeros((rows, cols), bool)
    for m in masks:
        for p in io.regionprops8(m):
            a = p.area
            # Area first: it is free, solidity is not. ``or`` short-circuits, so a region
            # failing the size gate never pays for a convex hull.
            if a < min_area or a > max_area:
                continue
            sol = io.region_solidity(p)         # the hull rasterisation -- see _imageops
            if sol < solidity_gate:
                continue
            rr = p.coords[:, 0]; cc = p.coords[:, 1]
            if accepted[rr, cc].sum() > 0.60 * a:
                continue
            cands.append(_region_candidate(rr, cc, rows, cols, a,
                                           (p.centroid[1], p.centroid[0]), split=WHOLE))
            if sol >= 0.85:
                accepted[rr, cc] = True

    # 6. Pass 2 — split the union with a DT peak-seeded watershed (one marker per
    # flake) and add sub-regions living inside CLUMPS the raw masks left merged
    # (i.e. not already covered by an accepted clean single). This is the recall
    # win on dense touching-triangle fields. Spacing auto-scales to the typical
    # flake inradius (median DT peak) so it separates without shredding.
    dist = io.distance_transform(mask_union)
    if split_min_dist is None:
        pk = dist[dist > 1]
        typ = float(np.median(pk)) if pk.size else 6.0
        split_min_dist = int(max(5, min(16, round(1.1 * typ))))
    lbl_split = _watershed_peaks(mask_union, dist, split_min_dist)
    for p in measure.regionprops(lbl_split):
        a = p.area
        if a < min_area or a > max_area:
            continue
        if io.region_solidity(p) < solidity_gate:
            continue
        rr = p.coords[:, 0]; cc = p.coords[:, 1]
        if accepted[rr, cc].sum() > 0.50 * a:        # a clean single already covers it
            continue
        cands.append(_region_candidate(rr, cc, rows, cols, a,
                                       (p.centroid[1], p.centroid[0]), split=SPLIT))
    return cands


# ===================================================================== fit

def fit_triangle_robust(comp_mask, *, ransac_iters=200, max_residual=3.0):
    """Fit a triangle to a connected-component mask (``v2_fitTriangleRobust``).

    Returns ``(v, score, residual)``: ``v`` is a ``3x2`` CCW vertex array (or
    ``None``); ``score`` is the inlier fraction; ``residual`` is the mean
    boundary-to-edge distance (px). Tries RANSAC three-line fit first, then a
    Douglas–Peucker polygon reduction, and keeps the better candidate.
    """
    comp_mask = np.asarray(comp_mask, bool)

    pts = io.longest_boundary(comp_mask)
    if pts is None or pts.shape[0] < 20:
        return None, 0.0, np.inf
    if np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if pts.shape[0] < 20:
        return None, 0.0, np.inf

    closed = np.vstack([pts, pts[0]])
    perimeter = float(np.sum(np.hypot(*np.diff(closed, axis=0).T)))
    tol = max(1.5, 0.01 * perimeter)

    vR, sR, rR = _ransac_three_lines(pts, tol, ransac_iters)
    vD, sD, rD = _douglas_peucker_triangle(pts, perimeter, comp_mask)

    cands = [(vR, sR, rR), (vD, sD, rD)]
    # The convex-hull corner fit (robust to one merged edge) is only needed when
    # the line fits didn't land a crisp triangle — computing it lazily keeps the
    # dense-field recall gain without paying its ConvexHull cost on clean flakes.
    line_best = min((r for v, s, r in cands if v is not None), default=np.inf)
    if line_best > 2.0:
        cands.append(_hull_corner_triangle(comp_mask, pts))

    best = (None, 0.0, np.inf)
    for v, s, r in cands:
        if v is None:
            continue
        if r <= max_residual and s > best[1]:
            best = (v, s, r)
    if best[0] is None:
        for v, s, r in cands:
            if v is None:
                continue
            if r < best[2]:
                best = (v, s, r)
    if best[0] is None:
        return None, 0.0, np.inf
    return order_ccw(best[0]), best[1], best[2]


def _ransac_three_lines(pts, tol, n_iter):
    """Three-line RANSAC triangle fit — vectorised.

    All ``n_iter`` two-point line hypotheses per side are evaluated at once (an
    ``n_iter x n_pts`` distance matrix) instead of a Python loop, so the fit is
    ~5-8x faster with statistically-equivalent results (RANSAC keeps the
    best-supported line either way; the batch detector is behavioural, not
    bit-exact — see CLAUDE.md)."""
    pts = np.asarray(pts, float)
    N = pts.shape[0]
    if N < 20:
        return None, 0.0, np.inf

    remaining = np.ones(N, bool)
    lines = np.zeros((3, 3))
    rng = np.random.default_rng(0)
    for L in range(3):
        idx = np.flatnonzero(remaining)
        if idx.size < 10:
            return None, 0.0, np.inf
        sub_pts = pts[idx]
        m = idx.size

        # sample n_iter distinct point pairs from the remaining boundary points
        i1 = rng.integers(0, m, n_iter)
        i2 = (i1 + rng.integers(1, m, n_iter)) % m          # i2 != i1
        p1 = sub_pts[i1]; p2 = sub_pts[i2]
        d = p2 - p1
        nrm = np.hypot(d[:, 0], d[:, 1])
        valid = nrm >= 1.0
        nrm = np.where(valid, nrm, 1.0)
        a = -d[:, 1] / nrm; b = d[:, 0] / nrm
        c = -(a * p1[:, 0] + b * p1[:, 1])
        # distances of every sub-point to every hypothesis line -> (n_iter, m)
        dist = np.abs(a[:, None] * sub_pts[:, 0][None, :]
                      + b[:, None] * sub_pts[:, 1][None, :] + c[:, None])
        counts = (dist < tol).sum(axis=1)
        counts[~valid] = -1
        k = int(np.argmax(counts))
        if counts[k] < 5:
            return None, 0.0, np.inf
        best_line = np.array([a[k], b[k], c[k]])

        d_all = np.abs(best_line[0] * sub_pts[:, 0] + best_line[1] * sub_pts[:, 1]
                       + best_line[2])
        in_pts = sub_pts[d_all < tol]
        if in_pts.shape[0] >= 2:
            best_line = _fit_line_tls(in_pts)

        lines[L] = best_line
        d_orig = np.abs(best_line[0] * pts[:, 0] + best_line[1] * pts[:, 1]
                        + best_line[2])
        remaining = remaining & (d_orig >= tol)

    V = np.zeros((3, 2))
    for k in range(3):
        i = k; j = (k + 1) % 3
        V[k] = _intersect_lines(lines[i], lines[j])
    if not np.all(np.isfinite(V)):
        return None, 0.0, np.inf

    V = order_ccw(V)
    residual = _mean_boundary_to_triangle(pts, V)
    segs = np.vstack([V, V[0]])
    total_inliers = 0
    for e in range(3):
        total_inliers += int(np.sum(point_segment_dist(pts, segs[e], segs[e + 1]) < tol))
    score = min(1.0, total_inliers / N)
    return V, score, residual


def _hull_corner_triangle(comp_mask, pts):
    """Fit a triangle from the 3 sharpest convex-hull corners (V1's centroid-
    angular pick). Unlike the 3-line/DP fits it does not need 3 *clean* edges, so
    it recovers a triangle that touches a neighbour along one edge (the merge
    corrupts an edge but leaves the three corners as hull extremes) — the common
    dense-field miss. Returns ``(v, fill_score, residual)`` or ``(None, 0, inf)``."""
    from .triangles_v1 import _fit_triangle_to_hull
    rr, cc = np.nonzero(comp_mask)
    if rr.size < 30:
        return None, 0.0, np.inf
    fg = np.column_stack([cc, rr]).astype(float)          # [x,y]
    hull = io.convex_hull_xy(fg)
    v = _fit_triangle_to_hull(hull, fg.mean(0))
    if v is None:
        return None, 0.0, np.inf
    v = order_ccw(v)
    residual = _mean_boundary_to_triangle(pts, v)
    score = _triangle_fill_score(v, comp_mask)
    return v, score, residual


def _douglas_peucker_triangle(pts, perimeter, comp_mask):
    for eps_px in np.array([0.02, 0.03, 0.05, 0.08]) * perimeter:
        red = _dp_simplify(pts, eps_px)
        if red.shape[0] > 1 and np.array_equal(red[0], red[-1]):
            red = red[:-1]
        if red.shape[0] == 3:
            V = order_ccw(red)
            residual = _mean_boundary_to_triangle(pts, V)
            score = _triangle_fill_score(V, comp_mask)
            return V, score, residual
    return None, 0.0, np.inf


def _mean_boundary_to_triangle(pts, V):
    segs = np.vstack([V, V[0]])
    d_min = np.full(pts.shape[0], np.inf)
    for e in range(3):
        d_min = np.minimum(d_min, point_segment_dist(pts, segs[e], segs[e + 1]))
    return float(np.mean(d_min))


def _fit_line_tls(pts):
    c = pts.mean(0)
    X = pts - c
    _, _, Vh = np.linalg.svd(X, full_matrices=False)
    n = Vh[-1]
    a, b = n[0], n[1]
    cc = -(a * c[0] + b * c[1])
    nrm = np.hypot(a, b)
    return np.array([a, b, cc]) / nrm


def _intersect_lines(l1, l2):
    A = np.array([[l1[0], l1[1]], [l2[0], l2[1]]])
    rhs = np.array([-l1[2], -l2[2]])
    if abs(np.linalg.det(A)) < 1e-9:
        return np.array([np.nan, np.nan])
    return np.linalg.solve(A, rhs)


def _triangle_fill_score(V, comp_mask):
    from skimage.draw import polygon
    H, W = comp_mask.shape
    tot = comp_mask.sum()
    if tot == 0:
        return 0.0
    rr, cc = polygon(np.asarray(V)[:, 1], np.asarray(V)[:, 0], (H, W))  # fast raster
    inside = np.zeros((H, W), bool)
    inside[rr, cc] = True
    return float(np.sum(inside & comp_mask) / tot)


def _dp_simplify(pts, eps_px):
    pts = np.asarray(pts, float)
    n = pts.shape[0]
    if n < 3:
        return pts
    d0 = np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])
    i_split = int(np.argmax(d0))
    if i_split <= 0 or i_split >= n - 1:
        i_split = n // 2
    left = _dp_recurse(pts[:i_split + 1], eps_px)
    right = _dp_recurse(pts[i_split:], eps_px)
    return np.vstack([left[:-1], right[:-1]])


def _dp_recurse(pts, eps_px):
    pts = np.asarray(pts, float)
    n = pts.shape[0]
    if n < 3:
        return pts
    a = pts[0]; b = pts[-1]
    d = point_segment_dist(pts[1:-1], a, b)
    i_max = int(np.argmax(d)) + 1
    d_max = float(d[i_max - 1])
    if d_max > eps_px:
        left = _dp_recurse(pts[:i_max + 1], eps_px)
        right = _dp_recurse(pts[i_max:], eps_px)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


# ================================================================ detect

def _interior_angles_deg(v):
    """Interior angles (deg) of a 3x2 triangle, in vertex order."""
    v = np.asarray(v, float)
    out = np.empty(3)
    for i in range(3):
        u = v[(i + 1) % 3] - v[i]; w = v[(i + 2) % 3] - v[i]
        cs = np.dot(u, w) / (np.hypot(*u) * np.hypot(*w) + 1e-9)
        out[i] = np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))
    return out


@dataclass
class TriangleFit:
    """Outcome of the v2 accept gates for ONE candidate region.

    ``reject`` is ``""`` when accepted, else the name of the FIRST gate that rejected it. The
    reason matters to :mod:`scan`, which keeps non-triangular blobs: every gate except
    ``contrast`` is asking "is this a triangle?", so a blob that fails only those is still a real
    object worth outlining. ``contrast`` alone asks "is this material at all?" -- a region
    indistinguishable from substrate is junk on any path.
    """
    vertices: object            # 3x2 [x,y] in IMAGE coords, or None when nothing fitted
    score: float
    residual: float
    area: float                 # fitted-triangle area (px)
    reject: str = ""

    @property
    def ok(self) -> bool:
        return not self.reject


#: Gates that only say "not a triangle" -- see :class:`TriangleFit`.
SHAPE_REJECTS = ("no_fit", "fit_quality", "side_ratio", "angles", "fill_ratio")


def evaluate_triangle_candidate(c, img_d, substrate_i, *, min_score=0.44, max_residual=4.6,
                                side_ratio_max=2.4, min_fill_ratio=0.70, min_contrast=0.03,
                                angle_min=37.0, angle_max=83.0) -> TriangleFit:
    """Fit + gate one :class:`Candidate` -- the per-candidate half of
    :func:`detect_material_triangles_v2`, factored out so :mod:`scan` applies the SAME gates
    instead of a second copy of them (the defaults here are that function's defaults, and it is
    the only caller that sets them).

    ``substrate_i`` is the substrate intensity the caller measured over the whole frame.
    """
    v_local, score, residual = fit_triangle_robust(c.mask, max_residual=max_residual)
    if v_local is None:
        return TriangleFit(None, 0.0, float(residual), 0.0, "no_fit")
    v = v_local + c.offset
    if score < min_score or residual > max_residual:
        return TriangleFit(v, float(score), float(residual), 0.0, "fit_quality")
    d = np.array([np.hypot(*(v[0] - v[1])), np.hypot(*(v[1] - v[2])),
                  np.hypot(*(v[2] - v[0]))])
    sd = np.sort(d)
    if sd[0] < 5 or (sd[2] / sd[0]) > side_ratio_max:
        return TriangleFit(v, float(score), float(residual), 0.0, "side_ratio")
    ang = _interior_angles_deg(v)               # equilateral gate: reject
    if not np.all((ang > angle_min) & (ang < angle_max)):  # slivers / merged
        return TriangleFit(v, float(score), float(residual), 0.0, "angles")
    t_area = io.polyarea(v[:, 0], v[:, 1])      # clumps / cross-spanning fits
    if t_area / c.area < min_fill_ratio:
        return TriangleFit(v, float(score), float(residual), float(t_area), "fill_ratio")
    if not _triangle_contrast_ok(img_d, v, substrate_i, min_contrast):
        return TriangleFit(v, float(score), float(residual), float(t_area), "contrast")
    return TriangleFit(v, float(score), float(residual), float(t_area), "")


def mask_contrast_ok(img_d, mask, offset, substrate_i, min_contrast):
    """The :func:`_triangle_contrast_ok` test over a candidate MASK instead of a fitted triangle.

    For a non-triangular blob the fitted triangle is the wrong region to measure -- it spills over
    substrate the object does not cover -- so the mask path measures the object itself.
    """
    mask = np.asarray(mask, bool)
    if not mask.any():
        return False
    H, W = img_d.shape
    x0, y0 = int(round(offset[0])), int(round(offset[1]))
    rr, cc = np.nonzero(mask)
    rr = rr + y0; cc = cc + x0
    inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    if inside.sum() < 10:
        return False
    i_in = float(img_d[rr[inside], cc[inside]].mean())
    return abs(i_in - substrate_i) >= min_contrast


def substrate_intensity(img_d, grid_thresh=0.80):
    """The substrate intensity the v2 gates compare against: the 80th percentile of the
    non-grid pixels (median if the frame is essentially all grid)."""
    non_grid = img_d[img_d < grid_thresh]
    if non_grid.size < 1000:
        return float(np.median(img_d))
    return io.prctile(non_grid, 80)


def detect_material_triangles_v2(img, *, visualize=False, out_path=None,
                                 min_area=200, max_area_frac=0.12,
                                 solidity_gate=0.65, side_ratio_max=2.4,
                                 tophat_radius=250, grid_thresh=0.80,
                                 min_score=0.44, max_residual=4.6,
                                 min_fill_ratio=0.70, min_contrast=0.03,
                                 angle_min=37.0, angle_max=83.0,
                                 iou_nms_thresh=0.45):
    """Robust batch detector (``v2_detectMaterialTriangles``). ``img`` may be a
    path or array.

    Self-corrected on the real dense CVD-triangle maps (2026-07-10): an explicit
    **equilateral angle gate** (every interior angle in ``[angle_min, angle_max]``)
    rejects the merged-clump / sliver / grid-cross-spanning fits that a side-ratio
    gate alone lets through — precision on 4.bmp went from ~53% to ~95% with no
    loss of real triangles. Paired with the DT-peak split (more of the touching
    flakes become candidates) and the vectorised RANSAC (~2x faster fit).

    Coverage-tuned (2026-07-15 benchmark sweep): the defaults ``min_area=200``,
    ``min_score=0.44``, ``max_residual=4.6`` (were 300 / 0.50 / 3.8) recover smaller
    flakes + slightly looser-but-still-equilateral fits -> +27% good (equilateral)
    triangles across the sample + wafer maps, with accuracy / duplicate-rate / runtime
    essentially unchanged (a Pareto win). Adopted from the merged app's sweep."""
    img_u8, img_d = io.read_gray(img)
    rows, cols = img_d.shape

    substrate_i = substrate_intensity(img_d, grid_thresh)

    cands = segment_triangles(img_d, min_area=min_area, max_area_frac=max_area_frac,
                              grid_thresh=grid_thresh, tophat_radius=tophat_radius,
                              solidity_gate=solidity_gate)

    keep = []   # (vertices, score, area, centroid)
    for c in cands:
        ev = evaluate_triangle_candidate(
            c, img_d, substrate_i, min_score=min_score, max_residual=max_residual,
            side_ratio_max=side_ratio_max, min_fill_ratio=min_fill_ratio,
            min_contrast=min_contrast, angle_min=angle_min, angle_max=angle_max)
        if ev.ok:
            keep.append((ev.vertices, ev.score, ev.area, c.centroid))

    keep = _triangle_nms(keep, iou_nms_thresh)

    if keep:
        result = DetectResult(count=len(keep),
                              vertices=np.stack([k[0] for k in keep], 0),
                              centroids=np.array([k[3] for k in keep], float),
                              areas=np.array([k[2] for k in keep], float))
    else:
        result = DetectResult(0, np.zeros((0, 3, 2)), np.zeros((0, 2)), np.zeros((0,)))

    if visualize:
        from .triangles_v1 import _save_overlay
        _save_overlay(img, img_u8, result, out_path, suffix="_detected_v2")
    return result


def nms_indices(polys, scores, iou_thresh):
    """Indices of ``polys`` surviving IoU non-max suppression, HIGHEST SCORE FIRST.

    The index-returning core of :func:`_triangle_nms`, so a caller carrying richer records than
    the detector's ``(v, score, area, centroid)`` tuples -- :mod:`scan` dedupes ``Target``\\ s
    across tile overlaps -- reuses this suppression rather than reimplementing it.

    ``polys`` must be CONVEX (:func:`_convex_intersection_area` is Sutherland-Hodgman); scan
    passes each target's triangle proxy, never its outline.

    Only pairs that CAN overlap are tested (:func:`_overlap_adjacency`), which is what makes a
    whole-wafer scan tractable -- 129 MP yields thousands of targets and the all-pairs loop is
    quadratic. The pruning is exact, not approximate: it can only skip pairs whose intersection
    is provably empty, so the result is identical to testing every pair.
    """
    if len(polys) == 0:
        return []
    order = np.argsort([float(s) for s in scores])[::-1]
    ordered = [np.asarray(polys[i], float) for i in order]
    areas = [io.polyarea(p[:, 0], p[:, 1]) for p in ordered]
    adj = _overlap_adjacency(ordered)

    kept_flag = [False] * len(ordered)
    for i in range(len(ordered)):
        drop = False
        for j in adj[i]:                 # j < i only; the rest cannot intersect poly i
            if not kept_flag[j]:
                continue
            inter = _convex_intersection_area(ordered[i], ordered[j])
            uni = areas[i] + areas[j] - inter
            if uni > 0 and (inter / uni) > iou_thresh:
                drop = True
                break
        kept_flag[i] = not drop
    return [int(order[i]) for i in range(len(ordered)) if kept_flag[i]]


def _overlap_adjacency(polys):
    """``adj[i]`` = the indices ``j < i`` whose polygon might intersect ``polys[i]``.

    Bounding-circle prune: if two polygons share a point ``p`` then
    ``|c_i - c_j| <= |c_i - p| + |p - c_j| <= r_i + r_j``, so any pair farther apart than
    ``r_i + r_j`` provably has an empty intersection and never needs the clip. Querying at the
    single radius ``2*max(r)`` is a superset of that, so nothing real is skipped.
    """
    n = len(polys)
    adj = [[] for _ in range(n)]
    if n < 2:
        return adj
    cen = np.array([p.mean(0) for p in polys], float)
    rad = np.array([np.hypot(*(p - p.mean(0)).T).max() for p in polys], float)
    r_max = float(rad.max())
    if not np.isfinite(r_max) or r_max <= 0:
        return adj
    try:
        from scipy.spatial import cKDTree
        pairs = cKDTree(cen).query_pairs(r=2.0 * r_max, output_type="ndarray")
    except Exception:                    # noqa: BLE001 - fall back to all-pairs
        for i in range(n):
            adj[i] = list(range(i))
        return adj
    for a, b in pairs:
        lo, hi = (int(a), int(b)) if a < b else (int(b), int(a))
        adj[hi].append(lo)
    return adj


def _triangle_nms(keep, iou_thresh):
    """IoU non-max suppression on triangle polygons (``triangleNMS``)."""
    if not keep:
        return keep
    idx = nms_indices([k[0] for k in keep], [k[1] for k in keep], iou_thresh)
    return [keep[i] for i in idx]


def _convex_intersection_area(A, B):
    """Area of intersection of two convex polygons (Sutherland–Hodgman)."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def inter(p1, p2, a, b):
        x1, y1 = p1; x2, y2 = p2; x3, y3 = a; x4, y4 = b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-18:
            return p2
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    output = [tuple(p) for p in np.asarray(A, float)]
    clip = [tuple(p) for p in np.asarray(B, float)]
    for i in range(len(clip)):
        a = clip[i]; b = clip[(i + 1) % len(clip)]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for p in inp:
            if inside(p, a, b):
                if not inside(s, a, b):
                    output.append(inter(s, p, a, b))
                output.append(p)
            elif inside(s, a, b):
                output.append(inter(s, p, a, b))
            s = p
    if len(output) < 3:
        return 0.0
    out = np.array(output, float)
    return io.polyarea(out[:, 0], out[:, 1])


def _triangle_contrast_ok(img_d, v, substrate_i, min_contrast):
    from skimage.draw import polygon
    H, W = img_d.shape
    x_min = max(0, int(np.floor(v[:, 0].min())))
    x_max = min(W - 1, int(np.ceil(v[:, 0].max())))
    y_min = max(0, int(np.floor(v[:, 1].min())))
    y_max = min(H - 1, int(np.ceil(v[:, 1].max())))
    if x_max <= x_min or y_max <= y_min:
        return False
    crop = img_d[y_min:y_max + 1, x_min:x_max + 1]
    rr, cc = polygon(v[:, 1] - y_min, v[:, 0] - x_min, crop.shape)   # fast raster
    if rr.size < 10:
        return False
    i_in = float(crop[rr, cc].mean())
    return abs(i_in - substrate_i) >= min_contrast


# ===================================================================== pick

def pick_triangle_by_click_v2(img_d, click_xy, *, tolerance_frac=0.35,
                              tol_min=0.02, tol_max=0.15, ring_radii=(80, 200),
                              grid_thresh=0.80, min_area=30, min_score=0.55,
                              max_residual=3.5, angle_min=37.0, angle_max=83.0):
    """Click-targeted region-grow + robust triangle fit
    (``v2_pickTriangleByClick``). Returns a ``3x2`` ``[x,y]`` vertex array or
    ``None``.

    ``angle_min``/``angle_max`` are the same **equilateral gate** the batch
    detector applies (:func:`detect_material_triangles_v2`): every interior angle
    must fall inside the band, which rejects the sliver / merged-clump /
    grid-cross-spanning fits that ``score`` and ``residual`` alone let through —
    a three-line fit over two touching flakes is a *good* fit to the wrong
    object, so fit quality cannot see it. The batch path has had this gate since
    the V2 tuning that took precision 46% -> 65%; the click path never did, and
    on a dense map it accepted merged clumps and handed them to the router as a
    device. Set ``angle_min=0, angle_max=180`` to disable.
    """
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    cx = int(round(click_xy[0]))
    cy = int(round(click_xy[1]))
    if cx < 1 or cx > cols - 2 or cy < 1 or cy > rows - 2:
        return None

    # 1. Click intensity (3x3 median)
    y1 = max(0, cy - 1); y2 = min(rows, cy + 2)
    x1 = max(0, cx - 1); x2 = min(cols, cx + 2)
    i0 = float(np.median(img_d[y1:y2, x1:x2]))

    # 2. Substrate estimate from an annulus
    r_in, r_out = ring_radii
    ya0 = max(0, cy - r_out); ya1 = min(rows, cy + r_out + 1)
    xa0 = max(0, cx - r_out); xa1 = min(cols, cx + r_out + 1)
    xx, yy = np.meshgrid(np.arange(xa0, xa1), np.arange(ya0, ya1))
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (r2 >= r_in ** 2) & (r2 <= r_out ** 2)
    ring_patch = img_d[ya0:ya1, xa0:xa1]
    ring_vals = ring_patch[ring]
    ring_vals = ring_vals[ring_vals < grid_thresh]
    if ring_vals.size < 50:
        i_bg = float(np.mean(img_d[img_d < grid_thresh]))
    else:
        i_bg = io.trimmean(ring_vals, 40)

    # 3. Tolerance from local contrast
    contrast = abs(i0 - i_bg)
    tol = tolerance_frac * contrast
    tol = min(tol_max, max(tol_min, tol))

    # 4. Region grow
    mask = io.flood(img_d, cy, cx, tol)

    # 5. Mask off grid + clean up
    grid_raw = img_d > grid_thresh
    grid_msk = io.box_any(grid_raw, 21)
    mask[grid_msk] = False
    mask = io.area_open(mask, min_area)
    mask = io.fill_holes(mask)
    mask = io.binary_open_disk(mask, 2)

    if not mask[cy, cx]:
        dist, inds = ndi.distance_transform_edt(~mask, return_indices=True)
        if dist[cy, cx] > 30:
            return None
        cy, cx = int(inds[0][cy, cx]), int(inds[1][cy, cx])

    lbl, n = io.label8(mask)
    comp = lbl[cy, cx]
    if comp == 0:
        return None
    comp_mask = lbl == comp
    if not comp_mask.any():
        return None

    # 6. Crop and fit
    rr, cc = np.nonzero(comp_mask)
    r1 = max(0, rr.min() - 2); r2 = min(rows, rr.max() + 3)
    c1 = max(0, cc.min() - 2); c2 = min(cols, cc.max() + 3)
    crop = comp_mask[r1:r2, c1:c2]

    v_local, score, residual = fit_triangle_robust(crop, max_residual=max_residual)
    if v_local is None:
        return None
    if score < min_score or residual > max_residual:
        return None
    # The equilateral gate, same band the batch detector uses. It has to come
    # AFTER the fit and it cannot be folded into score/residual: a merged clump
    # of two touching flakes yields a high-scoring, low-residual fit -- to the
    # wrong object. Shape is what disagrees, not fit quality.
    ang = _interior_angles_deg(v_local)
    if not np.all((ang > angle_min) & (ang < angle_max)):
        return None
    return v_local + np.array([c1, r1], float)
