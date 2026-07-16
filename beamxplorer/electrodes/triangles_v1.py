"""V1 triangle detection — ports of ``pickTriangle.m`` and
``detectMaterialTriangles.m``.

* :func:`pick_triangle` — click-to-detect a single triangular flake (grow-box
  segmentation under the click, then a centroid-angular triangle fit). This is
  the path the interactive ``autodrawElectrodes`` tool uses.
* :func:`detect_material_triangles` — batch detection of well-isolated
  equilateral flakes (the standalone V1 detector).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi

from . import _imageops as io
from .geometry import order_ccw


# ===================================================================== pick

def pick_triangle(img_d, click_xy):
    """Click-to-detect a triangular flake. Returns a ``3x2`` ``[x,y]`` vertex
    array (CCW) or ``None`` if no triangle can be fitted at the click.

    Port of ``pickTriangle.m``: a grow-box search (radii 150…1200 px) segments
    the flake under the click and fits a triangle to its convex hull.
    """
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    cx = int(round(click_xy[0]))
    cy = int(round(click_xy[1]))
    if cx < 0 or cx > cols - 1 or cy < 0 or cy > rows - 1:
        return None

    for win_rad in (150, 300, 500, 800, 1200):
        r1 = max(0, cy - win_rad); r2 = min(rows, cy + win_rad + 1)
        c1 = max(0, cx - win_rad); c2 = min(cols, cx + win_rad + 1)
        crop = img_d[r1:r2, c1:c2]

        seg = _segment_flake_local(crop)

        lx = cx - c1
        ly = cy - r1

        # Snap the click to the nearest foreground pixel if it missed.
        if not seg[ly, lx]:
            dist, inds = ndi.distance_transform_edt(~seg, return_indices=True)
            if dist[ly, lx] > 30:
                continue
            ly, lx = int(inds[0][ly, lx]), int(inds[1][ly, lx])

        lbl, n = io.label8(seg)
        comp = lbl[ly, lx]
        if comp == 0:
            continue
        comp_mask = lbl == comp

        touches_edge = (comp_mask[0, :].any() or comp_mask[-1, :].any() or
                        comp_mask[:, 0].any() or comp_mask[:, -1].any())
        if touches_edge and win_rad < 1200:
            continue

        rr, cc = np.nonzero(comp_mask)
        if rr.size < 30:
            continue
        pts = np.column_stack([cc, rr]).astype(float)   # [x, y]
        hull = io.convex_hull_xy(pts)
        centroid = pts.mean(0)

        v_local = _fit_triangle_to_hull(hull, centroid)
        if v_local is None:
            continue

        t_area = io.polyarea(v_local[:, 0], v_local[:, 1])
        h_area = io.polyarea(hull[:, 0], hull[:, 1])
        if t_area < 0.55 * h_area:
            continue

        return v_local + np.array([c1, r1], float)
    return None


def _segment_flake_local(img):
    """Dark-flake segmentation within a crop (``segmentFlakeLocal``)."""
    grid_raw = img > 0.80
    grid_msk = io.box_any(grid_raw, 21)

    p5 = io.prctile(img, 5)
    p95 = io.prctile(img, 95)
    cut = p5 + 0.30 * (p95 - p5)
    mask = img < cut
    mask[grid_msk] = False

    mask = io.area_open(mask, 50)
    mask = io.fill_holes(mask)
    mask = io.binary_open_disk(mask, 2)
    return mask


def _fit_triangle_to_hull(hull, centroid):
    """Pick the 3 hull points furthest from centroid with ~120° separation."""
    hull = np.asarray(hull, float)
    n = hull.shape[0]
    if n < 3:
        return None

    dx = hull[:, 0] - centroid[0]
    dy = hull[:, 1] - centroid[1]
    dists = np.hypot(dx, dy)
    angles = np.arctan2(dy, dx)

    top_idx = np.argsort(dists)[::-1]
    n_cand = min(n, 15)
    c_idx = top_idx[:n_cand]
    c_pts = hull[c_idx]
    c_angs = angles[c_idx]

    best = _best_triple(c_pts, c_angs)
    if best is None:
        return None
    return order_ccw(best)


def _best_triple(pts, angles):
    """From candidate points, the triple whose angular gaps are closest to
    120°-120°-120°."""
    n = min(pts.shape[0], 15)
    pts = pts[:n]
    angles = angles[:n]
    ideal = 2 * np.pi / 3
    best_score = np.inf
    best_idx = None
    for a in range(n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                ang = np.sort([angles[a], angles[b], angles[c]])
                gaps = np.array([ang[1] - ang[0], ang[2] - ang[1],
                                 2 * np.pi - (ang[2] - ang[0])])
                score = float(np.sum((gaps - ideal) ** 2))
                if score < best_score:
                    best_score = score
                    best_idx = (a, b, c)
    if best_idx is None:
        return None
    return pts[list(best_idx)]


# ================================================================== detect

@dataclass
class DetectResult:
    """Batch detection result (mirrors the MATLAB struct fields)."""
    count: int
    vertices: np.ndarray     # [N, 3, 2]
    centroids: np.ndarray    # [N, 2]
    areas: np.ndarray        # [N]


def detect_material_triangles(img, *, visualize: bool = False, out_path=None,
                              min_area: float = 300, max_area_frac: float = 0.025,
                              solidity_min: float = 0.84, circ_min: float = 0.45,
                              circ_max: float = 0.75, side_ratio_max: float = 1.8,
                              tophat_radius: float = 250, grid_thresh: float = 0.80):
    """Batch-detect well-isolated equilateral triangular flakes (V1).

    Port of ``detectMaterialTriangles.m``. ``img`` may be a path or array.
    When ``visualize`` is set an annotated PNG is written (``out_path`` or, for
    a path input, ``<name>_detected.png`` beside the source).
    """
    img_u8, img_d = io.read_gray(img)
    rows, cols = img_d.shape

    # --- 2. Mask bright grid bars ---
    raw_mask = img_d > grid_thresh
    grid_mask = io.box_any(raw_mask, 41)

    # --- 3. Background correction (downscale -> disk dilate -> upscale) ---
    dsf = 8
    img_small = io.imresize_scale(img_d, 1.0 / dsf)
    se_rad = max(3, int(round(tophat_radius / dsf)))
    bg_small = io.grey_dilate_disk(img_small, se_rad)
    bg = io.imresize(bg_small, (rows, cols))
    img_bh = np.maximum(0.0, bg - img_d)

    # --- 4. CLAHE on a half-res image ---
    img_half = io.imresize_scale(img_bh, 0.5)
    n_tiles = np.maximum([2, 2], np.round(np.array(img_half.shape) / 100)).astype(int)
    img_half = io.adapthisteq(img_half, n_tiles=tuple(n_tiles), clip_limit=0.02)
    img_clahe = io.imresize(img_half, (rows, cols))

    # --- 5. Adaptive threshold ---
    mask = io.adaptive_binarize_bright(img_clahe, sensitivity=0.50)
    mask[grid_mask] = False

    # --- 6. Morphological cleanup ---
    mask = io.area_open(mask, 8)
    mask = io.fill_small_holes(mask, 8)

    # --- 7-8. Components + filters ---
    max_area = max_area_frac * rows * cols
    verts = []
    cents = []
    areas = []
    for p in io.regionprops8(mask):
        a = p.area
        if a < min_area or a > max_area:
            continue
        per = p.perimeter
        if per < 1:
            continue
        circ = 4 * np.pi * a / per ** 2
        if circ < circ_min or circ > circ_max:
            continue
        if p.solidity < solidity_min:
            continue

        coords = p.coords                      # (row, col)
        pts = np.column_stack([coords[:, 1], coords[:, 0]]).astype(float)
        hull = io.convex_hull_xy(pts)
        cen_row, cen_col = p.centroid
        v = _extract_vertices(hull, np.array([cen_col, cen_row], float))
        if v is None:
            continue
        if not _is_equilateral_like(v, side_ratio_max):
            continue

        verts.append(v)
        cents.append([cen_col, cen_row])
        areas.append(float(a))

    if verts:
        result = DetectResult(count=len(verts),
                              vertices=np.stack(verts, 0),
                              centroids=np.array(cents, float),
                              areas=np.array(areas, float))
    else:
        result = DetectResult(0, np.zeros((0, 3, 2)), np.zeros((0, 2)),
                              np.zeros((0,)))

    if visualize:
        _save_overlay(img, img_u8, result, out_path, suffix="_detected")
    return result


def _extract_vertices(hull, centroid):
    """3-vertex extraction by the centroid-angular method (``extractVertices``)."""
    hull = np.asarray(hull, float)
    n = hull.shape[0]
    if n < 3:
        return None

    dx = hull[:, 0] - centroid[0]
    dy = hull[:, 1] - centroid[1]
    dists = np.hypot(dx, dy)
    angles = np.arctan2(dy, dx)

    order = np.argsort(angles)
    sorted_angles = angles[order]
    sorted_dists = dists[order]
    sorted_hull = hull[order]

    # Circular smoothing of the distance profile.
    w = max(1, int(round(n * 0.06)))
    d_ext = np.concatenate([sorted_dists[-w:], sorted_dists, sorted_dists[:w]])
    sm = io.movmean(d_ext, 2 * w + 1)
    sm = sm[w:len(sm) - w]

    local_max = np.zeros(n, bool)
    for k in range(n):
        prev = (k - 1) % n
        nxt = (k + 1) % n
        local_max[k] = sm[k] >= sm[prev] and sm[k] >= sm[nxt]
    cand_idx = np.nonzero(local_max)[0]

    if cand_idx.size < 3:
        top_idx = np.argsort(dists)[::-1][:min(9, n)]
        c_angles = angles[top_idx]
        c_pts = hull[top_idx]
    else:
        c_angles = sorted_angles[cand_idx]
        c_pts = sorted_hull[cand_idx]

    best = _best_triple_angular(c_pts, c_angles)
    return best


def _best_triple_angular(pts, angles):
    """``bestTriple``: triple with angular spacing closest to 120° (no CCW reorder)."""
    n = min(pts.shape[0], 15)
    if n < 3:
        return None
    pts = pts[:n]
    angles = angles[:n]
    ideal = 2 * np.pi / 3
    best_score = np.inf
    best_idx = None
    for a in range(n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                angs = np.sort([angles[a], angles[b], angles[c]])
                gaps = np.array([angs[1] - angs[0], angs[2] - angs[1],
                                 2 * np.pi - (angs[2] - angs[0])])
                score = float(np.sum((gaps - ideal) ** 2))
                if score < best_score:
                    best_score = score
                    best_idx = (a, b, c)
    if best_idx is None:
        return None
    return pts[list(best_idx)]


def _is_equilateral_like(v, max_ratio):
    d1 = np.hypot(*(v[0] - v[1]))
    d2 = np.hypot(*(v[1] - v[2]))
    d3 = np.hypot(*(v[2] - v[0]))
    sides = np.sort([d1, d2, d3])
    return sides[0] > 5 and (sides[2] / sides[0]) < max_ratio


def _save_overlay(orig, img_u8, result, out_path, suffix):
    from pathlib import Path
    from ._overlay import render_triangles_overlay, save_rgb
    rgb = render_triangles_overlay(img_u8, list(result.vertices))
    if out_path is None:
        if isinstance(orig, (str, Path)):
            p = Path(orig)
            out_path = str(p.with_name(p.stem + suffix + ".png"))
        else:
            out_path = suffix.lstrip("_") + ".png"
    save_rgb(rgb, out_path)
    print(f"Annotated image saved: {out_path}")
    return out_path
