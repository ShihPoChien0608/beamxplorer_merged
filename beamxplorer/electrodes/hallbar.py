"""Hall-bar device geometry: an etch-protect channel shape + electrode contacts.

A Hall bar = a straight channel (length L, width W, **L/W >= 3** for <1% geometric error)
with a **current pair** at the two ENDS (longitudinal) and one or more **transverse pairs**
of narrow side ARMS (voltage probes; arm width << W so they barely perturb the current).
Fabrication is two masks: metal leads, then an etch that REMOVES the 2D material everywhere
except the Hall-bar shape. So this module emits:

- ``protect``: the polygons to KEEP (bar + arms) -> the etch layer (everything else in the
  flake footprint is etched away). Emitted as separate overlapping rectangles; a mask layer
  unions them, so no polygon clipper is needed.
- ``contacts``: metal contact anchors on the material (2 current at the bar ends + 2 per
  transverse pair at the arm tips) with an outward direction -> leads route out to the pads.

Pure numpy geometry (no GUI). Coordinates are ``[col, row]``. Refs: Hall-bar aspect L/W>=3
and narrow-arm rules are standard (Lake Shore Hall handbook; Neumann 2018 AIP Adv 8 095320).
"""
from __future__ import annotations

import numpy as np


def _unit(d):
    d = np.asarray(d, float); n = float(np.hypot(*d))
    return d / n if n > 1e-9 else np.array([1.0, 0.0])


def _rect(center, d, p, len_d, len_p):
    """Rectangle (4 corners, CCW-ish) centred at ``center``, ``len_d`` along unit ``d`` and
    ``len_p`` along unit ``p``."""
    c = np.asarray(center, float); hd = len_d / 2.0; hp = len_p / 2.0
    return np.array([c - hd * d - hp * p, c + hd * d - hp * p,
                     c + hd * d + hp * p, c - hd * d + hp * p])


def _point_in_triangle(pt, v):
    (x, y) = pt
    (x1, y1), (x2, y2), (x3, y3) = np.asarray(v, float)
    d1 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d2 = (x - x3) * (y2 - y3) - (x2 - x3) * (y - y3)
    d3 = (x - x1) * (y3 - y1) - (x3 - x1) * (y - y1)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))


def hall_bar_geometry(center, direction, L, W, *, n_pairs=2, arm_w=None, arm_len=None,
                      arm_span=0.6, arm_spacing=None):
    """Parametric Hall bar. ``center`` + unit ``direction`` place a channel of length ``L``
    (along direction) and width ``W``. ``n_pairs`` transverse arm pairs are spaced along the
    bar; each arm is ``arm_w`` wide (along the channel, default 0.3W) and protrudes
    ``arm_len`` outward (default 0.6W).

    Arm placement: if ``arm_spacing`` (px, centre-to-centre between adjacent transverse
    pairs) is given it is used directly (clamped so the outermost pair stays clear of the
    end current contacts); otherwise the pairs fill the central ``arm_span`` fraction of L.

    The two **current** contacts sit at the bar ENDS and span the FULL channel width (their
    ``width`` == W) -- they inject current across the whole cross-section, matching a real
    Hall bar; the **voltage** contacts are narrow (``width`` == arm_w) at each arm tip.

    Returns a dict: ``bar`` (channel rect), ``arms`` (arm rects), ``protect`` (bar + arms =
    keep-mask polys), ``contacts`` (``{anchor, outDir, kind, width}``; kind 'current' at the
    two ends or 'voltage' at each arm tip), ``arm_us`` (arm axial offsets)."""
    c = np.asarray(center, float); d = _unit(direction); p = np.array([-d[1], d[0]])
    W = float(W)
    arm_w = float(arm_w if arm_w is not None else 0.3 * W)
    arm_len = float(arm_len if arm_len is not None else 0.6 * W)
    hb = L / 2.0; hw = W / 2.0
    bar = _rect(c, d, p, L, W)

    if n_pairs <= 1:
        us = [0.0]
    else:
        # leave room at each end for the full-width current contacts (~0.8W deep)
        usable = max(0.0, L - 1.6 * W)
        max_sp = usable / (n_pairs - 1)
        if arm_spacing is not None:
            sp = min(float(arm_spacing), max_sp)          # honour request, capped to fit
        else:
            sp = (arm_span * L) / (n_pairs - 1)           # legacy: fill central arm_span
        us = [(i - (n_pairs - 1) / 2.0) * sp for i in range(n_pairs)]

    contacts = [{"anchor": c + hb * d, "outDir": d, "kind": "current", "width": W},
                {"anchor": c - hb * d, "outDir": -d, "kind": "current", "width": W}]
    arms = []
    for u in us:
        base = c + u * d
        for s in (1.0, -1.0):
            arm_center = base + s * (hw + arm_len / 2.0) * p
            arms.append(_rect(arm_center, d, p, arm_w, arm_len))
            contacts.append({"anchor": base + s * (hw + arm_len) * p,
                             "outDir": s * p, "kind": "voltage", "width": arm_w})
    return {"bar": bar, "arms": arms, "protect": [bar] + arms, "contacts": contacts,
            "L": float(L), "W": W, "center": c, "dir": d, "n_pairs": int(len(us)),
            "arm_us": [float(u) for u in us]}


def _all_inside(geom, v, margin):
    """True if every protect-poly corner AND arm-tip contact is inside triangle ``v`` by
    ``margin`` (contacts of kind 'current' at the bar ends are allowed on/near the edge --
    they exit to leads). Uses a shrink-toward-centroid margin test."""
    cen = np.asarray(v, float).mean(0)

    def inset(pt):                                  # pull pt margin px toward centroid
        pt = np.asarray(pt, float); dv = cen - pt; n = np.hypot(*dv)
        return pt + (margin / n) * dv if n > 1e-9 else pt

    for poly in geom["protect"]:
        for corner in poly:
            if not _point_in_triangle(inset(corner), v):
                return False
    return True


def fit_hall_bar_in_triangle(v, *, n_pairs=2, aspect=3.0, margin=3.0, min_width=8.0,
                             arm_len_frac=0.6, arm_w_frac=0.3, arm_spacing=None):
    """Inscribe the largest valid Hall bar in triangle ``v`` (3x2). The channel runs along
    the LONGEST edge; the bar+arms must fit inside (arms reach toward the two nearer edges).
    Shrinks length until the whole shape is inside, trying a few perpendicular offsets so
    the arms have room. Returns the ``hall_bar_geometry`` dict, or ``None`` if no channel of
    width >= ``min_width`` fits (the flake is too small/narrow for a usable Hall bar).

    ``aspect`` = L/W (>=3 recommended); ``margin`` px inside the flake. ``arm_spacing`` (px)
    sets the centre-to-centre distance between transverse pairs (clamped to fit the fitted
    bar); ``None`` = fill the central 60% of L."""
    v = np.asarray(v, float); cen = v.mean(0)
    e = [(v[i], v[(i + 1) % 3]) for i in range(3)]
    (a, b) = max(e, key=lambda s: np.hypot(*(s[1] - s[0])))
    d = _unit(b - a); p = np.array([-d[1], d[0]])
    if np.dot(p, cen - (a + b) / 2.0) < 0:          # p points into the triangle
        p = -p
    edge_len = float(np.hypot(*(b - a)))

    for L in edge_len * np.array([0.72, 0.6, 0.5, 0.42, 0.34, 0.28, 0.22, 0.17]):
        W = L / aspect
        if W < min_width:                           # channel too narrow to be usable
            return None
        arm_len = arm_len_frac * W; arm_w = arm_w_frac * W
        # total perpendicular half-extent (bar + arms) -> offset the bar so arms fit both ways
        half_perp = W / 2.0 + arm_len
        for off in (half_perp + margin) * np.array([1.0, 1.3, 0.7, 1.6, 0.4]):
            center = (a + b) / 2.0 + off * p
            g = hall_bar_geometry(center, d, L, W, n_pairs=n_pairs, arm_w=arm_w,
                                  arm_len=arm_len, arm_spacing=arm_spacing)
            if _all_inside(g, v, margin):
                return g
    return None


def _poly_in_mask(poly, mask):
    """True if every pixel of ``poly`` (rasterised) is inside the boolean ``mask`` and the
    poly's bbox is within the image."""
    from skimage.draw import polygon as sk_poly
    H, W = mask.shape
    p = np.asarray(poly, float)
    if p[:, 0].min() < 0 or p[:, 1].min() < 0 or p[:, 0].max() >= W or p[:, 1].max() >= H:
        return False
    rr, cc = sk_poly(p[:, 1], p[:, 0], shape=(H, W))
    return rr.size > 0 and bool(mask[rr, cc].all())


def fit_hall_bar_in_mask(mask, *, n_pairs=2, aspect=3.0, margin=3, min_width=8.0,
                         arm_len_frac=0.6, arm_w_frac=0.3, arm_spacing=None):
    """Inscribe the largest valid Hall bar in an arbitrary boolean region ``mask`` (for
    POLYCRYSTAL / irregular material that isn't a triangle — 2.bmp/6.bmp). The channel
    runs along the region's principal axis (PCA), centred on the pole-of-inaccessibility
    (max distance transform) or the centroid; the whole bar+arms must be inside the mask
    ERODED by ``margin``. Returns ``hall_bar_geometry`` (mask/image coords) or ``None``.
    Coordinates are ``[col,row]``, matching the rest of the tool."""
    from scipy import ndimage as ndi
    mask = np.asarray(mask, bool)
    ys, xs = np.where(mask)
    if xs.size < 64:
        return None
    pts = np.column_stack([xs, ys]).astype(float)
    c0 = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
    d = _unit(vt[0]); p = np.array([-d[1], d[0]])
    dt = ndi.distance_transform_edt(mask)
    py, px = np.unravel_index(int(np.argmax(dt)), dt.shape)
    centers = [np.array([px, py], float), c0]        # pole of inaccessibility, then centroid
    proj = (pts - c0) @ d
    Lmax = float(proj.max() - proj.min())
    mask_in = ndi.binary_erosion(mask, iterations=int(max(1, margin)))
    for L in Lmax * np.array([0.9, 0.78, 0.66, 0.55, 0.45, 0.36, 0.28, 0.22]):
        W = L / aspect
        if W < min_width:
            return None
        arm_len = arm_len_frac * W; arm_w = arm_w_frac * W
        for center in centers:
            g = hall_bar_geometry(center, d, L, W, n_pairs=n_pairs, arm_w=arm_w,
                                  arm_len=arm_len, arm_spacing=arm_spacing)
            if all(_poly_in_mask(poly, mask_in) for poly in g["protect"]):
                return g
    return None
