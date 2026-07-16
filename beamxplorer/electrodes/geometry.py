"""Pure-geometry helpers for electrode routing.

Direct ports of the MATLAB ``private/`` helpers used by Phase A/B routing:

    lineSegmentIntersect.m -> line_segment_intersect
    offsetPolyline.m       -> offset_polyline
    arcChamfer.m           -> arc_chamfer
    padPerpEntry.m         -> pad_perp_entry
    polygonsOverlap.m      -> polygons_overlap

All points are ``[x, y]`` numpy arrays / float pairs. Polygons are ``Nx2``
arrays; the last vertex implicitly connects back to the first.
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------- vertex ordering

def order_ccw(v):
    """Sort planar points counter-clockwise around their centroid.

    Port of ``v2_orderCCW.m`` / the ``orderCCW`` helper in ``pickTriangle.m``.
    """
    v = np.asarray(v, float)
    c = v.mean(0)
    a = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0])
    return v[np.argsort(a)]


# ----------------------------------------------------- line / segment

def line_segment_intersect(p0, d, s1, s2):
    """Intersection of the infinite line ``{p0 + t*d}`` with segment ``s1→s2``.

    Returns the intersection point (``np.ndarray`` shape (2,)) or ``None`` if
    the line is parallel to the segment or the hit falls outside it.
    """
    p0 = np.asarray(p0, float); d = np.asarray(d, float)
    s1 = np.asarray(s1, float); s2 = np.asarray(s2, float)
    r = s2 - s1
    denom = d[0] * r[1] - d[1] * r[0]
    if abs(denom) < 1e-9:
        return None
    diff = s1 - p0
    u = (diff[0] * d[1] - diff[1] * d[0]) / denom
    if u < 0 or u > 1:
        return None
    return s1 + u * r


# ----------------------------------------------------- polyline offset

def offset_polyline(polyline, half_w):
    """Offset a polyline by ±``half_w`` along its local perpendicular → polygon.

    ``half_w`` is a scalar (uniform width) or a per-vertex array (taper).
    Returns an ``Mx2`` polygon, or ``None`` for a degenerate input (matching
    the MATLAB ``poly = []`` early-outs).
    """
    polyline = np.asarray(polyline, float)
    n = polyline.shape[0]
    if n < 2:
        return None
    half = np.asarray(half_w, float)
    if half.ndim == 0:
        half = np.full(n, float(half))

    seg = np.diff(polyline, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    if np.any(seg_len < 1e-9):
        return None

    # Vectorized per-vertex bisector-normal offset (was a Python vertex loop). The two
    # endpoints use their adjacent segment direction; interior vertices use the (normalized)
    # sum of the two adjacent unit directions, falling back to the previous segment when the
    # legs are antiparallel -- identical to the scalar form, fuzz-verified over 40k inputs.
    u = seg / seg_len[:, None]                     # (n-1, 2) unit segment directions
    dvec = np.empty((n, 2))
    dvec[0] = u[0]
    dvec[-1] = u[-1]
    if n > 2:
        bis = u[:-1] + u[1:]                        # interior bisectors (n-2, 2)
        bn = np.hypot(bis[:, 0], bis[:, 1])
        deg = bn < 1e-9
        bisn = bis / np.where(deg, 1.0, bn)[:, None]
        bisn[deg] = u[:-1][deg]                     # antiparallel legs -> previous seg dir
        dvec[1:-1] = bisn
    perp = np.stack([-dvec[:, 1], dvec[:, 0]], axis=1)
    left = polyline + half[:, None] * perp
    right = polyline - half[:, None] * perp
    return np.vstack([left, right[::-1]])


# ----------------------------------------------------- chamfer arc

def arc_chamfer(A, B, in_dir, out_dir, max_bend_deg):
    """Subdivide the corner chamfer A→B so each step turns ≤ ``max_bend_deg``.

    ``A`` lies on the ``in_dir`` leg, ``B`` on the ``out_dir`` leg. Returns a
    list of points (``Mx2`` array) starting at A and ending at B.
    """
    A = np.asarray(A, float); B = np.asarray(B, float)
    in_dir = np.asarray(in_dir, float); out_dir = np.asarray(out_dir, float)

    cos_t = max(-1.0, min(1.0, float(np.dot(in_dir, out_dir))))
    total_turn = np.arccos(cos_t)
    max_rad = max(1e-3, max_bend_deg * np.pi / 180.0)
    n_seg = max(1, int(np.ceil(total_turn / max_rad)))
    if n_seg <= 1:
        return np.vstack([A, B])

    sgn = np.sign(in_dir[0] * out_dir[1] - in_dir[1] * out_dir[0])
    if sgn == 0:
        sgn = 1

    perp_in = np.array([-in_dir[1], in_dir[0]])
    perp_out = np.array([-out_dir[1], out_dir[0]])
    M2 = np.array([[perp_in[0], -perp_out[0]],
                   [perp_in[1], -perp_out[1]]])
    if abs(np.linalg.det(M2)) < 1e-9:
        return np.vstack([A, B])
    uv = np.linalg.solve(M2, (B - A))
    O = A + uv[0] * perp_in
    rho = np.hypot(*(A - O))
    if rho < 1e-6:
        return np.vstack([A, B])

    a0 = np.arctan2(A[1] - O[1], A[0] - O[0])
    a1 = np.arctan2(B[1] - O[1], B[0] - O[0])
    if sgn > 0:
        while a1 < a0 - 1e-9:
            a1 += 2 * np.pi
    else:
        while a1 > a0 + 1e-9:
            a1 -= 2 * np.pi
    d_ang = a1 - a0
    if abs(d_ang) > np.pi + 1e-3:
        return np.vstack([A, B])

    pts = np.zeros((n_seg + 1, 2))
    for i in range(n_seg + 1):
        ang = a0 + (i / n_seg) * d_ang
        pts[i] = O + rho * np.array([np.cos(ang), np.sin(ang)])
    return pts


# ----------------------------------------------------- pad entry

def pad_perp_entry(pad, from_pt, wide_w=1.0):
    """Enter ``pad`` perpendicular to its nearest side, penetrating inward.

    ``pad`` has a ``.bbox == [x, y, w, h]``. Returns ``(land_pt, pad_out_dir)``
    where ``land_pt`` is the (clamped) landing point inside the bbox and
    ``pad_out_dir`` is the outward unit normal of the chosen side.
    """
    from_pt = np.asarray(from_pt, float)
    bb = np.asarray(pad.bbox, float)
    x1, y1 = bb[0], bb[1]
    x2, y2 = x1 + bb[2], y1 + bb[3]

    fx = min(x2, max(x1, from_pt[0]))
    fy = min(y2, max(y1, from_pt[1]))
    candidates = [
        (np.array([0.0, -1.0]), np.array([fx, y1])),
        (np.array([0.0, 1.0]), np.array([fx, y2])),
        (np.array([-1.0, 0.0]), np.array([x1, fy])),
        (np.array([1.0, 0.0]), np.array([x2, fy])),
    ]

    best_d = np.inf
    best = candidates[0]
    for out_dir, pt in candidates:
        d = np.hypot(*(pt - from_pt))
        if d < best_d:
            best_d = d
            best = (out_dir, pt)
    pad_out_dir, side_pt = best

    side_depth = bb[3] if pad_out_dir[1] != 0 else bb[2]
    # Land the lead a solid fraction INTO the pad (robust overlap), not just past the edge -- on a
    # big ~150um pad the old `3*wide_w` cap left the lead end near the boundary (fragile to
    # misalignment). Floor at 3*wide_w so tiny pads still get a real bite; the bbox clamp below
    # keeps it inside.
    penetration = max(3.0 * wide_w, 0.4 * side_depth)
    land_pt = side_pt - penetration * pad_out_dir
    land_pt[0] = min(x2, max(x1, land_pt[0]))
    land_pt[1] = min(y2, max(y1, land_pt[1]))
    return land_pt, pad_out_dir


# ----------------------------------------------------- overlap / clearance

def polygons_overlap(poly_a, poly_b, clearance=0.0) -> bool:
    """True if two closed polygons overlap OR come within ``clearance`` px.

    Cheap checks first: AABB reject (inflated by clearance), edge–edge
    intersection, vertex-in-polygon (containment), then min vertex-to-edge
    distance when ``clearance > 0``.
    """
    if poly_a is None or poly_b is None:
        return False
    poly_a = np.asarray(poly_a, float)
    poly_b = np.asarray(poly_b, float)
    if poly_a.size == 0 or poly_b.size == 0:
        return False

    min_a = poly_a.min(0); max_a = poly_a.max(0)
    min_b = poly_b.min(0); max_b = poly_b.max(0)
    if (max_a[0] + clearance < min_b[0] or max_b[0] + clearance < min_a[0] or
            max_a[1] + clearance < min_b[1] or max_b[1] + clearance < min_a[1]):
        return False

    if _any_segments_intersect(poly_a, poly_b):
        return True

    # Containment: no edges cross, so if either polygon's first vertex is inside the other,
    # one polygon fully encloses the other. A vectorized ray-cast (crossing number) replaces
    # the per-point skimage ``inpolygon`` call (heavy fixed overhead for a single point).
    if (_point_in_poly(poly_a[0], poly_b) or _point_in_poly(poly_b[0], poly_a)):
        return True

    if clearance <= 0:
        return False

    if (_min_vertex_edge_dist(poly_a, poly_b) < clearance or
            _min_vertex_edge_dist(poly_b, poly_a) < clearance):
        return True
    return False


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _on_segment(p, q, r) -> bool:
    return (min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9 and
            min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9)


def _segments_intersect(p1, p2, p3, p4) -> bool:
    d1 = _cross2(p4 - p3, p1 - p3)
    d2 = _cross2(p4 - p3, p2 - p3)
    d3 = _cross2(p2 - p1, p3 - p1)
    d4 = _cross2(p2 - p1, p4 - p1)
    if (((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and
            ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))):
        return True
    tol = 1e-9
    return ((abs(d1) < tol and _on_segment(p3, p4, p1)) or
            (abs(d2) < tol and _on_segment(p3, p4, p2)) or
            (abs(d3) < tol and _on_segment(p1, p2, p3)) or
            (abs(d4) < tol and _on_segment(p1, p2, p4)))


def _any_segments_intersect(poly_a, poly_b, tol=1e-9) -> bool:
    """Vectorized 'does any edge of A cross any edge of B'. Equivalent to the double
    ``_segments_intersect`` loop (proper crossing OR a collinear endpoint lying on the
    other edge), computed over all edge pairs at once with numpy broadcasting -- the same
    result, without the per-edge Python-scalar overhead. Fuzz-verified over 120k cases."""
    A1 = poly_a; A2 = np.concatenate((poly_a[1:], poly_a[:1]), axis=0)   # cheaper than np.roll
    B1 = poly_b; B2 = np.concatenate((poly_b[1:], poly_b[:1]), axis=0)
    rA = A2 - A1                                     # (nA, 2) edge vectors of A
    rB = B2 - B1                                     # (nB, 2) edge vectors of B
    dAB = A1[:, None, :] - B1[None, :, :]            # A1[i] - B1[j]  -> (nA, nB, 2)
    rBb = rB[None, :, :]; rAb = rA[:, None, :]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    d1 = cross(rBb, dAB)                             # cross(B-edge, A1 - B1)
    d2 = cross(rBb, A2[:, None, :] - B1[None, :, :])  # cross(B-edge, A2 - B1)
    d3 = cross(rAb, -dAB)                            # cross(A-edge, B1 - A1)
    d4 = cross(rAb, B2[None, :, :] - A1[:, None, :])  # cross(A-edge, B2 - A1)
    proper = ((((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) &
              (((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0))))
    if proper.any():
        return True

    # Collinear-endpoint touch: only possible where some d is ~0. That is rare (measure-zero for
    # generic float geometry), so skip building the on_seg grids unless a determinant is near 0.
    z1 = np.abs(d1) < tol; z2 = np.abs(d2) < tol; z3 = np.abs(d3) < tol; z4 = np.abs(d4) < tol
    if not (z1.any() or z2.any() or z3.any() or z4.any()):
        return False

    def on_seg(px, qx, py, qy, rx, ry):             # is (rx,ry) within edge (p->q)'s bbox
        return ((rx >= np.minimum(px, qx) - 1e-9) & (rx <= np.maximum(px, qx) + 1e-9) &
                (ry >= np.minimum(py, qy) - 1e-9) & (ry <= np.maximum(py, qy) + 1e-9))

    B1x = B1[:, 0][None, :]; B1y = B1[:, 1][None, :]
    B2x = B2[:, 0][None, :]; B2y = B2[:, 1][None, :]
    A1x = A1[:, 0][:, None]; A1y = A1[:, 1][:, None]
    A2x = A2[:, 0][:, None]; A2y = A2[:, 1][:, None]
    if (z1 & on_seg(B1x, B2x, B1y, B2y, A1x, A1y)).any():
        return True
    if (z2 & on_seg(B1x, B2x, B1y, B2y, A2x, A2y)).any():
        return True
    if (z3 & on_seg(A1x, A2x, A1y, A2y, B1x, B1y)).any():
        return True
    return bool((z4 & on_seg(A1x, A2x, A1y, A2y, B2x, B2y)).any())


def _point_in_poly(p, poly, tol=1e-9) -> bool:
    """Crossing-number (ray-cast) point-in-polygon for a single point ``p=[x,y]`` against a
    closed polygon ``poly`` (Nx2, last vertex implicitly closes to first). Vectorized over the
    edges. Replaces a per-point scikit-image ``points_in_poly`` call in ``polygons_overlap``.
    Matches ``inpolygon`` for interior points; boundary-exact points (measure-zero for routing
    geometry) are already caught by the edge-intersection test upstream."""
    px = float(p[0]); py = float(p[1])
    x = poly[:, 0]; y = poly[:, 1]
    xj = np.concatenate((poly[-1:, 0], poly[:-1, 0]))   # previous vertex x
    yj = np.concatenate((poly[-1:, 1], poly[:-1, 1]))   # previous vertex y
    straddle = (y > py) != (yj > py)                    # edge crosses the horizontal ray at py
    denom = np.where(np.abs(yj - y) < tol, 1.0, yj - y)
    x_int = (xj - x) * (py - y) / denom + x             # edge's x where it crosses ray
    return bool(np.count_nonzero(straddle & (px < x_int)) & 1)


def point_segment_dist(pts, a, b):
    """Distance from each row of ``pts`` (Nx2) to segment a–b. Returns N-vector."""
    pts = np.atleast_2d(np.asarray(pts, float))
    a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b - a
    len2 = ab[0] ** 2 + ab[1] ** 2
    if len2 < 1e-18:
        return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    ap = pts - a
    t = (ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / len2
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * ab
    return np.hypot(pts[:, 0] - closest[:, 0], pts[:, 1] - closest[:, 1])


def _min_vertex_edge_dist(poly_v, poly_e) -> float:
    """Min distance from any vertex of ``poly_v`` to any edge of ``poly_e``. Vectorized over
    all (vertex, edge) pairs at once (was a Python loop over edges); identical to looping
    ``point_segment_dist`` per edge and taking the global min. Fuzz-verified."""
    poly_v = np.asarray(poly_v, float); poly_e = np.asarray(poly_e, float)
    E1 = poly_e; E2 = np.roll(poly_e, -1, axis=0)
    ab = E2 - E1                                     # (nE, 2) edge vectors
    len2 = ab[:, 0] ** 2 + ab[:, 1] ** 2            # (nE,)
    ap = poly_v[:, None, :] - E1[None, :, :]         # (nV, nE, 2)
    dot = ap[..., 0] * ab[None, :, 0] + ap[..., 1] * ab[None, :, 1]
    t = np.clip(dot / np.where(len2 < 1e-18, 1.0, len2)[None, :], 0.0, 1.0)
    t = np.where(len2[None, :] < 1e-18, 0.0, t)      # degenerate edge -> distance to E1
    closest = E1[None, :, :] + t[..., None] * ab[None, :, :]
    d = np.hypot(poly_v[:, None, 0] - closest[..., 0], poly_v[:, None, 1] - closest[..., 1])
    return float(d.min())
