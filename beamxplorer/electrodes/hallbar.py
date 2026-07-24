"""Etched-device geometry: an etch-protect channel shape + electrode contacts.

A Hall bar = a straight channel (length L, width W, **L/W >= 3** for <1% geometric error)
with a **current pair** at the two ENDS (longitudinal) and one or more **transverse pairs**
of narrow side ARMS (voltage probes; arm width << W so they barely perturb the current).
Fabrication is two masks: metal leads, then an etch that REMOVES the 2D material everywhere
except the device shape. So every shape here emits the same two things:

- ``protect``: the polygons to KEEP -> the etch layer (everything else in the flake footprint
  is etched away). Emitted as separate overlapping rectangles; a mask layer unions them, so no
  polygon clipper is needed.
- ``contacts``: metal contact anchors on the material, each ``{anchor, outDir, kind, width}``
  (+ optional ``poly`` = the contact metal drawn verbatim, for shapes a straight stub can't
  express) -> leads route out to the pads.

Shapes (all fit inside a triangular flake; ``generate.ETCH_SHAPES`` is the registry that
picks one):

===========  ===================================================================
Hall bar     :func:`fit_hall_bar_in_triangle` -- bar + transverse voltage arms.
rectangle    :func:`fit_rect_bar_in_triangle` -- plain bar, 2 end contacts.
cross        :func:`fit_cross_in_triangle` -- van der Pauw / Greek cross, 4 arms.
ribbon       :func:`fit_ribbon_in_triangle` -- rectangle bar with a narrow neck.
Corbino      :func:`fit_corbino_in_triangle` -- annular channel (see its note on
             the radial slot -- a true closed annulus is not single-layer fabricable).
===========  ===================================================================

Pure numpy geometry (no GUI). Coordinates are ``[col, row]``. Refs: Hall-bar aspect L/W>=3
and narrow-arm rules are standard (Lake Shore Hall handbook; Neumann 2018 AIP Adv 8 095320);
van der Pauw cross arms should be long vs. wide so the contacts sit off the active square.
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


def _inside_by(pt, v, margin):
    """True if ``pt`` lies inside CONVEX polygon ``v`` (3x2 triangle, or any convex N-gon)
    AND is at least ``margin`` px from every edge. Convexity makes this exact: the point must
    be on the inward side of every edge by at least ``margin``. The proxy is always a convex
    hull, so this holds -- do NOT pass a concave polygon, for which a per-edge half-plane test
    is wrong."""
    pt = np.asarray(pt, float); v = np.asarray(v, float); cen = v.mean(0); n_v = len(v)
    for i in range(n_v):
        a = v[i]; d = v[(i + 1) % n_v] - a
        n = np.array([-d[1], d[0]], float); ln = float(np.hypot(*n))
        if ln < 1e-9:
            continue                                 # degenerate/duplicate vertex -> skip edge
        n /= ln
        if np.dot(n, cen - a) < 0:
            n = -n                                  # inward normal
        if float(np.dot(n, pt - a)) < margin:
            return False
    return True


def _all_inside(geom, v, margin):
    """True if every protect-poly corner sits inside triangle ``v`` by at least ``margin`` px.

    Uses the exact per-edge distance test (:func:`_inside_by`). The previous shrink-toward-
    centroid test PULLED each corner ``margin`` px toward the centroid before testing, which
    let a shape protruding by less than ``margin`` pass as 'inside' -- on a small flake it
    accepted crosses/bars hanging clean out of the triangle."""
    for poly in geom["protect"]:
        for corner in poly:
            if not _inside_by(corner, v, margin):
                return False
    return True


def fit_hall_bar_in_triangle(v, *, n_pairs=2, aspect=3.0, margin=3.0, min_width=8.0,
                             arm_len_frac=0.6, arm_w_frac=0.3, arm_spacing=None,
                             width=None, length=None, arm_len=None, arm_w=None):
    """Inscribe the largest valid Hall bar in triangle ``v`` (3x2). The channel runs along
    the LONGEST edge; the bar+arms must fit inside (arms reach toward the two nearer edges).
    Shrinks length until the whole shape is inside, trying a few perpendicular offsets so
    the arms have room. Returns the ``hall_bar_geometry`` dict, or ``None`` if no channel of
    width >= ``min_width`` fits (the flake is too small/narrow for a usable Hall bar).

    ``aspect`` = L/W (>=3 recommended); ``margin`` px inside the flake. ``arm_spacing`` (px)
    sets the centre-to-centre distance between transverse pairs (clamped to fit the fitted
    bar); ``None`` = fill the central 60% of L.

    ``width`` / ``length`` (px) pin the CHANNEL, on the same rule as
    :func:`fit_rect_bar_in_triangle`: pinning both means an exact bar -- placed if it fits and
    ``None`` returned if it does not, because quietly shrinking a bar asked for by size means
    measuring a different device. Pinning one derives the other from ``aspect``; leaving both
    ``None`` is the historical behaviour (sweep down from the longest edge), unchanged.
    ``arm_len`` / ``arm_w`` (px) likewise pin the transverse voltage arms, which otherwise
    follow ``arm_len_frac`` / ``arm_w_frac`` of the fitted W."""
    v = np.asarray(v, float)
    a, b, d, p = _long_edge(v)                       # longest edge; p points inward (N-gon ok)
    edge_len = float(np.hypot(*(b - a)))

    shrink = (0.72, 0.6, 0.5, 0.42, 0.34, 0.28, 0.22, 0.17)
    if width is not None and length is not None:
        cands = [(float(length), float(width))]           # exact bar: fits or fails
    elif width is not None:
        cands = [(edge_len * f, float(width)) for f in shrink]
    elif length is not None:
        cands = [(float(length), float(length) / aspect * f) for f in (1.0, 0.85, 0.7, 0.55)]
    else:                                                 # historical sweep, unchanged
        cands = [(edge_len * f, edge_len * f / aspect) for f in shrink]

    for (L, W) in cands:
        if L <= 0 or W < min_width:                 # channel too narrow to be usable
            continue
        al = float(arm_len) if arm_len is not None else arm_len_frac * W
        aw = float(arm_w) if arm_w is not None else arm_w_frac * W
        # total perpendicular half-extent (bar + arms) -> offset the bar so arms fit both ways
        half_perp = W / 2.0 + al
        for off in (half_perp + margin) * np.array([1.0, 1.3, 0.7, 1.6, 0.4]):
            center = (a + b) / 2.0 + off * p
            g = hall_bar_geometry(center, d, L, W, n_pairs=n_pairs, arm_w=aw,
                                  arm_len=al, arm_spacing=arm_spacing)
            if _all_inside(g, v, margin):
                return g
    return None


def _incentre(v):
    """Incentre of triangle ``v`` = the centre of the largest inscribed circle. The natural
    anchor for a centred shape (cross / Corbino), unlike the centroid it maximises the
    clearance to all three edges at once."""
    v = np.asarray(v, float)
    a = float(np.hypot(*(v[2] - v[1])))          # side opposite vertex 0
    b = float(np.hypot(*(v[0] - v[2])))
    c = float(np.hypot(*(v[1] - v[0])))
    s = a + b + c
    return (a * v[0] + b * v[1] + c * v[2]) / s if s > 1e-9 else v.mean(0)


def _inradius(v):
    """Radius of the largest circle inscribed in triangle ``v`` (area / semi-perimeter)."""
    v = np.asarray(v, float)
    a = float(np.hypot(*(v[2] - v[1]))); b = float(np.hypot(*(v[0] - v[2])))
    c = float(np.hypot(*(v[1] - v[0]))); s = 0.5 * (a + b + c)
    e1 = v[1] - v[0]; e2 = v[2] - v[0]
    area = abs(0.5 * float(e1[0] * e2[1] - e1[1] * e2[0]))   # 2-D cross (np.cross is 3-D only)
    return area / s if s > 1e-9 else 0.0


def _simplify_convex(hull, max_verts):
    """Drop the least-significant corners of a CONVEX polygon until <= ``max_verts`` remain.
    Each removal replaces a corner by the chord across it, so the result stays convex and is a
    SUBSET of the input -- it never claims material the hull did not."""
    h = [np.asarray(p, float) for p in np.asarray(hull, float)]
    while len(h) > max_verts:
        n = len(h)

        def _corner_area(i):
            a = h[(i - 1) % n]; b = h[i]; c = h[(i + 1) % n]
            return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))

        h.pop(min(range(n), key=_corner_area))
    return np.array(h, float)


def convex_proxy(pts, *, max_verts=8):
    """The flake's convex extent as an ``Nx2`` [x,y] CCW polygon of at most ``max_verts``
    vertices -- the etch proxy for a NON-triangular flake, so a bar shape inscribes inside the
    real convex span instead of its enclosing triangle. ``pts`` is any point set (a traced
    outline, a hull, a mask's coords). ``None`` if fewer than 3 usable points.

    A convex hull can only OVERSHOOT a concave flake, never a convex one; the on-material guard
    in ``generate._gen_etched`` backstops the concave case, so the two are used together."""
    from . import _imageops as _io
    pts = np.asarray(pts, float)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return None
    hull = np.asarray(_io.convex_hull_xy(pts), float)
    if len(hull) < 3:
        return None
    return _simplify_convex(hull, max_verts)


def _long_edge(v):
    """``(a, b, d, p)`` for the LONGEST edge of ``v`` (triangle or any convex N-gon): its two
    ends, its unit direction ``d`` and the unit normal ``p`` pointing INTO the polygon. Shapes
    align to this edge -- it is the widest straight span the flake offers, so the biggest
    device fits along it."""
    v = np.asarray(v, float); cen = v.mean(0); n = len(v)
    (a, b) = max(((v[i], v[(i + 1) % n]) for i in range(n)),
                 key=lambda s: np.hypot(*(s[1] - s[0])))
    d = _unit(b - a); p = np.array([-d[1], d[0]])
    if np.dot(p, cen - (a + b) / 2.0) < 0:
        p = -p
    return a, b, d, p


# ------------------------------------------------------------------ rectangle bar

def rect_bar_geometry(center, direction, L, W, *, n_terminals=2, tap_w=None,
                      tap_gap=None, tap_side=1.0):
    """Rectangular channel: a bar of length ``L`` along unit ``direction`` and width ``W``, with
    ONE current contact at each end spanning the full channel width. This is the Hall bar
    without the transverse voltage arms -- the simplest way to force a UNIFORM channel width
    (and hence a defined L/W) out of a ragged flake.

    ``n_terminals`` >= 3 adds ``n_terminals - 2`` narrow VOLTAGE taps evenly spaced along ONE
    long edge (the ``+tap_side`` side, into the flake by default) -- a linear multi-probe bar
    for 4-/6-probe longitudinal resistance. The Hall bar covers the transverse (opposite-pair)
    case; this is the same-side case. ``tap_w`` is each tap's width along the bar (default
    ``0.25 W``); ``tap_gap`` sets the EDGE-to-edge gap between adjacent taps, so the centre
    pitch is ``tap_w + tap_gap`` -- the same ``W + G`` spacing rule the N-term FET uses --
    while ``None`` fills the central 60% of the bar. The tap span is capped to keep the
    outermost taps clear of the full-width end contacts.

    ``n_terminals == 2`` (the default) reproduces the plain 2-terminal bar exactly -- the taps
    are the only addition, and they are never part of ``protect``, so a bar that fitted before
    fits identically now.

    Returns the standard shape dict (``protect`` = the bar to keep, ``contacts`` = the end
    terminals then the taps)."""
    c = np.asarray(center, float); d = _unit(direction); p = np.array([-d[1], d[0]])
    L = float(L); W = float(W)
    bar = _rect(c, d, p, L, W)
    contacts = [{"anchor": c + (L / 2.0) * d, "outDir": d, "kind": "current", "width": W},
                {"anchor": c - (L / 2.0) * d, "outDir": -d, "kind": "current", "width": W}]
    m = max(0, int(round(n_terminals)) - 2)             # voltage taps to add
    if m > 0:
        tw = float(tap_w) if tap_w and tap_w > 0 else max(2.0, 0.25 * W)
        s = 1.0 if tap_side >= 0 else -1.0
        edge = c + s * (W / 2.0) * p                     # the chosen long edge line
        if m == 1:
            us = [0.0]                                   # a lone tap sits at mid-bar
        else:
            usable = max(0.0, L - 1.6 * W)               # leave room for the end contacts
            max_sp = usable / (m - 1)
            if tap_gap is not None and tap_gap > 0:
                sp = min(tw + float(tap_gap), max_sp)    # pitch = tap_w + gap (fetn-like)
            else:
                sp = min(0.6 * L / (m - 1), max_sp)      # fill the central 60%
            us = [(i - (m - 1) / 2.0) * sp for i in range(m)]
        for u in us:
            contacts.append({"anchor": edge + u * d, "outDir": s * p,
                             "kind": "voltage", "width": tw})
    return {"bar": bar, "protect": [bar], "contacts": contacts, "L": L, "W": W,
            "center": c, "dir": d, "n_terminals": 2 + m}


def fit_rect_bar_in_triangle(v, *, width=None, length=None, aspect=3.0, margin=3.0,
                             min_width=8.0, n_terminals=2, tap_w=None, tap_gap=None):
    """Inscribe a rectangular bar in triangle ``v`` (3x2), along its LONGEST edge.

    ``width`` / ``length`` (px) pin those dimensions; whichever is left ``None`` is derived
    (from ``aspect`` = L/W) or swept for the largest that fits. Pinning BOTH means an exact
    bar: it is placed if it fits anywhere along the edge and ``None`` is returned if it does
    not -- an honest failure beats silently shrinking a bar the user asked for by size.
    ``margin`` px is kept inside the flake.

    ``n_terminals`` / ``tap_w`` / ``tap_gap`` are passed straight to
    :func:`rect_bar_geometry` to add edge voltage taps. They do NOT change which bar fits:
    the taps are not part of ``protect``, so the fit is decided by the bar alone and a bar
    that fitted as 2-terminal fits identically at any N. Returns a
    :func:`rect_bar_geometry` dict or None."""
    v = np.asarray(v, float)
    a, b, d, p = _long_edge(v)
    edge_len = float(np.hypot(*(b - a)))
    shrink = (0.9, 0.78, 0.66, 0.55, 0.45, 0.36, 0.28, 0.22)
    if width is not None and length is not None:
        cands = [(float(length), float(width))]           # exact bar: fits or fails
    elif width is not None:
        cands = [(edge_len * f, float(width)) for f in shrink]
    elif length is not None:
        cands = [(float(length), float(length) / aspect * f) for f in (1.0, 0.85, 0.7, 0.55)]
    else:
        cands = [(edge_len * f, edge_len * f / aspect) for f in shrink]
    for (L, W) in cands:
        if L <= 0 or W < min_width:
            continue
        for off in (W / 2.0 + margin) * np.array([1.0, 1.35, 0.75, 1.7, 2.1, 0.5]):
            g = rect_bar_geometry((a + b) / 2.0 + off * p, d, L, W,
                                  n_terminals=n_terminals, tap_w=tap_w, tap_gap=tap_gap)
            if _all_inside(g, v, margin):
                return g
    return None


# ------------------------------------------------------- van der Pauw / Greek cross

def cross_geometry(center, direction, arm_len, arm_w):
    """Greek cross (van der Pauw): two ``arm_len`` x ``arm_w`` bars crossed at 90 deg, with a
    contact at each of the 4 arm TIPS. Sheet resistance + Hall are measured by cycling
    current/voltage around the 4 terminals; the active area is the central square, and the
    contacts sit out at the arm tips so their size/placement error barely perturbs it (the
    reason a cross beats bare corner contacts on a square).

    ``direction`` orients the first bar; the second is perpendicular to it."""
    c = np.asarray(center, float); d = _unit(direction); p = np.array([-d[1], d[0]])
    arm_len = float(arm_len); arm_w = float(arm_w)
    bar_d = _rect(c, d, p, arm_len, arm_w)            # along d
    bar_p = _rect(c, d, p, arm_w, arm_len)            # across d
    contacts = [{"anchor": c + s * (arm_len / 2.0) * u, "outDir": s * u,
                 "kind": "vdp", "width": arm_w}
                for (u, s) in ((d, 1.0), (d, -1.0), (p, 1.0), (p, -1.0))]
    return {"protect": [bar_d, bar_p], "contacts": contacts, "center": c, "dir": d,
            "arm_len": arm_len, "arm_w": arm_w}


def fit_cross_in_triangle(v, *, arm_len=None, arm_w=None, arm_w_frac=0.34, margin=3.0,
                          min_width=6.0):
    """Inscribe a van der Pauw / Greek cross in triangle ``v``, centred on the INCENTRE (the
    point furthest from all three edges -- a cross needs room in 4 directions, so unlike the
    bar shapes it cannot hug an edge). Oriented along the longest edge.

    ``arm_len`` / ``arm_w`` (px) pin the geometry; otherwise the arm span is swept down from
    ~2x the inradius and ``arm_w`` follows ``arm_w_frac``. Returns a :func:`cross_geometry`
    dict or None if no cross of arm width >= ``min_width`` fits."""
    v = np.asarray(v, float)
    _, _, d, _ = _long_edge(v)
    centers = [_incentre(v), v.mean(0)]
    r = _inradius(v)
    lens = [float(arm_len)] if arm_len is not None else \
           [2.0 * r * f for f in (1.25, 1.1, 0.95, 0.8, 0.66, 0.52, 0.4, 0.3)]
    for L in lens:
        w = float(arm_w) if arm_w is not None else max(min_width, arm_w_frac * L)
        if L <= w or w < min_width:
            continue
        for c0 in centers:
            g = cross_geometry(c0, d, L, w)
            if _all_inside(g, v, margin):
                return g
    return None


# ------------------------------------------------------ nanoribbon / constriction

def ribbon_geometry(center, direction, L, W, neck_w, neck_len):
    """Nanoribbon / constriction: a rectangle bar (``L`` x ``W``) pinched to ``neck_w`` over
    its central ``neck_len`` -- the current is forced through the narrow neck (a quantum point
    contact / ballistic constriction), while the wide ends keep the contact resistance low.

    ``protect`` is emitted as 3 overlapping rects (left shoulder, neck, right shoulder); the
    mask layer unions them, so no polygon clipper is needed. Contacts are at the two ends."""
    c = np.asarray(center, float); d = _unit(direction); p = np.array([-d[1], d[0]])
    L = float(L); W = float(W); neck_w = float(neck_w); neck_len = float(neck_len)
    neck_len = min(neck_len, L)                       # a neck cannot exceed the bar
    seg = (L - neck_len) / 2.0
    protect = [_rect(c, d, p, neck_len, neck_w)]
    if seg > 1e-6:                                    # shoulders (absent if the neck is all of L)
        protect += [_rect(c - (neck_len / 2.0 + seg / 2.0) * d, d, p, seg, W),
                    _rect(c + (neck_len / 2.0 + seg / 2.0) * d, d, p, seg, W)]
    contacts = [{"anchor": c + (L / 2.0) * d, "outDir": d, "kind": "current", "width": W},
                {"anchor": c - (L / 2.0) * d, "outDir": -d, "kind": "current", "width": W}]
    return {"protect": protect, "contacts": contacts, "L": L, "W": W, "neck_w": neck_w,
            "neck_len": neck_len, "center": c, "dir": d}


def fit_ribbon_in_triangle(v, *, width=None, length=None, neck_w=None, neck_len=None,
                           neck_w_frac=0.3, neck_len_frac=0.25, aspect=3.0, margin=3.0,
                           min_width=8.0, min_neck=2.0):
    """Inscribe a nanoribbon in triangle ``v``: fit the enclosing rectangle bar (same rules as
    :func:`fit_rect_bar_in_triangle`), then pinch its centre. The ribbon is a SUBSET of that
    bar, so if the bar fits the ribbon fits -- no second containment sweep is needed.

    ``neck_w`` / ``neck_len`` (px) pin the constriction; otherwise they follow ``neck_w_frac``
    (of W) and ``neck_len_frac`` (of L). Returns a :func:`ribbon_geometry` dict or None."""
    g = fit_rect_bar_in_triangle(v, width=width, length=length, aspect=aspect,
                                 margin=margin, min_width=min_width)
    if g is None:
        return None
    L = g["L"]; W = g["W"]
    nw = float(neck_w) if neck_w is not None else neck_w_frac * W
    nl = float(neck_len) if neck_len is not None else neck_len_frac * L
    if nw < min_neck or nw >= W:                      # neck must be narrower than the bar,
        return None                                   # else it is just a rectangle bar
    return ribbon_geometry(g["center"], g["dir"], L, W, nw, nl)


# ----------------------------------------------------------------- Corbino disc

def corbino_geometry(center, r_in, r_out, *, escape_dir=(1.0, 0.0), slot_deg=26.0,
                     band_frac=0.22, n_seg=72):
    """Corbino-style annular channel: material is kept only between radius ``r_in`` and
    ``r_out``, with a disc contact inside and a ring contact outside, so current flows
    RADIALLY -- there is no path along a sample edge (the point of the geometry).

    **The slot.** A textbook Corbino is a closed annulus, and its inner contact can only reach
    a bond pad by a lead that flies OVER the annulus on a second metal layer. This tool draws a
    single metal layer, so a closed annulus is not fabricable here: the inner lead would land
    on the annulus and short the device out. Instead a radial SLOT of ``slot_deg`` is etched
    through the ring at ``escape_dir`` and the inner lead escapes through it over bare
    substrate. That makes the keep region a "C" -- one simple concave polygon, so it also needs
    no hole encoding (the mask is exposure MINUS keep, which cannot express a hole). The cost
    is that the current path is no longer perfectly radial near the slot; keep ``slot_deg``
    small. ``band_frac`` sets the ring-contact band width as a fraction of ``r_out``.

    Contacts carry an explicit ``poly`` (a disc / an arc band) because neither is expressible
    as the straight stub the other shapes use."""
    c = np.asarray(center, float); r_in = float(r_in); r_out = float(r_out)
    ed = _unit(escape_dir)
    a_esc = float(np.arctan2(ed[1], ed[0]))
    half = np.radians(float(slot_deg)) / 2.0
    ts = np.linspace(a_esc + half, a_esc + 2.0 * np.pi - half, max(12, int(n_seg)))

    def arc(radius, angles):
        return np.column_stack([c[0] + radius * np.cos(angles), c[1] + radius * np.sin(angles)])

    ring = np.vstack([arc(r_out, ts), arc(r_in, ts[::-1])])       # the slotted annulus ("C")
    band = float(band_frac) * r_out
    outer_metal = np.vstack([arc(r_out + 0.5 * band, ts), arc(r_out - 0.4 * band, ts[::-1])])
    inner_metal = arc(r_in + 0.25 * (r_out - r_in), np.linspace(0, 2 * np.pi, 48))
    contacts = [
        # inner disc: overlaps the C's inner rim, lead escapes radially through the slot
        {"anchor": c + r_in * ed, "outDir": ed, "kind": "inner", "width": 2.0 * r_in,
         "poly": inner_metal},
        # outer ring: opposite the slot, lead exits over bare substrate (no material outside)
        {"anchor": c - (r_out + 0.5 * band) * ed, "outDir": -ed, "kind": "outer",
         "width": band, "poly": outer_metal},
    ]
    return {"protect": [ring], "contacts": contacts, "center": c, "r_in": r_in,
            "r_out": r_out, "dir": ed, "slot_deg": float(slot_deg)}


def fit_corbino_in_triangle(v, *, r_out=None, r_in=None, r_in_frac=0.35, slot_deg=26.0,
                            margin=3.0, min_width=6.0, escape_dir=None):
    """Inscribe a Corbino annulus in triangle ``v``, centred on the INCENTRE and bounded by the
    inscribed circle (a disc has no long axis to exploit, so the inradius is the hard limit).

    ``r_out`` / ``r_in`` (px) pin the radii; otherwise ``r_out`` is swept down from the
    inradius and ``r_in`` follows ``r_in_frac``. ``escape_dir`` aims the slot (default: the
    outward normal of the longest edge, which is where the pads usually are, so the inner
    lead escapes toward them). Returns a :func:`corbino_geometry` dict, or None if no annulus
    of channel width >= ``min_width`` fits."""
    v = np.asarray(v, float)
    _, _, _, p_in = _long_edge(v)
    ed = _unit(escape_dir) if escape_dir is not None else -p_in     # outward = toward the pads
    c0 = _incentre(v)
    r = _inradius(v)
    outs = [float(r_out)] if r_out is not None else \
           [r * f for f in (0.92, 0.8, 0.68, 0.56, 0.45, 0.35)]
    for ro in outs:
        ri = float(r_in) if r_in is not None else r_in_frac * ro
        if ro <= 0 or ri <= 0 or ri >= ro or (ro - ri) < min_width:
            continue
        g = corbino_geometry(c0, ri, ro, escape_dir=ed, slot_deg=slot_deg)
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
