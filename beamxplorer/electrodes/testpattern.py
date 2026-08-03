"""Process-reliability TEST PATTERN generator (side project G).

Systematically lay out parametric metal test structures to expose on a bare substrate and
lift-off, so you can see which line geometries survive. It targets the two failure modes you
named: (1) the line BREAKS (too narrow / too long / a fragile turn / a neck at a junction),
and (2) adjacent lines STICK together or the gap can't be lifted off (too close).

Every cell carries an ON-PATTERN vector-font LABEL of its parameters (e.g. "W0.6 G1", "W1 T90",
"W2 L400") so a microscope photo is self-documenting -- no separate legend. Labels are drawn
COARSE (~2 um stroke) so they survive even where the sub-micron test features fail.

Structures (all swept):
  * ``line_space_array``  W x G  -- N parallel lines: break (width/length) + bridge/lift-off (gap)
  * ``bend_chain``        W x T  -- zig-zag deflecting +/- the TURN angle: which turns survive
  * ``length_ladder``     W x L  -- how far a line can run before it breaks (reach)
  * ``taper_junction``    W      -- width TAPER + line-to-PAD junction (necking break sites)
  * ``serpentine``        W      -- one long meander: long-reach continuity + arm bridging
  * ``corner_types``      style x T -- SHARP vs CHAMFER vs FILLET corner (validates the router's
                                      <=45 deg chamfer choice)
Plus a scale bar, four corner alignment crosses, and a title block.

Authored directly in MICRONS (a designed pattern), exported to GDS metal/lift-off layer 6 via
``gdsexport.write_gds_polys`` + an optional preview PNG. GUI-free / headless. Dependency-light
(numpy + ``autodraw.geometry.offset_polyline`` for stroke/line -> polygon).
"""
from __future__ import annotations

import numpy as np

from .geometry import offset_polyline

# ---------------------------------------------------------------- stroke font
# Glyphs in a 1.0-wide x 2.0-tall box (baseline y=0, cap y=2). Digits use a 7-segment model;
# letters/symbols are hand-drawn single strokes. Rendered as thin metal rectangles.
_SEG = {"a": [(0, 2), (1, 2)], "b": [(1, 2), (1, 1)], "c": [(1, 1), (1, 0)],
        "d": [(0, 0), (1, 0)], "e": [(0, 1), (0, 0)], "f": [(0, 2), (0, 1)],
        "g": [(0, 1), (1, 1)]}
_DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
           "5": "afgcd", "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abcfgd"}
_FONT = {ch: [list(_SEG[s]) for s in segs] for ch, segs in _DIGITS.items()}
_FONT.update({
    "A": [[(0, 0), (0.5, 2), (1, 0)], [(0.2, 0.8), (0.8, 0.8)]],
    "B": [[(0, 0), (0, 2), (0.7, 2), (0.95, 1.6), (0.7, 1.05), (0, 1.05)],
          [(0.7, 1.05), (0.95, 0.6), (0.7, 0), (0, 0)]],
    "C": [[(1, 1.6), (0.65, 2), (0.35, 2), (0, 1.6), (0, 0.4), (0.35, 0), (0.65, 0), (1, 0.4)]],
    "D": [[(0, 0), (0, 2), (0.55, 2), (1, 1.5), (1, 0.5), (0.55, 0), (0, 0)]],
    "E": [[(1, 2), (0, 2), (0, 0), (1, 0)], [(0, 1), (0.7, 1)]],
    "F": [[(1, 2), (0, 2), (0, 0)], [(0, 1), (0.7, 1)]],
    "G": [[(1, 1.6), (0.65, 2), (0.35, 2), (0, 1.6), (0, 0.4), (0.35, 0), (0.72, 0),
           (1, 0.3), (1, 0.9), (0.6, 0.9)]],
    "H": [[(0, 0), (0, 2)], [(1, 0), (1, 2)], [(0, 1), (1, 1)]],
    "I": [[(0.2, 2), (0.8, 2)], [(0.5, 2), (0.5, 0)], [(0.2, 0), (0.8, 0)]],
    "J": [[(1, 2), (1, 0.4), (0.7, 0), (0.3, 0), (0, 0.4)]],
    "K": [[(0, 0), (0, 2)], [(1, 2), (0, 1), (1, 0)]],
    "L": [[(0, 2), (0, 0), (1, 0)]],
    "M": [[(0, 0), (0, 2), (0.5, 1), (1, 2), (1, 0)]],
    "N": [[(0, 0), (0, 2), (1, 0), (1, 2)]],
    "O": [[(0.35, 2), (0.65, 2), (1, 1.6), (1, 0.4), (0.65, 0), (0.35, 0), (0, 0.4),
           (0, 1.6), (0.35, 2)]],
    "P": [[(0, 0), (0, 2), (0.75, 2), (1, 1.6), (0.75, 1.05), (0, 1.05)]],
    "Q": [[(0.35, 2), (0.65, 2), (1, 1.6), (1, 0.4), (0.65, 0), (0.35, 0), (0, 0.4),
           (0, 1.6), (0.35, 2)], [(0.6, 0.5), (1, 0)]],
    "R": [[(0, 0), (0, 2), (0.75, 2), (1, 1.6), (0.75, 1.05), (0, 1.05)], [(0.45, 1.05), (1, 0)]],
    "S": [[(1, 1.7), (0.7, 2), (0.3, 2), (0, 1.6), (0.2, 1.1), (0.8, 0.9), (1, 0.4),
           (0.7, 0), (0.3, 0), (0, 0.3)]],
    "T": [[(0, 2), (1, 2)], [(0.5, 2), (0.5, 0)]],
    "U": [[(0, 2), (0, 0.4), (0.3, 0), (0.7, 0), (1, 0.4), (1, 2)]],
    "V": [[(0, 2), (0.5, 0), (1, 2)]],
    "W": [[(0, 2), (0.25, 0), (0.5, 1.1), (0.75, 0), (1, 2)]],
    "X": [[(0, 0), (1, 2)], [(0, 2), (1, 0)]],
    "Y": [[(0, 2), (0.5, 1), (1, 2)], [(0.5, 1), (0.5, 0)]],
    "Z": [[(0, 2), (1, 2), (0, 0), (1, 0)]],
    ".": [[(0.35, 0.0), (0.65, 0.0)]],
    "-": [[(0.15, 1.0), (0.85, 1.0)]],
    "/": [[(0.05, 0.0), (0.95, 2.0)]],
    " ": [],
})


def text_polys(s, x0, y0, h, *, pen=None):
    """Vector-font string ``s`` as a list of thin-rectangle polygons (microns), baseline-left at
    ``(x0, y0)``, cap height ``h``. Letters are looked up case-insensitively. ``pen`` = stroke
    half-width (default ~0.09*h, coarse enough to survive lift-off)."""
    pen = float(pen if pen is not None else 0.09 * h)
    sx = 0.62 * h                                   # glyph box width
    adv = sx + 0.35 * h                             # per-char advance (incl. spacing)
    out = []
    for i, ch in enumerate(s):
        strokes = _FONT.get(ch) or _FONT.get(ch.upper())
        if not strokes:
            continue
        ox = x0 + i * adv
        for stroke in strokes:
            pl = np.array([[ox + px * sx, y0 + py * (h / 2.0)] for (px, py) in stroke], float)
            if len(pl) < 2:
                continue
            out += _stroke(pl, 2.0 * pen)               # width-preserving: glyph corners don't neck
    return out


def _text_width(s, h):
    return len(s) * (0.62 * h + 0.35 * h)


# ---------------------------------------------------------------- primitives
def _hline(x0, y0, length, width):
    """Horizontal metal line: rectangle from ``(x0, y0)``, ``length`` long (+x), ``width`` tall."""
    hw = width / 2.0
    return np.array([[x0, y0 - hw], [x0 + length, y0 - hw],
                     [x0 + length, y0 + hw], [x0, y0 + hw]], float)


def _rect(x0, y0, w, h):
    return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], float)


def _stroke(pts, width, miter_limit=1.0):
    """Width-preserving SEAMLESS metal stroke: ONE polygon whose perpendicular width stays
    ``== width`` along every segment (a PROPER miter join -- length ``half/cos(turn/2)`` -- so a
    bend never necks and the joint is a single continuous piece, no overlapping-rectangle notch
    that makes the metal fragile at the corner). A miter LIMIT falls back to a flat BEVEL on the
    OUTER side of sharp corners so there is no thin miter spike; the inner (concave) corner always
    meets at one point. Returns a LIST with one polygon (or [] if degenerate).

    (Replaces the earlier per-segment-rectangle stroke, which was width-preserving but left a
    jagged, notched joint at each bend -- see testpattern.gds fragility.)"""
    pts = np.asarray(pts, float)
    keep = [pts[0]]                                     # drop repeated points
    for p in pts[1:]:
        if np.hypot(*(p - keep[-1])) > 1e-9:
            keep.append(p)
    pts = np.asarray(keep, float)
    n = len(pts)
    if n < 2:
        return []
    half = width / 2.0
    if n == 2:
        r = offset_polyline(pts, half)                 # straight: exact rectangle
        return [r] if r is not None and len(r) >= 3 else []
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    d = seg / L[:, None]                                # unit segment dirs (n-1)
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)         # left normals (n-1)
    left = [pts[0] + half * nrm[0]]
    right = [pts[0] - half * nrm[0]]
    for i in range(1, n - 1):
        cross = float(d[i - 1, 0] * d[i, 1] - d[i - 1, 1] * d[i, 0])   # >0 left turn
        b = nrm[i - 1] + nrm[i]; bl = float(np.hypot(*b))
        if bl < 1e-9:                                   # ~180 deg reversal -> square both ends
            left += [pts[i] + half * nrm[i - 1], pts[i] + half * nrm[i]]
            right += [pts[i] - half * nrm[i - 1], pts[i] - half * nrm[i]]
            continue
        b = b / bl
        cos_half = max(float(np.dot(b, nrm[i])), 1e-6)  # cos(delta/2)
        miter = half / cos_half
        bevel = miter > miter_limit * half
        if cross < 0:                                   # right turn -> LEFT side is outer
            left += ([pts[i] + half * nrm[i - 1], pts[i] + half * nrm[i]] if bevel
                     else [pts[i] + miter * b])
            right.append(pts[i] - miter * b)            # inner: single point
        else:                                           # left turn (or straight) -> RIGHT is outer
            left.append(pts[i] + miter * b)             # inner: single point
            right += ([pts[i] - half * nrm[i - 1], pts[i] - half * nrm[i]] if bevel
                      else [pts[i] - miter * b])
    left.append(pts[-1] + half * nrm[-1])
    right.append(pts[-1] - half * nrm[-1])
    return [np.asarray(left + right[::-1], float)]


def _ray_seg_t(o, dr, a, b):
    """Nearest ``t > 0`` where ray ``o + t*dr`` crosses segment ``[a, b]`` (``None`` if it misses).
    ``dr`` is a unit vector, so ``t`` is a distance."""
    e = b - a
    den = dr[0] * (-e[1]) + dr[1] * e[0]                # cross(dr, e)
    if abs(den) < 1e-12:
        return None
    diff = a - o
    t = (diff[0] * (-e[1]) + diff[1] * e[0]) / den      # along the ray
    s = (dr[0] * diff[1] - dr[1] * diff[0]) / den       # along the segment
    if t > 1e-9 and -1e-9 <= s <= 1 + 1e-9:
        return float(t)
    return None


def min_feature_width(polys):
    """True minimum metal LINE width (um) among ``polys``: for each polygon boundary EDGE, cast a
    ray inward from its midpoint and measure the chord to the opposite wall (the local wall-to-wall
    thickness), taking the min over all edges. Measured at edge MIDPOINTS (not corner vertices), so
    it reads the real line width and is robust to any join style -- a mitered/beveled corner edge is
    short but the chord across the metal there is still the full width. Used to assert the reticle
    honours the lift-off width floor."""
    from matplotlib.path import Path as _MPath
    m = float("inf")
    for poly in polys:
        P = np.asarray(poly, float); k = len(P)
        if k < 3:
            continue
        path = _MPath(P)
        for i in range(k):
            a = P[i]; b = P[(i + 1) % k]; mid = 0.5 * (a + b)
            e = b - a; el = float(np.hypot(*e))
            if el < 1e-9:
                continue
            n = np.array([-e[1], e[0]]) / el
            inn = n if path.contains_point(mid + 1e-4 * n) else -n   # ray points INTO the metal
            best = None
            for j in range(k):
                if j == i:
                    continue
                t = _ray_seg_t(mid, inn, P[j], P[(j + 1) % k])
                if t is not None and (best is None or t < best):
                    best = t
            if best is not None:
                m = min(m, best)
    return m


def _bbox(polys):
    if not polys:
        return (0.0, 0.0, 0.0, 0.0)
    a = np.vstack([np.asarray(p, float) for p in polys])
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def _shift(polys, dx, dy):
    return [np.asarray(p, float) + [dx, dy] for p in polys]


# ---------------------------------------------------------------- structures
def line_space_array(widths, spacings, *, length=120.0, n_lines=5, origin=(0.0, 0.0),
                     label_h=12.0, gap_x=40.0, gap_y=40.0):
    """Grid of line/space cells. Rows = ``widths`` (um), cols = ``spacings`` (um). Each cell is
    ``n_lines`` parallel horizontal lines of that width separated by that gap, ``length`` long,
    labelled ``W.. G..``. A broken line -> width/length limit; a bridged / un-lifted gap ->
    spacing limit. Returns polygons (um)."""
    widths = list(widths); spacings = list(spacings); lh = float(label_h)
    x0, y0 = origin
    lbl_w = max((_text_width("W%g G%g" % (w, s), lh) for w in widths for s in spacings), default=0)
    col_w = max(length, lbl_w) + gap_x
    polys = []; cy = y0
    for w in widths:
        cell_h = (n_lines * w + (n_lines - 1) * max(spacings)) + lh * 1.6 + gap_y
        cx = x0
        for s in spacings:
            base = cy + lh * 1.4
            for k in range(n_lines):
                polys.append(_hline(cx, base + k * (w + s) + w / 2.0, length, w))
            polys += text_polys("W%g G%g" % (w, s), cx, cy, lh)
            cx += col_w
        cy += cell_h
    return polys


def bend_chain(widths, turn_angles, *, seg_len=25.0, n_bends=6, origin=(0.0, 0.0),
               label_h=12.0, gap_x=40.0, gap_y=40.0):
    """Grid for a WIDTH x TURN-ANGLE threshold. Rows = ``widths``, cols = ``turn_angles`` (deg) =
    the DEFLECTION per vertex (0=straight, 90=right angle, 150~near-hairpin). Each cell is one
    line that alternately deflects +/- that angle every ``seg_len``, ``n_bends`` times, labelled
    ``W.. T..``. Narrow lines break at gentler angles. Returns polygons (um)."""
    widths = list(widths); turn_angles = list(turn_angles); lh = float(label_h)
    x0, y0 = origin
    lbl_w = max((_text_width("W%g T%g" % (w, t), lh) for w in widths for t in turn_angles), default=0)
    polys = []; cy = y0
    for w in widths:
        cell_h = 2.0 * seg_len + lh * 1.8 + gap_y
        cx = x0
        for turn in turn_angles:
            dev = np.deg2rad(float(turn) / 2.0)
            cur = np.array([cx, cy + lh * 1.4 + seg_len], float); pts = [tuple(cur)]
            for k in range(n_bends + 1):
                sgn = 1.0 if k % 2 == 0 else -1.0
                cur = cur + np.array([np.cos(sgn * dev), np.sin(sgn * dev)]) * seg_len
                pts.append(tuple(cur))
            polys += _stroke(pts, w)
            polys += text_polys("W%g T%g" % (w, turn), cx, cy, lh)
            cx += max((n_bends + 1) * seg_len * max(0.25, np.cos(dev)), lbl_w) + gap_x
        cy += cell_h
    return polys


def length_ladder(widths, lengths, *, origin=(0.0, 0.0), label_h=12.0, gap_x=40.0, gap_y=40.0):
    """How far a line runs before it breaks. Rows = ``widths`` (um), cols = ``lengths`` (um):
    one line per cell, labelled ``W.. L..``. Columns are as wide as their own line. Returns
    polygons (um)."""
    widths = list(widths); lengths = list(lengths); lh = float(label_h)
    x0, y0 = origin
    polys = []; cy = y0
    for w in widths:
        cell_h = w + lh * 1.6 + gap_y
        cx = x0
        for L in lengths:
            polys.append(_hline(cx, cy + lh * 1.4 + w / 2.0, L, w))
            polys += text_polys("W%g L%g" % (w, L), cx, cy, lh)
            cx += max(L, _text_width("W%g L%g" % (w, L), lh)) + gap_x
        cy += cell_h
    return polys


def taper_junction(widths, *, ratio=0.25, origin=(0.0, 0.0), label_h=12.0, seg=45.0,
                   pad=40.0, gap_x=60.0, gap_y=55.0):
    """Necking break sites, per width. Two cells each: (1) a TAPER from ``w`` down to ``w*ratio``
    (a wide line necking to a lead), (2) a thin line meeting a big PAD (the lead->pad junction).
    Labelled ``W.. /..`` and ``W.. PAD``. Returns polygons (um)."""
    widths = list(widths); lh = float(label_h); x0, y0 = origin
    polys = []; cy = y0
    for w in widths:
        wn = max(0.6, w * ratio)
        cell_h = max(pad, 4 * w) + lh * 1.6 + gap_y
        midy = cy + lh * 1.4 + cell_h * 0.35
        cx = x0
        # (1) taper cell
        cl = np.array([[cx, midy], [cx + seg, midy], [cx + seg + seg * 0.6, midy],
                       [cx + 2 * seg + seg * 0.6, midy]], float)
        hw = np.array([w / 2, w / 2, wn / 2, wn / 2], float)
        tp = offset_polyline(cl, hw)
        if tp is not None and len(tp) >= 3:
            polys.append(tp)
        polys += text_polys("W%g/%g" % (w, round(wn, 2)), cx, cy, lh)
        cx += 2 * seg + seg * 0.6 + gap_x
        # (2) line-to-pad cell
        polys.append(_rect(cx, midy - pad / 2.0, pad, pad))          # the pad
        polys.append(_hline(cx + pad, midy, seg, w))                 # thin line off the pad
        polys += text_polys("W%g PAD" % w, cx, cy, lh)
        cx += pad + seg + gap_x
        cy += cell_h
    return polys


def serpentine(widths, *, origin=(0.0, 0.0), arm=140.0, n_arms=8, pitch=None, label_h=12.0,
               gap_y=55.0):
    """One long meander per width -> long-reach continuity (any break shows) + adjacent-arm
    bridging (arm gap = pitch - w). Labelled ``W.. SERP L..`` (total run length). Rows =
    ``widths``. Returns polygons (um)."""
    widths = list(widths); lh = float(label_h); x0, y0 = origin
    polys = []; cy = y0
    for w in widths:
        p = float(pitch) if pitch else max(3.0 * w, w + 2.0)
        y = cy + lh * 1.6; pts = [(x0, y)]
        for k in range(n_arms):
            x = x0 + arm if k % 2 == 0 else x0
            pts.append((x, y)); y = y + p; pts.append((x, y))
        polys += _stroke(pts, w)
        polys += text_polys("W%g SERP L%g" % (w, int(arm * n_arms)), x0, cy, lh)
        cy += n_arms * p + lh * 1.8 + gap_y
    return polys


def _corner_centerline(p_in, vtx, p_out, style, cut):
    p_in = np.asarray(p_in, float); vtx = np.asarray(vtx, float); p_out = np.asarray(p_out, float)
    din = vtx - p_in; din = din / (np.hypot(*din) + 1e-9)
    dout = p_out - vtx; dout = dout / (np.hypot(*dout) + 1e-9)
    if style == "sharp":
        return [p_in, vtx, p_out]
    a = vtx - cut * din; b = vtx + cut * dout
    if style == "chamfer":
        return [p_in, a, b, p_out]
    ts = np.linspace(0, 1, 8)                       # fillet ~ quadratic Bezier a-vtx-b
    arc = [(1 - t) ** 2 * a + 2 * (1 - t) * t * vtx + t ** 2 * b for t in ts]
    return [p_in] + arc + [p_out]


def corner_types(angles, *, width=1.5, origin=(0.0, 0.0), leg=70.0, cut=None, label_h=12.0,
                 gap_x=45.0, gap_y=55.0):
    """Corner-treatment comparison at ``width``: rows = ``angles`` (deg deflection), cols =
    SHARP / CHAMFER / FILLET. Each cell is an L-bend of that style, labelled ``SH/CH/FI T..``.
    Tests whether chamfering / rounding a corner beats a sharp vertex (validates the router's
    <=45 deg chamfer). Returns polygons (um)."""
    lh = float(label_h); cut = float(cut if cut is not None else max(6.0, 3.0 * width))
    x0, y0 = origin; polys = []; cy = y0
    styles = [("sharp", "SH"), ("chamfer", "CH"), ("fillet", "FI")]
    for turn in angles:
        th = np.deg2rad(float(turn))
        cell_h = leg + lh * 1.8 + gap_y
        cx = x0
        for style, tag in styles:
            b = cy + lh * 1.5
            vtx = (cx + leg * 0.5, b)
            p_in = (cx, b)
            p_out = (vtx[0] + leg * 0.5 * np.cos(th), vtx[1] + leg * 0.5 * np.sin(th))
            cl = _corner_centerline(p_in, vtx, p_out, style, cut)
            polys += _stroke(cl, width)
            polys += text_polys("%s T%g" % (tag, turn), cx, cy, lh)
            cx += leg + gap_x
        cy += cell_h
    return polys


# ---------------------------------------------------------------- furniture
def scale_bar(x0, y0, length=100.0, *, height=6.0, label_h=14.0):
    """A ``length``-um bar with end ticks + a 'length UM' label -- a size reference in the photo."""
    polys = [_hline(x0, y0, length, height)]
    for xt in (x0, x0 + length):                    # end ticks
        polys.append(_rect(xt - height / 2.0, y0 - height * 1.5, height, height * 3.0))
    polys += text_polys("%g UM" % length, x0, y0 + height * 1.4, label_h)
    return polys


def align_cross(cx, cy, *, size=60.0, width=5.0):
    """A '+' fiducial centred at ``(cx, cy)`` for local litho registration."""
    return [_hline(cx - size / 2.0, cy, size, width),
            _rect(cx - width / 2.0, cy - size / 2.0, width, size)]


def pad_array(rows, cols, *, pad=150.0, gap=100.0, pitch=None, origin=(0.0, 0.0),
              centered=False, skip=None, skip_center=False):
    """A rectangular grid of square contact pads -- the pre-patterned pad grid that devices
    route to.

    ``pad`` is the pad side and ``gap`` the edge-to-edge spacing, so the centre-to-centre
    ``pitch`` is ``pad + gap`` (150 + 100 = 250 by default) unless ``pitch`` is given directly.
    ``origin`` places the array; by default it is the bottom-left corner of the whole grid, or
    the grid's CENTRE when ``centered`` is True. Units are the caller's -- um for a GDS write,
    px for a canvas overlay -- since the function only adds and multiplies them.

    ``skip`` OMITS cells, leaving a hole in the lattice -- the surviving pads keep the exact
    positions they had, so a hole never re-flows the grid. It takes ``(row, col)`` pairs,
    **0-based** like every other index in this engine (``[x, y] == [col, row]``), and Python
    negative indexing works (``(-1, -1)`` is the top-right cell). ``skip_center=True`` is the
    common case spelled out: a device sits in the middle of the array and the pads ring it, ::

        (0,0) (0,1) (0,2)
        (1,0)   .   (1,2)      pad_array(3, 3, skip_center=True)  -> 8 pads
        (2,0) (2,1) (2,2)

    A cell named twice, or by both ``skip`` and ``skip_center``, is simply omitted once.

    Both raise ``ValueError`` rather than quietly doing nothing, because a skip that misses is
    invisible until the mask is written: an out-of-range ``(row, col)``, and ``skip_center`` on
    a grid with an even side -- a 4x4 has no centre cell, and silently picking one of the four
    middle pads would put metal where the operator asked for a hole.

    Returns a list of ``Nx2`` square polygons in row-major order (row 0 first), ``rows*cols``
    minus the omitted cells."""
    rows = int(rows); cols = int(cols)
    if rows < 1 or cols < 1:
        return []
    drop = set()
    for rc in (skip or ()):
        r, c = int(rc[0]), int(rc[1])
        if not (-rows <= r < rows) or not (-cols <= c < cols):
            raise ValueError("skip cell (%d, %d) is outside a %dx%d array"
                             % (rc[0], rc[1], rows, cols))
        drop.add((r % rows, c % cols))
    if skip_center:
        if rows % 2 == 0 or cols % 2 == 0:
            raise ValueError("skip_center needs an odd row and column count; %dx%d has no "
                             "single centre cell" % (rows, cols))
        drop.add((rows // 2, cols // 2))
    pad = float(pad)
    p = float(pitch) if pitch is not None else pad + float(gap)
    ox, oy = float(origin[0]), float(origin[1])
    if centered:                                    # origin = centre of the grid's extent
        ox -= ((cols - 1) * p + pad) / 2.0
        oy -= ((rows - 1) * p + pad) / 2.0
    return [_rect(ox + c * p, oy + r * p, pad, pad)
            for r in range(rows) for c in range(cols) if (r, c) not in drop]


def _stack(sections, *, header_h=26.0, gap=110.0):
    """Stack labelled sections vertically. ``sections`` = list of (title, polys). Each section is
    normalized to its own (0,0), a header is placed at its base, content above it. Returns all
    polygons (um)."""
    out = []; y = 0.0
    for title, polys in sections:
        if not polys:
            continue
        x0, y0, x1, y1 = _bbox(polys)
        sec = _shift(polys, -x0, -y0 + y + header_h * 1.8)
        out += text_polys(title, 0.0, y, header_h)
        out += sec
        y = y + header_h * 1.8 + (y1 - y0) + gap
    return out


def build_full_reticle(*, wl_nm=405):
    """The full ~405 nm sub-micron lift-off reliability reticle: all structures stacked + labelled,
    with a title, a 100 um scale bar, and four corner alignment crosses. Edit the ranges for your
    process. ``wl_nm`` is recorded in the title only. Returns polygons (um)."""
    W = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0]              # widths (um), floor 0.6
    G = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0]              # gaps (um)
    sections = [
        ("LINE SPACE  W X G", line_space_array(W, G, length=120.0, n_lines=5)),
        ("TURN ANGLE  W X T", bend_chain([0.6, 1.0, 1.5, 2.0], [30, 45, 60, 90, 120, 135, 150],
                                         seg_len=25.0, n_bends=6)),
        ("LENGTH  W X L", length_ladder([0.6, 1.0, 2.0], [20, 50, 100, 200, 400, 800])),
        ("TAPER AND PAD JUNCTION", taper_junction([0.6, 1.0, 1.5, 2.0, 3.0])),
        ("SERPENTINE REACH", serpentine([0.6, 1.0, 1.5, 2.0], arm=160.0, n_arms=8)),
        ("CORNER TYPE  SH CH FI", corner_types([45, 90, 135], width=1.5)),
    ]
    body = _stack(sections)
    x0, y0, x1, y1 = _bbox(body)
    title = text_polys("%d NM LIFTOFF TEST   LABELS UM AND DEG" % wl_nm, x0, y1 + 40.0, 34.0)
    sb = scale_bar(x0, y0 - 70.0, 100.0)
    marks = []
    m = 40.0
    for (cx, cy) in ((x0 - m, y0 - m), (x1 + m, y0 - m), (x0 - m, y1 + m), (x1 + m, y1 + m)):
        marks += align_cross(cx, cy)
    return body + title + sb + marks


def build_default_reticle(*, wl_nm=405):
    """Alias kept for callers/tests -- the full reticle."""
    return build_full_reticle(wl_nm=wl_nm)


# ---------------------------------------------------------------- export
def export(polys, gds_path=None, png_path=None, *, layer=6, title="test pattern"):
    """Write ``polys`` (micron polygons) to GDS (``layer`` = metal/lift-off) and/or a preview PNG
    (metal drawn gold on black). Returns a dict with the paths + polygon count."""
    from . import gdsexport
    out = {"n": len(polys)}
    if gds_path:
        gdsexport.write_gds_polys(gds_path, polys, layer=layer)
        out["gds"] = str(gds_path)
    if png_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
        allp = np.vstack([np.asarray(p, float) for p in polys]) if polys else np.zeros((1, 2))
        x0, y0 = allp.min(0); x1, y1 = allp.max(0)
        fig, ax = plt.subplots(figsize=(13, 13.0 * max(1e-6, (y1 - y0)) / max(1e-6, (x1 - x0))))
        ax.set_facecolor("black")
        for p in polys:
            ax.add_patch(MplPolygon(np.asarray(p, float), closed=True, facecolor="#ffd400",
                                    edgecolor="none"))
        ax.set_xlim(x0 - 30, x1 + 30); ax.set_ylim(y0 - 30, y1 + 30)
        ax.set_aspect("equal"); ax.set_title(title, color="white"); ax.axis("off")
        fig.savefig(str(png_path), dpi=150, bbox_inches="tight", facecolor="black")
        plt.close(fig)
        out["png"] = str(png_path)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate process-reliability test patterns")
    ap.add_argument("--gds", default="testpattern.gds", help="output GDS path")
    ap.add_argument("--png", default="testpattern.png", help="preview PNG path")
    ap.add_argument("--wl", type=int, default=405, help="exposure wavelength (nm), for the title")
    args = ap.parse_args()
    polys = build_full_reticle(wl_nm=args.wl)
    res = export(polys, gds_path=args.gds, png_path=args.png,
                 title="%d nm liftoff reliability reticle (labels in um / deg)" % args.wl)
    print("test pattern: %d polygons -> %s, %s" % (res["n"], res.get("gds"), res.get("png")))
    print("min metal width: %.3f um (lift-off floor 0.600 um)" % min_feature_width(polys))
