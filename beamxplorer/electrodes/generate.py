"""Rich per-flake electrode generator.

Patterns: the plain metal ones ``fet2`` / ``fetn`` / ``fet3`` / ``hall``, plus the ETCHED
devices in :data:`ETCH_SHAPES` (``hallbar`` / ``rect_bar`` / ``cross`` / ``ribbon`` /
``corbino``), which cut a keep shape out of the flake and route its contacts out. This is the
richer generator the 3-terminal-T ``pipeline.build_electrode_set`` does not cover. Output is
pixel ``[col, row]`` polygons, same contract as the rest of AutoDraw.

Originally VENDORED from the auto_pattern project's ``recognize.py`` (the dependency closure of
``generate_electrode_polys``), imports rewired to the ``beamxplorer.electrodes`` package.

**This file has since DIVERGED from that source and is now maintained here.** It is no longer a
regenerated copy -- do not overwrite it from auto_pattern, which has none of the following:

* the :data:`ETCH_SHAPES` hook and every shape but ``hallbar``;
* ``etch_around`` (etch everything except the target) and the virtual-pad synthesis;
* ``hallbar._all_inside`` fitting shapes EXACTLY inside the flake (the vendored test only
  approximated the margin, so it fitted bars that violated it and, on small flakes, ones that
  hung outside the triangle entirely);
* ``from . import census`` -- the vendored line was a top-level ``import census``, which reaches
  OUTSIDE this package to the upstream module (and silently no-ops here).

``recognize.py`` in the repo root is a FRONT-END over this module (image loading, diagnostics,
autogen, GUI, CLI) and re-exports its names, so
``recognize.generate_electrode_polys is generate.generate_electrode_polys``. It carried its own
1294-line duplicate of this generator until 2026-07-16 -- which meant every engine fix had to be
applied twice to take effect, and the GUI silently built older devices than the SDK. There is
now exactly one copy: this one.
"""

from __future__ import annotations

import copy
import time

import numpy as np


from .imsource import ArraySource as _ArraySource   # noqa: F401 - re-export: callers use
# ``gen._ArraySource`` (autorun, pipeline, the AutoDraw tab) to wrap a camera frame for the
# stray-material bridge check. It used to be a byte-identical copy of the one in recognize.py;
# both now alias the single definition in imsource.


# --- constants ---
_ROUTE_N_CORRIDORS = True
_FETN_PITCH_FACTORS = (1.6, 2.4, 3.5)

def _point_in_triangle(p, v) -> bool:
    """True if point ``p=(x,y)`` lies inside triangle ``v`` (3x2). Sign test."""
    (x, y) = p
    (x1, y1), (x2, y2), (x3, y3) = np.asarray(v, float)
    d1 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d2 = (x - x3) * (y2 - y3) - (x2 - x3) * (y - y3)
    d3 = (x - x1) * (y3 - y1) - (x3 - x1) * (y - y1)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)

def detect_pads_in_region(source, x0, x1, y0, y1, *, pad_thresh=0.85,
                          pad_min_area_frac=0.004):
    """All bright square contact pads in an absolute-coord box -> list of autodraw
    ``Pad`` (absolute coords), dropping pads clipped by the box edge. Detect-once
    helper (A1): the GUI / a batch run can detect pads for a whole region and reuse
    them for every flake, instead of re-detecting per flake.

    The min area is kept ABSOLUTE (referenced to a ~1400px window) -- ``detect_contact
    _pads`` uses ``min_area_frac*box_area``, which BALLOONS on a large box and wrongly
    drops real pads; the absolute floor makes the same physical pad detect at any box
    size. (Pads may be shared between flakes; the parallel rule is enforced later.)"""
    from .pads import detect_contact_pads
    from .pads import Pad
    H, W = source.shape
    x0 = max(0, int(x0)); x1 = min(W, int(x1))
    y0 = max(0, int(y0)); y1 = min(H, int(y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = source.region(x0, x1, y0, y1, 1).astype(np.float64) / 255.0
    ch, cw = crop.shape
    abs_frac = pad_min_area_frac * 1_960_000.0 / max(1.0, cw * ch)
    pads = []
    for p in detect_contact_pads(crop, pad_thresh, abs_frac):
        bx, by, bw, bh = p.bbox
        if bx <= 2 or by <= 2 or bx + bw >= cw - 2 or by + bh >= ch - 2:
            continue                                   # clipped by box edge
        pads.append(Pad(center=p.center + [x0, y0],
                        bbox=np.array([bx + x0, by + y0, bw, bh]), area=p.area,
                        corners=p.corners + [x0, y0],
                        angle=p.angle, source=p.source, score=p.score,
                        clipped=p.clipped))
    return pads

def _detect_pads_near(source, cen, side, *, pad_thresh, pad_min_area_frac, win):
    """Pads within a square ``win`` window centred on a flake (thin wrapper around
    :func:`detect_pads_in_region`)."""
    return detect_pads_in_region(source, cen[0] - win, cen[0] + win,
                                 cen[1] - win, cen[1] + win,
                                 pad_thresh=pad_thresh, pad_min_area_frac=pad_min_area_frac)

def _pad_center(bbox):
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)

def _count_shared(centers, dev_centers, tol):
    """How many of ``centers`` coincide (within ``tol``) with a pad in one other
    device's ``dev_centers`` (i.e. how many pads the two devices share)."""
    return sum(1 for c in centers
               if any(np.hypot(c[0] - d[0], c[1] - d[1]) < tol for d in dev_centers))

def _bridge_components(source, tri_v, leads, *, min_area=24, grow=2):
    """Stray 2D-material components (NOT the recognized flake) that form a conductive
    bridge between two leads — an accidental PARALLEL CONNECTION through material — as a
    list of **etch polygons** (full-image ``[col,row]``), each grown by ``grow`` px so an
    etch fully clears the shorting material. Empty list = no bridge.

    Material is recognized by greyscale: the flake (triangle) is darker than the lighter
    substrate around it, so anything darker than the midpoint of those two levels is
    'material'. The connected component(s) containing the triangle are the device's own
    channel and are excluded; any OTHER material component (>= ``min_area`` px) touching
    two leads bridges them. Returning the component outline lets the caller EMIT an etch
    mask that removes the short instead of rejecting the route."""
    try:
        from scipy import ndimage as ndi
        from skimage.draw import polygon as sk_poly
        from skimage import measure
    except Exception:
        return []
    polys = [np.asarray(l, float) for l in leads if l is not None and len(l) >= 3]
    if len(polys) < 2:
        return []
    tri = np.asarray(tri_v, float)
    pts = np.vstack([tri] + polys)
    H, W = source.shape
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 2); x1 = min(W, int(np.ceil(pts[:, 0].max())) + 2)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 2); y1 = min(H, int(np.ceil(pts[:, 1].max())) + 2)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = source.region(x0, x1, y0, y1, 1).astype(np.float64)
    h, w = crop.shape

    def mask_of(poly):
        rr, cc = sk_poly(poly[:, 1] - y0, poly[:, 0] - x0, shape=(h, w))
        m = np.zeros((h, w), bool); m[rr, cc] = True
        return m

    tri_mask = mask_of(tri)
    if tri_mask.sum() < 5:
        return []
    mat_level = float(np.median(crop[tri_mask]))
    sub_level = float(np.median(crop[~tri_mask]))
    if sub_level - mat_level < 6:                   # too little contrast to judge
        return []
    material = crop <= 0.5 * (mat_level + sub_level)  # darker than midpoint = material
    lab, n = ndi.label(material)
    if n == 0:
        return []
    tri_lbls = {int(x) for x in np.unique(lab[tri_mask])} - {0}   # device's own material
    lead_lbls = []
    for p in polys:
        lm = ndi.binary_dilation(mask_of(p), iterations=1)
        lead_lbls.append(({int(x) for x in np.unique(lab[lm])} - {0}) - tri_lbls)
    bridging = set()
    for i in range(len(lead_lbls)):
        for j in range(i + 1, len(lead_lbls)):
            for c in lead_lbls[i] & lead_lbls[j]:    # a non-flake component on both leads
                if int((lab == c).sum()) >= min_area:
                    bridging.add(int(c))
    out = []
    for c in sorted(bridging):
        m = (lab == c)
        if grow > 0:
            m = ndi.binary_dilation(m, iterations=int(grow))
        cs = measure.find_contours(m.astype(np.float64), 0.5)
        if cs:
            cnt = max(cs, key=len)                    # (row, col) sub-pixel outline
            poly = np.column_stack([cnt[::2, 1] + x0, cnt[::2, 0] + y0])  # -> [col,row]
        else:
            ys, xs = np.where(m)                      # fallback: component bbox
            poly = np.array([[xs.min() + x0, ys.min() + y0], [xs.max() + x0, ys.min() + y0],
                             [xs.max() + x0, ys.max() + y0], [xs.min() + x0, ys.max() + y0]],
                            float)
        if len(poly) >= 3:
            out.append(poly)
    return out

def _material_bridges(source, tri_v, leads, *, min_area=24):
    """True if stray 2D-material bridges two leads (accidental parallel connection).
    Thin bool wrapper over :func:`_bridge_components` (which also returns the etch
    outlines for the mitigation path)."""
    return bool(_bridge_components(source, tri_v, leads, min_area=min_area))

def _triangle_edges(v):
    """Per-edge geometry: ``mid``, outward unit ``normal``, unit ``dir`` (v1→v2),
    ``length``, ``v1``, ``v2`` — same convention as ``autodraw.assign``."""
    v = np.asarray(v, float); cen = v.mean(0); E = []
    for i in range(3):
        p1 = v[i]; p2 = v[(i + 1) % 3]; d = p2 - p1; L = float(np.hypot(*d))
        dirv = d / L
        n = np.array([-d[1], d[0]], float); n /= np.hypot(*n)
        mid = (p1 + p2) / 2.0
        if np.dot(n, mid - cen) < 0:
            n = -n
        E.append({"mid": mid, "normal": n, "dir": dirv, "length": L, "v1": p1, "v2": p2})
    return E

def _inflate(bbox, oh):
    """Grow a ``[x,y,w,h]`` bbox by ``oh`` px on every side."""
    x, y, w, h = bbox
    return (x - oh, y - oh, w + 2 * oh, h + 2 * oh)

def _rect_poly(bbox):
    x, y, w, h = bbox
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)

def _rotate(vec, deg):
    """Rotate 2D ``vec`` by ``deg`` degrees. Image coords are [col,row] (y down), so a
    positive angle rotates toward +y (clockwise on screen). Used to tilt the parallel
    contacts/leads off the edge normal (task #4, crystallographic / obstacle alignment)."""
    if not deg:
        return np.asarray(vec, float)
    r = np.radians(float(deg)); c, s = np.cos(r), np.sin(r)
    x, y = float(vec[0]), float(vec[1])
    return np.array([c * x - s * y, s * x + c * y], float)

def _contacts_cross(v, anchors, par_in, wire_px, span):
    """Re-check that each contact (from an edge ``anchor`` heading ``par_in`` into the
    flake) still crosses the material and its far end exceeds it after a rotation tilt.
    True iff a small inward step from every anchor lands inside triangle ``v`` (the
    contact enters material) and the flake's extent along ``par_in`` (``span``) is
    positive (so ``stub = span + margin`` exceeds the flake). With ``rot_deg == 0`` the
    step follows the inward normal, so an interior-edge anchor is always inside -> the
    default (untilted) path is never rejected."""
    if span <= 0:
        return False
    step = max(2.0, 0.5 * float(wire_px))
    pin = np.asarray(par_in, float)
    return all(_point_in_triangle(np.asarray(a, float) + step * pin, v) for a in anchors)

def _parallel_required_width(n, wire_px, gap_px):
    """Total lateral width the N parallel electrodes require = the sum of all line
    widths and the spacings between them = ``N*W + (N-1)*G`` (pitch is ``W+G``). Used to
    report the array footprint and to size the etch keep-clear corridor."""
    n = max(1, int(round(n)))
    return n * float(wire_px) + (n - 1) * float(gap_px)

def _direct_landing(anchor, out_dir, pad, wire_w, wide_w):
    """The (p_out, land) pair ``_direct_route`` builds its polyline between: a short outward
    stub end ``p_out`` and the pad's perpendicular landing ``land``. Exposed so callers can
    compose explicit corridor waypoints that stay consistent with the route ``_direct_route``
    will actually draw."""
    from .geometry import pad_perp_entry
    anchor = np.asarray(anchor, float); out_dir = np.asarray(out_dir, float)
    land, _ = pad_perp_entry(pad, anchor, wide_w)
    L = float(np.hypot(*(land - anchor)))
    if L < 1e-6:
        return anchor.copy(), land
    stub = min(2.0 * wire_w, 0.25 * L)
    return anchor + stub * out_dir, land

def _direct_route(anchor, out_dir, pad, wire_w, wide_w, bow=None, waypoints=None):
    """A minimal 'diverging ray' lead: a short outward stub then a straight run to the
    pad's perpendicular landing point, widening wire_w -> wide_w. Unlike
    ``build_pad_route`` (straight-out ``8*wire`` then chamfer, which forces many leads
    parallel and BUNCHES a fan of contacts from a tiny flake into mutual overlap), the
    ray heads for its pad immediately, so N leads diverge instead of colliding.

    ``bow=(lateral_unit, offset[, frac])`` pushes a SINGLE waypoint on the run sideways by
    ``offset`` along ``lateral_unit`` (a triangular dogleg through the free channel space) so
    a lead can (a) separate from a bunched neighbour or (b) step AROUND another terminal's
    big pad. ``frac`` (default 0.5) is where along the run the waypoint sits.

    ``waypoints`` = an explicit list of intermediate points (between ``p_out`` and ``land``)
    for a **multi-segment corridor route** -- e.g. two waypoints that push a whole PORTION of
    the run sideways (a flat-topped detour that runs ALONG a free channel between big pads),
    which a single triangular ``bow`` can't do because its apex still clips a wide pad. When
    given, widths ramp wire_w -> wide_w by cumulative arc length (matching ``_taper_route``,
    so the collision-checked polygon encloses the final tapered lead). Overrides ``bow``.
    Returns an ``autodraw.route.Route`` (``polygon`` None if degenerate)."""
    from .route import Route
    from .geometry import pad_perp_entry, offset_polyline
    anchor = np.asarray(anchor, float); out_dir = np.asarray(out_dir, float)
    land, _ = pad_perp_entry(pad, anchor, wide_w)
    L = float(np.hypot(*(land - anchor)))
    if L < 1e-6:
        return Route(polyline=np.array([anchor, land]), widths=np.array([wire_w, wire_w]),
                     polygon=None, length=0.0)
    stub = min(2.0 * wire_w, 0.25 * L)                 # leave the edge cleanly, then angle
    p_out = anchor + stub * out_dir
    if waypoints:
        wp = [np.asarray(w, float) for w in waypoints]
        pl = np.vstack([anchor, p_out] + wp + [land])
        seg = np.hypot(*np.diff(pl, axis=0).T)         # ramp width by arc length so the
        s = np.concatenate([[0.0], np.cumsum(seg)])    # checked poly matches the final taper
        tt = s / s[-1] if s[-1] > 0 else np.zeros(len(s))
        widths = wire_w + tt * (wide_w - wire_w)
    elif bow is not None and abs(bow[1]) > 1e-6:
        lat = np.asarray(bow[0], float)
        frac = float(bow[2]) if len(bow) > 2 else 0.5
        mid = p_out + frac * (land - p_out) + float(bow[1]) * lat
        pl = np.vstack([anchor, p_out, mid, land])
        widths = np.array([wire_w, wire_w, 0.5 * (wire_w + wide_w), wide_w])
    else:
        pl = np.vstack([anchor, p_out, land])
        widths = np.array([wire_w, wire_w, wide_w])
    poly = offset_polyline(pl, widths)
    length = float(np.sum(np.hypot(*np.diff(pl, axis=0).T)))
    return Route(polyline=pl, widths=widths, polygon=poly, length=length)

def _route_n(specs, wire_w, wide_mult=3.0, max_bend=45, clearance=None, extra=None,
             obstacles=None, deadline=None, direct=False, force=False, min_clearance=None):
    """Collision-aware router for N leads. It tries to KEEP the target lead width
    (``wide_mult``×wire) by **detouring** (extra turns / tilt) rather than shrinking
    it, only narrowing as a last resort — checked at the wide width so widening can't
    bring two lines (or a line and a pad / another flake's electrode) within
    ``clearance``. Returns ``(routes, wide_half, msg)``: ``wide_half`` is the
    half-width actually achieved (so the gradual taper ramps exactly to it); ``msg``
    empty on success.

    ``direct=True`` (used by fetN) also offers a **direct diverging-ray** plan per width
    tier via ``_direct_route`` — essential when many parallel contacts on a tiny flake
    fan out to widely-spread pads, where the straight-out+chamfer builder always
    self-collides. Chamfer plans are still tried, so nothing regresses for fet2/3/hall."""
    import copy
    import time
    from .route import build_pad_route, _base_cfg
    from .geometry import polygons_overlap
    n = len(specs)
    if clearance is None:
        clearance = wire_w
    base = _base_cfg(wire_w)
    target = max(wire_w, wide_mult * wire_w)

    _glob_obs = [o for o in (obstacles or []) if o is not None]   # fixed obstacles (filter once)

    _straight_cache = {}
    def _straight(i, ww):
        """The plain straight ``_direct_route`` (no bow/waypoints) for lead ``i`` at width ``ww``,
        memoized. It is rebuilt identically by the fan plan, the greedy pad-clearer (both orders)
        and the detour-option sizer, across every width tier -- a pure function of ``(i, ww)`` (all
        of anchor/outDir/pad/wire_w are fixed per lead), so caching within this ``_route_n`` call is
        exact. Callers only READ the returned Route, so sharing one object across plans is safe."""
        r = _straight_cache.get((i, ww))
        if r is None:
            r = _direct_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"], wire_w, ww)
            _straight_cache[(i, ww)] = r
        return r

    def group_ok(routes):
        grp = [[routes[i].polygon] + (list(extra[i]) if extra else []) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                for a in grp[i]:
                    for b in grp[j]:
                        if polygons_overlap(a, b, clearance):
                            return False
        for i in range(n):                         # avoid other flakes' electrodes / pads
            for a in grp[i]:
                for ob in _glob_obs:
                    if polygons_overlap(a, ob, clearance):
                        return False
        return True

    def evaluate(cfgs):
        routes = []; total = 0.0
        for i in range(n):
            ci = cfgs[i]
            if ci.get("direct"):
                if ci.get("bow") is None and ci.get("waypoints") is None:
                    r = _straight(i, ci["wideW"])       # cached: the plain straight ray
                else:
                    r = _direct_route(specs[i]["anchor"], specs[i]["outDir"],
                                      specs[i]["pad"], wire_w, ci["wideW"], bow=ci.get("bow"),
                                      waypoints=ci.get("waypoints"))
            else:
                r = build_pad_route(specs[i]["anchor"], specs[i]["outDir"],
                                    specs[i]["pad"], wire_w, max_bend, ci)
            if r.polygon is None:
                return None
            routes.append(r); total += r.length
        if not group_ok(routes):
            return None
        return routes, total

    def _obstacles_for(i):
        """Pads/electrodes lead i must clear: the GLOBAL obstacles + every OTHER lead's own
        grouped extras (its target pad). Its own extras are allowed (it terminates there)."""
        obs = [o for o in (obstacles or []) if o is not None]
        if extra:
            for j in range(n):
                if j != i:
                    obs += [p for p in extra[j] if p is not None]
        return obs

    def _lead_detour_options(i, ww):
        """Ordered candidate CORRIDOR waypoint-pairs for lead i -- a flat-topped detour that
        sidesteps into a free channel, runs parallel, then turns in to the pad. A single-apex
        bow can't skirt a wide ~300px pad, and (crucially) the sidestep is often needed EARLY
        (near the flake), NOT bracketed around the obstacle -- so we try several f-windows
        [f1,f2] x a FINE SIGNED offset sweep (steps ~0.13*pad, both sides, smallest first) so
        one lands in a narrow inter-pad channel. Ordered cheapest (smallest detour) first."""
        p_out, land = _direct_landing(specs[i]["anchor"], specs[i]["outDir"],
                                      specs[i]["pad"], wire_w, ww)
        run = land - p_out; Lrun = float(np.hypot(*run))
        if Lrun < 1e-6:
            return []
        diru = run / Lrun; lat = np.array([-diru[1], diru[0]], float)
        straight_poly = _straight(i, ww).polygon                # cached straight ray, reused below
        hits = [o for o in _obstacles_for(i)                    # size the sweep to the pads in
                if polygons_overlap(straight_poly, o, clearance)]
        scale = float(max((np.ptp(np.asarray(o, float), axis=0).max() for o in hits), default=ww))
        base_off = clearance + ww + 2.0
        step = max(6.0, 0.13 * scale); smax = base_off + 2.5 * scale
        mags = np.arange(step, smax, step)
        offs = [0.0]
        for m in mags:                                          # both sides, smallest first
            offs += [-float(m), float(m)]
        windows = [(0.0, 0.6), (0.0, 0.8), (0.12, 0.9), (0.0, 1.0), (0.25, 1.0)]
        opts = []
        for s in offs:
            for (f1, f2) in windows:
                opts.append([p_out + f1 * run + s * lat, p_out + f2 * run + s * lat])
        return opts

    def _greedy_clear(ww, order):
        """Resolve pad crossings one lead at a time: each crossing lead detours around the
        non-target pads AND every already-committed lead route (so leads never short each
        other or a pad). Since the leads are largely independent, greedy per-lead assembly
        is far cheaper than a combinatorial plan search and matches what actually clears these
        layouts. Returns a single assembled cfg-plan, or None if some lead can't be cleared."""
        cfg = [{"direct": True, "wideW": ww} for _ in range(n)]
        committed = []
        for i in range(n):
            committed.append(_straight(i, ww).polygon)          # cached straight ray
        for i in order:
            if committed[i] is None:
                return None
            obs = _obstacles_for(i) + [committed[j] for j in range(n)
                                       if j != i and committed[j] is not None]
            if not any(polygons_overlap(committed[i], o, clearance) for o in obs):
                continue                                        # straight route already clear
            fixed = None
            for wp in _lead_detour_options(i, ww):
                rr = _direct_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"],
                                   wire_w, ww, waypoints=wp)
                if rr.polygon is None:
                    continue
                if not any(polygons_overlap(rr.polygon, o, clearance) for o in obs):
                    fixed = (wp, rr.polygon); break           # smallest feasible detour wins
            if fixed is None:
                return None
            cfg[i] = {"direct": True, "wideW": ww, "waypoints": fixed[0]}
            committed[i] = fixed[1]
        return cfg

    def _clearing_plans(ww):
        """Greedy pad-clearing assembled plans (two orders, so a lead blocked in one order can
        be routed first in the other). Each returned plan is already collision-checked lead by
        lead; ``evaluate`` re-verifies it as a whole."""
        plans = []
        for order in (list(range(n)), list(range(n - 1, -1, -1))):
            p = _greedy_clear(ww, order)
            if p is not None:
                plans.append(p)
        return plans

    # Widest first: at each width try straight tapers, then per-lead lateral detours;
    # take the shortest feasible AT that width. Stop at the widest width that works,
    # so a "wide line that detours" wins over a "narrow straight line". The sweep floors
    # at wire_w (frac 0.15/0.0 -> ww == wire_w) so many tightly-packed parallel leads
    # (fetN) can shed width until they fit rather than failing at 3x wire; because we stop
    # at the FIRST (widest) feasible width, the extra narrow levels never regress a set
    # that already routes wide (fet2/fet3/hall keep their wide leads).
    widths = sorted({max(wire_w, f * target) for f in (1.0, 0.8, 0.6, 0.45, 0.3, 0.15, 0.0)},
                    reverse=True)
    def _eval_all(plans, best):
        """Evaluate every plan, keeping the shortest feasible. Returns (best, timed_out)."""
        for cfgs in plans:
            if deadline is not None and time.time() > deadline:   # cooperative timeout
                return best, True
            res = evaluate(cfgs)
            if res is not None and (best is None or res[1] < best[1]):
                best = res
        return best, False

    def _solve():
        """One full width sweep at the CURRENT ``clearance`` (closed over). Returns
        ``("ok", routes, ww)``, ``("timeout", None, None)``, or ``("none", None, None)``."""
        for ww in widths:
            plans = []
            if direct:                                     # fetN: diverging-ray fan (best for
                plans.append([{"direct": True, "wideW": ww}] * n)   # many contacts, tiny flake)
                # Bowed direct plans use the FREE CHANNEL SPACE the straight fan can't:
                # (a) graduated fan-spread -- bow lead k sideways by (k-mid)*s along the shared
                # lateral so bunched parallel leads pull apart; (b) single-lead doglegs to step
                # one lead around another terminal's big pad. Both keep the target pad entry.
                lateral0 = np.array([-specs[0]["outDir"][1], specs[0]["outDir"][0]], float)
                for s in wire_w * np.array([2.0, 4.0, 7.0, 11.0]):
                    plans.append([{"direct": True, "wideW": ww,
                                   "bow": (lateral0, float((k - (n - 1) / 2.0) * s))}
                                  for k in range(n)])
                for i in range(n):                         # dogleg one lead around an obstacle
                    lat = np.array([-specs[i]["outDir"][1], specs[i]["outDir"][0]], float)
                    for sgn in (-1.0, 1.0):
                        for off in wire_w * np.array([4.0, 8.0, 14.0, 22.0]):
                            plan = [{"direct": True, "wideW": ww} for _ in range(n)]
                            plan[i]["bow"] = (lat, float(sgn * off))
                            plans.append(plan)
            for tf in (0.18, 0.35, 0.55, 0.8, 0.95):
                cfg = copy.deepcopy(base); cfg["wideW"] = ww; cfg["taperFr"] = tf
                plans.append([cfg] * n)
            for i in range(n):                         # detour (turn/tilt) one lead
                side = np.asarray(specs[i]["outDir"], float)
                lateral = np.array([-side[1], side[0]])
                for sgn in (-1, 1):
                    for off in wire_w * np.array([2, 4, 6, 8, 12]):
                        plan = [copy.deepcopy(base) for _ in range(n)]
                        for k in range(n):
                            plan[k]["wideW"] = ww; plan[k]["taperFr"] = 0.55
                        plan[i]["detourOff"] = float(off); plan[i]["detourAdv"] = float(off)
                        plan[i]["detourDir"] = sgn * lateral
                        plans.append(plan)
            best, timed_out = _eval_all(plans, None)
            # Corridor detours around big pads are EXPENSIVE (obstacle-scaled, multi-waypoint) and
            # only ever LONGER than a clean straight/bowed lead, so build+evaluate them LAZILY --
            # only when no cheap plan is feasible at this width. Successful devices never pay for
            # them; the "almost there" pad-blocked cases (T1) get the extra bending they need.
            if best is None and not timed_out and direct and _ROUTE_N_CORRIDORS:
                best, timed_out = _eval_all(_clearing_plans(ww), None)
            if best is not None:
                return "ok", best[0], ww
            if timed_out:
                return "timeout", None, None
        return "none", None, None

    # Clearance sweep: keep the LARGEST metal-to-metal gap that still routes. Try the desired
    # (process) gap first; relax toward wire_w only when the layout is too tight, so a device
    # still generates (== the original single-clearance behaviour) rather than failing -- roomy
    # layouts get the full gap, crowded ones degrade gracefully. `clearance`/`deadline` are closed
    # over by the evaluators, so reassigning them here retargets the sweep. Non-final passes get a
    # fraction of the time budget so the reliable relaxed pass always runs.
    orig_deadline = deadline
    # The clearance never relaxes below `floor`: wire_w by default (engine), or the lift-off gap
    # `min_clearance` the GUI passes -- so a crowded layout FAILS rather than routing leads closer
    # than the process can lift off (the "leads too close" case), instead of shrinking to wire_w.
    floor = wire_w if min_clearance is None else max(wire_w, float(min_clearance))
    desired = max(floor, clearance)
    steps = [desired, floor] if desired > floor + 1e-9 else [floor]
    for si, clearance in enumerate(steps):
        last_step = (si == len(steps) - 1)
        deadline = orig_deadline
        if orig_deadline is not None and not last_step:
            now = time.time()
            deadline = now + 0.6 * max(0.0, orig_deadline - now)   # reserve time for the fallback
        status, routes_out, ww = _solve()
        deadline = orig_deadline
        if status == "ok":
            return routes_out, ww, ""
        if status == "timeout" and last_step and not force:
            # NOT when forcing: the fallback below is the whole point of Force, and returning
            # here skipped it entirely -- so Force did nothing in exactly the crowded layouts
            # it exists for. It needs no time budget of its own (it builds each lead directly,
            # it does not search), so running it past the deadline is safe.
            return None, target, "generation timed out"
        # "none", or a non-final pass timing out -> relax the gap and retry
    if force:                                          # user chose to ignore the restriction:
        routes = []                                    # emit routes anyway, but STILL widen them
        fcfg = copy.deepcopy(base); fcfg["wideW"] = target   # to the target width toward the pad
        for i in range(n):                             # (they MAY overlap -- the user decides)
            anchor = specs[i]["anchor"]; odir = specs[i]["outDir"]; pad = specs[i]["pad"]
            # ESCALATE rather than give up on the first miss: the straight shot, then the
            # bendable builder at progressively looser bend limits. A lead that cannot be made
            # straight is usually reachable around a corner, and Force is the operator saying
            # "give me something to hand-correct" -- an honest refusal is the LAST resort here,
            # not the first.
            r = None
            for make in ([lambda: _direct_route(anchor, odir, pad, wire_w, target)] if direct
                         else []) + [
                    (lambda mb=mb: build_pad_route(anchor, odir, pad, wire_w, mb, fcfg))
                    for mb in (max_bend, 60, 75, 90)]:
                try:
                    cand = make()
                except Exception:
                    continue
                if cand is not None and getattr(cand, "polygon", None) is not None:
                    r = cand
                    break
            if r is None:
                return None, target, (f"cannot build a lead to pad {i + 1} even when forced "
                                      f"-- no path at any bend angle")
            routes.append(r)
        return routes, target, ""                      # -> _taper_leads ramps to the full width
    return None, target, f"leads would overlap - no room to route {n} without touching"

def _taper_route(route, wire_w, pad_half):
    """Re-offset a routed centreline so the width ramps **gradually** from
    ``wire_w`` at the flake contact to ``pad_half`` at the pad (no abrupt step)."""
    from .geometry import offset_polyline
    pl = np.asarray(route.polyline, float)
    if pl.shape[0] < 2:
        return route.polygon
    seg = np.hypot(*np.diff(pl, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = s / s[-1] if s[-1] > 0 else np.zeros(len(s))
    widths = wire_w + t * (pad_half - wire_w)
    poly = offset_polyline(pl, widths)
    return poly if poly is not None else route.polygon

def _taper_leads(routes, wire_w, wide_half):
    """Gradually taper each routed lead from ``wire_w`` at the contact to
    ``wide_half`` at the pad. ``wide_half`` is the width the router already verified
    collision-free, so the (narrower-or-equal) gradual lead is guaranteed to fit."""
    return [_taper_route(r, wire_w, wide_half) for r in routes]

def _assign_star(anchors, outdirs, pads):
    """Assign N contacts radiating from a flake (Hall bar / T) to N distinct surrounding pads
    by **minimum total lead length** (Hungarian / optimal bipartite matching, not the old
    order-dependent greedy). Cost = anchor->pad distance + a growing penalty for pads BEHIND
    the contact (so leads face outward). Two key properties:
      * the min-total-length matching is PROVABLY NON-CROSSING -- if two leads crossed,
        swapping their pads would shorten the total (triangle inequality), so a crossing can
        never be in the optimum; and
      * it is GLOBAL (picks the best N of the M available pads jointly), so it doesn't tangle
        the way the greedy "each contact grabs its own nearest-aligned pad, in order" did
        (~68%% of irregular pad layouts crossed under greedy; 0%% here).
    Returns a list of pad indices (one per contact), or None if fewer than N pads."""
    from scipy.optimize import linear_sum_assignment
    n = len(anchors); m = len(pads)
    if m < n:
        return None
    cost = np.empty((n, m), float)
    for i in range(n):
        a = np.asarray(anchors[i], float); o = np.asarray(outdirs[i], float)
        for j in range(m):
            dd = np.asarray(pads[j].center, float) - a; dist = float(np.hypot(*dd))
            cosang = float(np.dot(dd / dist, o)) if dist > 1e-6 else -1.0
            # forward pads cost their length; behind pads get a heavy, growing penalty so they
            # are only ever used as a last resort (keeps the fan outward-facing).
            cost[i, j] = dist + (0.0 if cosang > 0.1 else 1e7 * (0.1 - cosang))
    ri, ci = linear_sum_assignment(cost)
    asg = [-1] * n
    for i, j in zip(ri, ci):
        asg[i] = int(j)
    return asg

def _route_avoiding_pads(specs, pads, used, pad_rects, wire_w, wide_mult,
                         obstacles, deadline, hard=False, force=False, clearance=None,
                         min_clearance=None):
    """Route N leads so none crosses a pad it isn't connecting to (a short): each lead's own
    (inflated) pad is grouped WITH it, every OTHER detected pad is an obstacle, and
    ``_route_n``'s obstacle-scaled clearing doglegs steer each lead through the free channels
    BETWEEN pads. ``hard=True`` (Hall bar: a pad short is measurement-fatal) fails honestly
    when no pad-clear route exists; ``hard=False`` (the tight 3-terminal T / transverse
    geometries, where 3 close pads may be impossible to fully clear) falls back to
    lead-vs-lead only so a device still generates. ``clearance`` (px) is the min metal-to-metal
    gap kept between leads (and pads/obstacles) -- defaults to the process gap so leads don't
    crowd below the lift-off limit. Returns ``(routes, wide_half, msg)``."""
    extra = [[_rect_poly(pr)] for pr in pad_rects]
    other = [_rect_poly(pads[k].bbox) for k in range(len(pads)) if k not in used]
    routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                      obstacles=(list(obstacles or []) + other), clearance=clearance,
                                      min_clearance=min_clearance,
                                      deadline=deadline, direct=True, force=(force and not hard))
    if msg and (not hard or force):                 # tight fan (or forced) -> grazing beats none
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, force=force,
                                          obstacles=obstacles, deadline=deadline, direct=True,
                                          clearance=clearance, min_clearance=min_clearance)
    return routes, wide_half, msg

def _gen_fet3(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """3-terminal FET: 2 parallel + 1 perpendicular. Same centroid-anchored geometry
    as autodraw's ``build_electrode_set`` (see spec_3_terminal.md) but routed through
    ``_route_n`` so it also avoids ``obstacles`` (other flakes' electrodes) and uses
    the gradual taper / no-short self-check."""
    from .assign import assign_electrodes
    from .geometry import offset_polyline, line_segment_intersect
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}
    if len(pads) < 3:
        return fail(f"only {len(pads)} pads near the flake (need 3)")
    a = assign_electrodes(v, pads)
    if a is None:
        return fail("could not pair the flake with 3 pads")
    W = max(0.5, wire_px); wire_w = W / 2.0; G = max(1.0, gap_px); sp = W + G
    e = a.edges[a.par_edge]; e3 = a.edges[a.perp_edge]; cen = a.centroid
    par_in = -e.normal; par_out = e.normal
    perp_axis = np.array([-par_in[1], par_in[0]])
    if np.dot(perp_axis, cen - e3.mid) < 0:
        perp_axis = -perp_axis
    lead_out = -perp_axis
    uC = float(np.dot(cen - e.v1, e.dir)); wC = float(np.dot(cen - e.v1, par_in))
    sign_pa = np.sign(np.dot(perp_axis, e.dir)) or 1
    u_near = uC - sign_pa * sp / 2; u_far = uC + sign_pa * sp / 2
    u_tip = uC + sign_pa * (W + G / 2)
    margin = wire_w + G / 2
    if min(u_near, u_far) < margin or max(u_near, u_far) > e.length - margin:
        return fail(f"triangle too narrow on parEdge (len={e.length:.0f}px)")
    stub_par = wC - G / 2
    if stub_par < W:
        return fail("triangle too shallow for the parallel stubs")
    p0 = e.v1 + (wC + sp / 2) * par_in
    x3 = line_segment_intersect(p0, e.dir, e3.v1, e3.v2)
    if x3 is None:
        return fail("perpendicular line misses perpEdge")
    u_land = float(np.dot(x3 - e.v1, e.dir))
    if sign_pa * (u_tip - u_land) <= 0:
        return fail("perpendicular landing on wrong side")
    stub_perp = abs(u_land - u_tip)
    if stub_perp < W:
        return fail("perpendicular stub too short")
    x_near = e.v1 + u_near * e.dir; x_far = e.v1 + u_far * e.dir
    p1, p2 = pads[a.par_pads[0]], pads[a.par_pads[1]]
    pr1 = float(np.dot(np.asarray(p1.center) - e.mid, e.dir))
    pr2 = float(np.dot(np.asarray(p2.center) - e.mid, e.dir))
    if (pr1 > pr2) == (u_near > u_far):
        pad_near, pad_far, i_near, i_far = p1, p2, a.par_pads[0], a.par_pads[1]
    else:
        pad_near, pad_far, i_near, i_far = p2, p1, a.par_pads[1], a.par_pads[0]
    pad_perp = pads[a.perp_pad]

    def base(ec, indir, stub):
        return offset_polyline(np.vstack([ec + stub * indir, ec]), wire_w)
    contacts = [base(x_near, par_in, stub_par), base(x_far, par_in, stub_par),
                base(x3, perp_axis, stub_perp)]
    used = [i_near, i_far, a.perp_pad]
    pad_rects = [_inflate(pad_near.bbox, overhang_px), _inflate(pad_far.bbox, overhang_px),
                 _inflate(pad_perp.bbox, overhang_px)]
    specs = [{"anchor": x_near, "outDir": par_out, "pad": pad_near},
             {"anchor": x_far, "outDir": par_out, "pad": pad_far},
             {"anchor": x3, "outDir": lead_out, "pad": pad_perp}]
    # Route each lead AROUND every pad it isn't connecting to (no short); the 3 fixed T-pads
    # can be very close, so if a fully pad-clear route is impossible, fall back to lead-vs-lead
    # (a routed device beats none) -- hard=False.
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline, hard=False,
                                                  force=force, clearance=max(wire_w, G),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    return {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
            "etch": [], "msg": ""}

def _gen_fet2(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """2-terminal FET (default): the 3-terminal parallel pair without the
    perpendicular, contacts extended to **exceed the triangle**, leads gradually
    widening to the pad. Tries pad pairs **nearest-first** and falls back to
    **further pads** when a nearer pair would make a lead overlap a pad / another
    flake's electrodes, or would **share 2 pads with another device** (a parallel
    connection — at most one shared pad is allowed).

    ``bridge_check(leads)`` returns etch polygons for any stray material shorting the
    leads. If ``etch_bridges`` is on, such a route is KEPT with the etch mask attached
    (the short is removed by etching); otherwise it is rejected (tries further pads)."""
    from .geometry import offset_polyline
    v = np.asarray(v, float); cen = v.mean(0)
    W = wire_px; wire_w = W / 2.0; G = gap_px; sp = W + G
    edges = _triangle_edges(v)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}

    def _tr(pa, pb, reason, contacts=None):        # record one trial for the diagnosis view
        if trace is not None:
            trace.append({"pattern": "fet2", "pads": [int(pa), int(pb)], "reason": reason,
                          "ok": reason == "ok",
                          "contacts": [np.asarray(c, float) for c in (contacts or [])]})

    cands = []                                    # (total dist, edge, pad_a, pad_b)
    for ei, e in enumerate(edges):
        out = sorted(((j, float(np.hypot(*(np.asarray(pads[j].center) - e["mid"]))))
                      for j in range(len(pads))
                      if np.dot(np.asarray(pads[j].center) - e["mid"], e["normal"]) > 0),
                     key=lambda t: t[1])
        for ia in range(len(out)):
            for ib in range(ia + 1, len(out)):
                cands.append((out[ia][1] + out[ib][1], ei, out[ia][0], out[ib][0]))
    # NB no early failure when ``cands`` is empty: the two-sided pass below can still route a
    # pair split across the two faces (task 1). The near-pair loop simply runs zero times.
    cands.sort(key=lambda c: c[0])
    last = ("no edge has 2 pads on one side" if not cands
            else "could not route 2 leads to any pad pair without overlap")
    fallback = None                                # nearest bridging route -> etch if no
    #                                                clean pair exists (etch is a fallback)
    import time
    for _, ei, pa, pb in cands:
        if deadline is not None and time.time() > deadline and not force:
            return fail("generation timed out")
        if device_pads and not force:              # at most 1 pad shared with a device
            tol = 0.5 * max(pads[pa].bbox[2], pads[pa].bbox[3])
            pair_c = [tuple(pads[pa].center), tuple(pads[pb].center)]
            if any(_count_shared(pair_c, dev, tol) >= 2 for dev in device_pads):
                last = "every nearby pad pair would parallel-connect another device"
                _tr(pa, pb, "would parallel-connect another device"); continue
        # par_out is the outward (edge normal) direction; par_in points into the flake.
        # rot_deg tilts BOTH off the normal (they stay antiparallel); the anchor spacing
        # below stays along e["dir"], so only the contact/lead angle changes.
        e = edges[ei]; par_out = _rotate(e["normal"], rot_deg); par_in = -par_out
        uC = float(np.dot(cen - e["v1"], e["dir"]))
        u_near = uC - sp / 2.0; u_far = uC + sp / 2.0
        margin = wire_w + G / 2.0
        if min(u_near, u_far) < margin or max(u_near, u_far) > e["length"] - margin:
            last = f"triangle too narrow on edge (len={e['length']:.0f}px)"
            _tr(pa, pb, "edge too narrow for the contacts"); continue
        x_near = e["v1"] + u_near * e["dir"]; x_far = e["v1"] + u_far * e["dir"]

        span = max(float(np.dot(vv - x_near, par_in)) for vv in v)
        if not _contacts_cross(v, [x_near, x_far], par_in, W, span):
            last = f"rotation {rot_deg:g}deg pushes a contact off the flake"
            _tr(pa, pb, "rotation pushes a contact off the flake"); continue

        def proj(j):
            return float(np.dot(np.asarray(pads[j].center) - e["mid"], e["dir"]))
        if (proj(pa) > proj(pb)) == (u_near > u_far):
            pad_near, pad_far, used = pads[pa], pads[pb], [pa, pb]
        else:
            pad_near, pad_far, used = pads[pb], pads[pa], [pb, pa]

        stub = span + max(2 * W, 0.15 * span)     # parallel terminal: cross the flake + EXCEED it
        contacts = [offset_polyline(np.vstack([x_near + stub * par_in, x_near]), wire_w),
                    offset_polyline(np.vstack([x_far + stub * par_in, x_far]), wire_w)]
        pad_rects = [_inflate(pad_near.bbox, overhang_px), _inflate(pad_far.bbox, overhang_px)]
        extra = [[_rect_poly(pad_rects[0])], [_rect_poly(pad_rects[1])]]
        # A lead may only TERMINATE at its own pad — forbid it crossing any OTHER
        # detected pad (would short to it). The two target pads stay grouped with
        # their own lead via ``extra``; every other detected square is an obstacle.
        other_pad_obs = [_rect_poly(pads[k].bbox)
                         for k in range(len(pads)) if k not in (pa, pb)]
        specs = [{"anchor": x_near, "outDir": par_out, "pad": pad_near},
                 {"anchor": x_far, "outDir": par_out, "pad": pad_far}]
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                          obstacles=(list(obstacles or []) + other_pad_obs),
                                          clearance=max(wire_w, G), min_clearance=min_clearance,
                                          deadline=deadline, force=force)
        if msg:
            last = msg; _tr(pa, pb, msg, contacts); continue   # this pair fails -> try further pads
        leads = _taper_leads(routes, wire_w, wide_half)
        etch = bridge_check(leads) if bridge_check else []   # stray shorting material
        result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                  "etch": etch, "required_width": _parallel_required_width(2, W, G), "msg": ""}
        if not etch:
            _tr(pa, pb, "ok", contacts); return result   # bridge-free route -> always preferred
        if not etch_bridges:                       # etching off: reject, try further pads
            last = "stray material bridges the leads (parallel)"; continue
        if fallback is None:
            fallback = result                      # etch this short only if no clean pair

    # OPPOSITE SIDE (task 1): no clean pair with BOTH pads on one edge's near side. The two
    # contacts already cross the flake, so a lead can leave the far end too -- let each of the
    # two terminals take a pad on EITHER face. This is the fet2 twin of _gen_fetn's two-sided
    # pass, and it lets a 2-terminal FET use pads on OPPOSITE sides. Runs only here, after the
    # one-sided pairs above, so no device that routed before changes.
    def _try_pair_2s(x0, x1, ga, gb, e, par_out, par_in, stub, contacts):
        for used in ([ga, gb], [gb, ga]):          # which terminal takes which pad
            if device_pads and not force:
                tol = 0.5 * max(pads[used[0]].bbox[2], pads[used[0]].bbox[3])
                pair_c = [tuple(pads[used[0]].center), tuple(pads[used[1]].center)]
                if any(_count_shared(pair_c, dev, tol) >= 2 for dev in device_pads):
                    continue
            specs = []
            for a, j in zip((x0, x1), used):
                if np.dot(np.asarray(pads[j].center) - e["mid"], e["normal"]) > 0:
                    specs.append({"anchor": a, "outDir": par_out, "pad": pads[j]})   # near end
                else:
                    specs.append({"anchor": a + stub * par_in, "outDir": par_in,
                                  "pad": pads[j]})                                    # far end
            pad_rects = [_inflate(pads[j].bbox, overhang_px) for j in used]
            extra = [[_rect_poly(pr)] for pr in pad_rects]
            other = [_rect_poly(pads[k].bbox) for k in range(len(pads)) if k not in used]
            routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                              obstacles=(list(obstacles or []) + other),
                                              clearance=max(wire_w, G),
                                              min_clearance=min_clearance,
                                              deadline=deadline, force=force)
            if msg:
                continue
            leads = _taper_leads(routes, wire_w, wide_half)
            etch = bridge_check(leads) if bridge_check else []
            result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                      "etch": etch, "required_width": _parallel_required_width(2, W, G),
                      "msg": ""}
            if not etch:
                return result, None                # clean
            if etch_bridges:
                return None, result                # etch fallback candidate
        return None, None

    for ei, e in enumerate(edges):
        if deadline is not None and time.time() > deadline and not force:
            break
        far_g = [j for j in range(len(pads))
                 if np.dot(np.asarray(pads[j].center) - e["mid"], e["normal"]) < 0]
        if not far_g:                              # no far pads -> nothing new for this edge
            continue
        par_out = _rotate(e["normal"], rot_deg); par_in = -par_out
        uC = float(np.dot(cen - e["v1"], e["dir"]))
        u_near = uC - sp / 2.0; u_far = uC + sp / 2.0; margin = wire_w + G / 2.0
        if min(u_near, u_far) < margin or max(u_near, u_far) > e["length"] - margin:
            continue
        x0 = e["v1"] + u_near * e["dir"]; x1 = e["v1"] + u_far * e["dir"]
        span = max(float(np.dot(vv - x0, par_in)) for vv in v)
        if not _contacts_cross(v, [x0, x1], par_in, W, span):
            continue
        stub = span + max(2 * W, 0.15 * span)
        contacts = [offset_polyline(np.vstack([x0 + stub * par_in, x0]), wire_w),
                    offset_polyline(np.vstack([x1 + stub * par_in, x1]), wire_w)]
        mid = np.asarray(e["mid"], float)
        # every distinct pair with at least one FAR pad (near-near was tried above), nearest
        pairs = sorted(
            ((float(np.hypot(*(np.asarray(pads[a].center) - mid))
                     + np.hypot(*(np.asarray(pads[b].center) - mid))), a, b)
             for a in range(len(pads)) for b in range(a + 1, len(pads))
             if (a in far_g) or (b in far_g)),
            key=lambda t: t[0])
        for _, ga, gb in pairs:
            if deadline is not None and time.time() > deadline and not force:
                break
            clean, etchres = _try_pair_2s(x0, x1, ga, gb, e, par_out, par_in, stub, contacts)
            if clean is not None:
                return clean
            if fallback is None and etchres is not None:
                fallback = etchres

    if fallback is not None:                        #   turns up in a further pad pair
        return fallback
    return fail(last)

def _assign_monotonic(anchors, cand_us, cand_pts):
    """Order-preserving (non-crossing) assignment of N ordered contacts to N of the
    M >= N candidate pads. ``anchors`` are the N contact points (already ordered along
    the edge); ``cand_us`` is each candidate pad's edge-projection (used only to sort
    them left->right); ``cand_pts`` are the candidate pad centres. Returns the chosen
    candidate index per anchor (``len == N``) minimizing total anchor->pad distance
    **subject to the pads' edge-projections being non-decreasing** — a monotonic match
    between two sequences ordered on the same axis cannot cross, so the N leads fan out
    without crossing each other (leaving only WIDTH for ``_route_n`` to resolve). O(N*M)
    DP (sequence-alignment style). Returns ``None`` if fewer than N candidates."""
    N = len(anchors); M = len(cand_us)
    if M < N:
        return None
    order = sorted(range(M), key=lambda k: cand_us[k])       # pads left->right on edge
    pts = [np.asarray(cand_pts[k], float) for k in order]
    anc = [np.asarray(a, float) for a in anchors]
    INF = float("inf")
    dp = [[INF] * M for _ in range(N)]                       # dp[i][k]: anchor i -> sorted pad k
    par = [[-1] * M for _ in range(N)]
    for k in range(M):
        dp[0][k] = float(np.hypot(*(pts[k] - anc[0])))
    for i in range(1, N):
        best_prev = INF; best_j = -1
        for k in range(i, M):                                # need >= i pads before k
            if dp[i - 1][k - 1] < best_prev:                 # fold newest valid j = k-1
                best_prev = dp[i - 1][k - 1]; best_j = k - 1
            if best_prev < INF:
                dp[i][k] = best_prev + float(np.hypot(*(pts[k] - anc[i])))
                par[i][k] = best_j
    endk = min(range(N - 1, M), key=lambda k: dp[N - 1][k], default=-1)
    if endk < 0 or dp[N - 1][endk] == INF:
        return None
    chosen = [0] * N; k = endk
    for i in range(N - 1, -1, -1):
        chosen[i] = order[k]; k = par[i][k]
    return chosen

def _fetn_channel_rect(v, e, anchors, channel_w):
    """Rectangular ETCH-protect channel for the parallel FET: etch the triangular flake into
    a fixed-width bar so the channel width (perpendicular to current flow) is UNIFORM under
    all N contacts. The bar's long axis is the contact edge ``e``; it spans the N contacts
    (from the first to the last, + a half-pitch margin) and extends ``channel_w`` px inward
    (the fixed width). ``channel_w`` is clamped to what the triangle actually offers at the
    two ends (the flake is concave, so the ends bind), so the kept rectangle always fits
    inside the flake. Returns the 4-corner poly (``[col,row]``) or None if nothing usable
    fits. Everything else in the flake footprint is etched away."""
    from .geometry import line_segment_intersect
    v = np.asarray(v, float)
    d = np.asarray(e["dir"], float); v1 = np.asarray(e["v1"], float)
    n_in = -np.asarray(e["normal"], float)          # edge-aligned inward (not the tilt)
    us = sorted(float(np.dot(np.asarray(a, float) - v1, d)) for a in anchors)
    pitch = (us[-1] - us[0]) / max(1, len(us) - 1)
    m = 0.5 * pitch                                 # extend a half-pitch past the end contacts
    u_lo = max(0.0, us[0] - m); u_hi = min(e["length"], us[-1] + m)

    def depth(u):                                   # inward extent of the flake at edge-pos u
        P = v1 + u * d; best = None
        for i in range(3):
            x = line_segment_intersect(P, n_in, v[i], v[(i + 1) % 3])
            if x is None:
                continue
            t = float(np.dot(x - P, n_in))
            if t > 1e-6 and (best is None or t < best):
                best = t
        return best if best is not None else 0.0

    cw = min(float(channel_w), depth(u_lo), depth(u_hi))
    if cw < max(2.0, 0.25 * float(channel_w)):      # too little material to form a bar here
        return None
    p_lo = v1 + u_lo * d; p_hi = v1 + u_hi * d
    return np.array([p_lo, p_hi, p_hi + cw * n_in, p_lo + cw * n_in], float)

def _assign_candidates(anchors, cand_us, cand_pts, n):
    """Yield several non-crossing (monotonic) pad-subset assignments for the N ordered
    contacts, best-first, so ``_gen_fetn`` can try more than the single min-length match:
      1. **min total lead length** (the optimal non-crossing DP, ``_assign_monotonic``);
      2. **maximally spread** -- N pads evenly spaced among the M sorted outward pads, so
         the target directions DIVERGE and the leads bunch less near a tiny flake (the
         min-length subset tends to cluster the nearest pads, forcing an acute fan);
      3. left- and right-shifted contiguous windows of N adjacent pads (alternate spreads).
    Each item is a list of N candidate indices (into ``cand_us``/``cand_pts``), monotonic
    in edge-projection (=> the leads can't cross). De-duped, so a degenerate case that
    collapses to the same pick isn't retried."""
    out, seen = [], set()

    def emit(pick):
        if pick is not None and len(pick) == n:
            key = tuple(pick)
            if len(set(pick)) == n and key not in seen:
                seen.add(key); out.append(list(pick))

    emit(_assign_monotonic(anchors, cand_us, cand_pts))
    M = len(cand_us)
    if M >= n:
        order = sorted(range(M), key=lambda k: cand_us[k])         # pads left->right
        idx = sorted(set(np.linspace(0, M - 1, n).round().astype(int)))
        if len(idx) == n:
            emit([order[k] for k in idx])                          # maximally spread
        for start in (0, M - n):                                   # extreme contiguous windows
            emit([order[start + k] for k in range(n)])
    return out

def _split_two_sided(anchors, near_us, near_pts, far_us, far_pts):
    """Assign each of the N ordered contacts to the NEAR side (its lead leaves the edge) or
    the FAR side (its lead leaves the far end of the SAME contact stripe, out the opposite
    side of the flake), then match each side monotonically to a pad on that side.

    Returns ``(near_map, far_map)`` -- each ``{anchor_index: local_pad_index}`` into the
    respective pad list -- or ``None`` if the pads cannot seat all N. Non-crossing by
    construction: the two sides are on opposite faces of the flake, so their leads cannot
    cross each other; and each side's match is order-preserving (:func:`_assign_monotonic`
    on an ordered subsequence of the anchors), so a side's own leads cannot cross.

    Each contact prefers the side whose nearest pad is closer; the strongest preferences are
    seated first, so a contact with a clear side wins its pad before an indifferent one takes
    it. A pad lies strictly on one side of the edge, so the two pad sets are disjoint and the
    chosen pads are distinct."""
    n = len(anchors)

    def _nearest_d(a, pts):
        if not len(pts):
            return np.inf
        return float(min(np.hypot(*(np.asarray(p, float) - a)) for p in pts))

    prefs = [(i, _nearest_d(anchors[i], near_pts), _nearest_d(anchors[i], far_pts))
             for i in range(n)]
    cap_near, cap_far = len(near_pts), len(far_pts)
    if cap_near + cap_far < n:
        return None
    side = {}
    nn = nf = 0
    for i, dn, df in sorted(prefs, key=lambda t: -abs(t[1] - t[2])):
        want_near = dn <= df
        if want_near and nn < cap_near:
            side[i] = 0; nn += 1
        elif (not want_near) and nf < cap_far:
            side[i] = 1; nf += 1
        elif nn < cap_near:                          # preferred side full -> take the other
            side[i] = 0; nn += 1
        elif nf < cap_far:
            side[i] = 1; nf += 1
        else:
            return None
    near_terms = [i for i in range(n) if side[i] == 0]
    far_terms = [i for i in range(n) if side[i] == 1]
    near_pick = _assign_monotonic([anchors[i] for i in near_terms], near_us, near_pts) \
        if near_terms else []
    far_pick = _assign_monotonic([anchors[i] for i in far_terms], far_us, far_pts) \
        if far_terms else []
    if (near_terms and near_pick is None) or (far_terms and far_pick is None):
        return None
    near_map = {near_terms[k]: near_pick[k] for k in range(len(near_terms))}
    far_map = {far_terms[k]: far_pick[k] for k in range(len(far_terms))}
    return near_map, far_map


def _gen_fetn(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """N-terminal PARALLEL FET / TLM ladder (generalises `_gen_fet2` to N): N equally-
    spaced parallel contacts along ONE edge (spacing G, centred on the flake), each
    routed to a distinct outward pad via a **non-crossing (monotonic) assignment** that
    minimizes total lead length. Needs >= N pads outward of an edge. ``etch_bridges``:
    keep a route whose leads are shorted by stray material and emit an etch mask instead
    of rejecting it (see ``_gen_fet2``)."""
    from .geometry import offset_polyline
    import time
    v = np.asarray(v, float); cen = v.mean(0)
    W = wire_px; wire_w = W / 2.0; G = gap_px; sp = W + G
    n = max(2, int(round(n_terminals)))
    edges = _triangle_edges(v)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "channel": [], "msg": m}

    edge_opts = []                                 # edges with >= n pads on ONE side
    edge_far = {}                                   # ei -> far-side pads (opposite the edge)
    two_ok = False                                  # any edge reaches n using BOTH sides?
    for ei, e in enumerate(edges):
        mid = np.asarray(e["mid"], float)
        def _side(sgn):
            return sorted(((j, float(np.hypot(*(np.asarray(pads[j].center) - mid))))
                           for j in range(len(pads))
                           if sgn * np.dot(np.asarray(pads[j].center) - mid, e["normal"]) > 0),
                          key=lambda t: t[1])
        near = _side(1.0); far = _side(-1.0)
        edge_far[ei] = [j for j, _ in far]
        if len(near) >= n:
            edge_opts.append((sum(d for _, d in near[:n]), ei, [j for j, _ in near]))
        elif len(near) + len(far) >= n:
            # Not enough on one side, but the contacts already cross the flake, so leads can
            # leave the far end too (task 1). Keep the edge for the two-sided escalation with
            # whatever near pads it has (may be empty).
            edge_opts.append((sum(d for _, d in near) + 1e6, ei, [j for j, _ in near]))
            two_ok = True
    if not edge_opts:
        return fail(f"no edge has {n} pads reachable (need {n}, either side)")
    edge_opts.sort(key=lambda t: t[0])             # true one-side edges first (cost < 1e6)
    last = f"could not route {n} parallel leads without overlap"
    fallback = [None]                              # nearest bridging route -> etch if none clean
    margin = wire_w + G / 2.0

    def _try(anchors, used, e, par_out, par_in, span):
        """Build + route one N-lead candidate. Returns (result_or_None, msg). A material
        bridge is not fatal -- it's stashed as the etch fallback (see ``_gen_fet2``)."""
        if device_pads and not force:
            tol = 0.5 * max(pads[used[0]].bbox[2], pads[used[0]].bbox[3])
            uc_c = [tuple(pads[j].center) for j in used]
            if any(_count_shared(uc_c, dev, tol) >= 2 for dev in device_pads):
                return None, "would parallel-connect another device (shares 2+ pads)"
        # Etch channel first so the contacts can be CONFINED to it: when we etch the flake
        # into a fixed-width bar, the contacts must stay ON the kept material (not overhang
        # into the etched-away region). Build the bar, then shorten each contact to the bar's
        # (clamped) width; with no etch, contacts cross + exceed the flake as before.
        channel = []
        stub = span + max(2 * W, 0.15 * span)      # parallel terminals cross the flake + EXCEED it
        if channel_w and channel_w > 0:            # (unless etching to a fixed-width bar -> span it)
            ch = _fetn_channel_rect(v, e, anchors, channel_w)   # then span the KEPT bar instead
            if ch is not None:
                channel = [ch]
                stub = float(np.hypot(*(np.asarray(ch)[3] - np.asarray(ch)[0])))  # bar width
        contacts = [offset_polyline(np.vstack([a + stub * par_in, a]), wire_w) for a in anchors]
        pad_rects = [_inflate(pads[j].bbox, overhang_px) for j in used]
        extra = [[_rect_poly(pr)] for pr in pad_rects]
        other_pad_obs = [_rect_poly(pads[k].bbox)
                         for k in range(len(pads)) if k not in used]
        specs = [{"anchor": a, "outDir": par_out, "pad": pads[j]}
                 for a, j in zip(anchors, used)]
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                          obstacles=(list(obstacles or []) + other_pad_obs),
                                          clearance=max(wire_w, G), min_clearance=min_clearance,
                                          deadline=deadline, direct=True, force=force)
        if msg:
            return None, msg
        leads = _taper_leads(routes, wire_w, wide_half)
        etch = bridge_check(leads) if bridge_check else []
        result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                  "etch": etch, "channel": channel,
                  "required_width": _parallel_required_width(n, W, G), "msg": ""}
        if not etch:
            return result, ""                      # bridge-free route -> preferred
        if not etch_bridges:
            return None, "stray material bridges parallel leads"
        if fallback[0] is None:
            fallback[0] = result                   # etch only if no clean edge/assignment
        return None, "stray material bridges parallel leads"

    # Per-edge routing context, best edge first. SPREAD-CONTACTS: the base pitch is G+W
    # (contacts packed on a tiny flake -> leads emanate from ~one point and must fan >90deg
    # -> mutual overlap); widening the pitch spreads the anchors along the edge so leads
    # start further apart and diverge more easily. Pitch is capped so all N contacts still
    # fit the edge (with margin).
    ctxs = []
    for _, ei, out_pads in edge_opts:
        e = edges[ei]; par_out = _rotate(e["normal"], rot_deg); par_in = -par_out
        max_pitch = (e["length"] - 2.0 * margin) / (n - 1) if n > 1 else e["length"]
        if max_pitch < sp:
            last = f"triangle too narrow on edge for {n} contacts (len={e['length']:.0f}px)"
            continue
        pitches = [sp]
        for pf in _FETN_PITCH_FACTORS:
            p = sp * pf
            if p <= max_pitch and p > pitches[-1] * 1.05:
                pitches.append(p)
        if max_pitch > pitches[-1] * 1.05:
            pitches.append(max_pitch)              # the widest the edge allows
        far_pads = edge_far.get(ei, [])
        ctxs.append(dict(
            e=e, par_out=par_out, par_in=par_in, out_pads=out_pads, pitches=pitches,
            uC=float(np.dot(cen - e["v1"], e["dir"])),
            cand_us=[float(np.dot(np.asarray(pads[j].center) - e["v1"], e["dir"])) for j in out_pads],
            cand_pts=[np.asarray(pads[j].center, float) for j in out_pads],
            far_pads=far_pads,
            far_us=[float(np.dot(np.asarray(pads[j].center) - e["v1"], e["dir"])) for j in far_pads],
            far_pts=[np.asarray(pads[j].center, float) for j in far_pads]))
    if not ctxs:
        return fail(last)

    def _attempt(ctx, sp_eff, pick_slice):
        """Route this edge at pitch ``sp_eff`` trying the assignments in ``pick_slice``
        (indices into the candidate list). Returns a result dict or None; sets ``last``.
        rot_deg tilts contacts/leads off the edge normal (both stay antiparallel); the
        anchor spacing stays along e["dir"]."""
        nonlocal last
        e = ctx["e"]
        us = [ctx["uC"] + (i - (n - 1) / 2.0) * sp_eff for i in range(n)]
        if min(us) < margin or max(us) > e["length"] - margin:
            return None
        anchors = [e["v1"] + u * e["dir"] for u in us]
        span = max(max(float(np.dot(vv - a, ctx["par_in"])) for vv in v) for a in anchors)
        if not _contacts_cross(v, anchors, ctx["par_in"], W, span):
            last = f"rotation {rot_deg:g}deg pushes a contact off the flake"; return None
        picks = _assign_candidates(anchors, ctx["cand_us"], ctx["cand_pts"], n)
        if not picks:
            last = f"not enough distinct pads for {n} contacts on this edge"; return None
        for pi in pick_slice:
            if pi >= len(picks):
                continue
            used = [ctx["out_pads"][c] for c in picks[pi]]   # pad per anchor, in anchor order
            result, msg = _try(anchors, used, e, ctx["par_out"], ctx["par_in"], span)
            if result is not None:
                return result
            last = msg
        return None

    def _try_two_sided(anchors, near_map, far_map, near_g, far_g, e, par_out, par_in, span):
        """Route the N contacts with each lead leaving whichever SIDE of the flake its pad is
        on (task 1). ``near_map`` / ``far_map`` are ``{anchor_index: local pad index}`` into
        ``near_g`` / ``far_g`` (global pad indices). A near lead leaves the edge end of the
        contact stripe (``a``, ``par_out``); a far lead leaves the OTHER end (``a + stub*par_in``,
        ``par_in``) -- metal that already exists, since the contact crosses the whole flake."""
        stub = span + max(2 * W, 0.15 * span)
        contacts = [offset_polyline(np.vstack([a + stub * par_in, a]), wire_w) for a in anchors]
        specs, used = [], []
        for i, a in enumerate(anchors):
            if i in near_map:
                j = near_g[near_map[i]]
                specs.append({"anchor": a, "outDir": par_out, "pad": pads[j]})
            else:
                j = far_g[far_map[i]]
                specs.append({"anchor": a + stub * par_in, "outDir": par_in, "pad": pads[j]})
            used.append(j)
        if device_pads and not force:
            tol = 0.5 * max(pads[used[0]].bbox[2], pads[used[0]].bbox[3])
            uc_c = [tuple(pads[j].center) for j in used]
            if any(_count_shared(uc_c, dev, tol) >= 2 for dev in device_pads):
                return None, "would parallel-connect another device (shares 2+ pads)"
        pad_rects = [_inflate(pads[j].bbox, overhang_px) for j in used]
        extra = [[_rect_poly(pr)] for pr in pad_rects]
        other_pad_obs = [_rect_poly(pads[k].bbox)
                         for k in range(len(pads)) if k not in used]
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                          obstacles=(list(obstacles or []) + other_pad_obs),
                                          clearance=max(wire_w, G), min_clearance=min_clearance,
                                          deadline=deadline, direct=True, force=force)
        if msg:
            return None, msg
        leads = _taper_leads(routes, wire_w, wide_half)
        etch = bridge_check(leads) if bridge_check else []
        result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                  "etch": etch, "channel": [],
                  "required_width": _parallel_required_width(n, W, G), "msg": ""}
        if not etch:
            return result, ""
        if not etch_bridges:
            return None, "stray material bridges parallel leads"
        if fallback[0] is None:
            fallback[0] = result
        return None, "stray material bridges parallel leads"

    def _attempt_two_sided(ctx, sp_eff):
        """Task 1: let leads leave BOTH sides of the flake so pads on either side are usable
        -- the case an 8-pad-around layout needs, where one-side routing strands half of them.
        Runs only as an escalation, so a device that routed one-sided is unchanged."""
        nonlocal last
        e = ctx["e"]
        us = [ctx["uC"] + (i - (n - 1) / 2.0) * sp_eff for i in range(n)]
        if min(us) < margin or max(us) > e["length"] - margin:
            return None
        anchors = [e["v1"] + u * e["dir"] for u in us]
        span = max(max(float(np.dot(vv - a, ctx["par_in"])) for vv in v) for a in anchors)
        if not _contacts_cross(v, anchors, ctx["par_in"], W, span):
            return None
        split = _split_two_sided(anchors, ctx["cand_us"], ctx["cand_pts"],
                                 ctx["far_us"], ctx["far_pts"])
        if split is None:
            last = f"not enough pads on either side for {n} contacts"; return None
        near_map, far_map = split
        result, msg = _try_two_sided(anchors, near_map, far_map, ctx["out_pads"],
                                     ctx["far_pads"], e, ctx["par_out"], ctx["par_in"], span)
        if result is not None:
            return result
        last = msg
        return None

    # Phase 1 (CHEAP, fast path == the old behaviour): every edge's base pitch + the
    # min-length assignment. Kept as a separate first pass so a flake solvable by ANY edge's
    # cheap plan is solved before we spend the (bounded) time budget escalating a hopeless
    # edge -- otherwise fully escalating edge 0 could exhaust a deadline before reaching the
    # edge that routes.
    for ctx in ctxs:
        if deadline is not None and time.time() > deadline and not force:
            # Under Force, do NOT bail on the deadline here: the cheap attempt below reaches
            # _route_n's force fallback, which builds each lead directly (no search) and is the
            # whole point of Force. Bailing here was a second copy of the task-3 bug -- Force
            # skipped in exactly the crowded/slow layouts it exists for.
            return fail("generation timed out")
        r = _attempt(ctx, ctx["pitches"][0], range(0, 1))
        if r is not None:
            return r
    # Phase 2 (ESCALATE): only when no cheap plan worked. Base pitch with the alternate
    # (spread) assignments, then each wider pitch with all assignments.
    for ctx in ctxs:
        if deadline is not None and time.time() > deadline:
            break
        for idx, sp_eff in enumerate(ctx["pitches"]):
            if deadline is not None and time.time() > deadline:
                break
            r = _attempt(ctx, sp_eff, range(1, 99) if idx == 0 else range(0, 99))
            if r is not None:
                return r
    # Phase 3 (OPPOSITE SIDE): one side could not seat all N leads. Let each lead leave the
    # side its pad is on -- the contacts already cross the whole flake, so the far end is
    # metal that exists. Runs last, so every one-sided device above is untouched; reached
    # both when only a split layout qualified (``two_ok``) and when a one-sided layout simply
    # would not route.
    for ctx in ctxs:
        if deadline is not None and time.time() > deadline:
            break
        for sp_eff in ctx["pitches"]:
            if deadline is not None and time.time() > deadline:
                break
            r = _attempt_two_sided(ctx, sp_eff)
            if r is not None:
                return r
    if fallback[0] is not None:
        return fallback[0]
    return fail(last)

def _gen_hall(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
              device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
              rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
              hall_spacing=None, force=False, min_clearance=None, trace=None, frac=(0.30, 0.70)):
    """Hall bar: 1 longitudinal pair (current) + 2 transverse pairs (Hall voltage)
    = 6 electrodes along the flake's longest-edge axis; each greedily routed to its
    nearest unused outward pad, gradually widening, guaranteed not to touch."""
    from .geometry import offset_polyline, polygons_overlap
    v = np.asarray(v, float); cen = v.mean(0); W = wire_px; wire_w = W / 2.0
    edges = _triangle_edges(v)
    le = max(edges, key=lambda e: e["length"])
    axis = le["dir"]; trans = np.array([-axis[1], axis[0]])
    us = [float(np.dot(vv - cen, axis)) for vv in v]
    ws = [float(np.dot(vv - cen, trans)) for vv in v]
    umin, umax = min(us), max(us); wmin, wmax = min(ws), max(ws)
    L = umax - umin; Wd = max(wmax - wmin, W * 3)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}

    # Contact depths: 0.6/0.8 of the transverse extent is the DESIRED penetration, but two
    # contacts that meet inside the flake galvanically short their terminals -- a shorted
    # V+/V- pair still routes, still exports, and produces a "Hall voltage" that is a
    # measurement of the metal. Uncapped, 0.8*Wd from BOTH faces at the same station always
    # overlaps (1.6*Wd > Wd, on every flake), so cap each depth to keep at least ``clr`` of
    # bare flake between facing stripes and clear of the probe stations, and refuse when no
    # usable depth remains.
    #
    # NB the two constants are NOT equivalent survivors of this cap:
    #   * 0.6 still binds -- it is the answer whenever Wd <= 0.5*L (aspect >= 2:1, the regime a
    #     Hall bar is actually for), so elongated flakes keep the original longitudinal depth.
    #   * 0.8 can NEVER bind. (Wd - clr)/2 < 0.5*Wd < 0.8*Wd for every flake and every clr, so
    #     the transverse depth is always "midline minus a gap". Two probes facing each other
    #     across a width Wd cannot each be 0.8*Wd deep, at any aspect ratio -- so 0.8 is kept
    #     only as a record of the intended penetration, not as a reachable value. That it is
    #     unreachable *by construction* is the tell that the original spec meant something
    #     else here (staggered +/- stations, or a fraction of a half-width, not the full one).
    # MATLAB parity for this is UNVERIFIED: the frozen reference (auto_pattern) is only
    # reachable from the rig/Nanyte profile and no .m source is vendored here, so the intent
    # behind 0.6/0.8 could not be checked. Re-check there before re-tuning these.
    clr = max(gap_px, wire_w)
    fmin, fmax = min(frac), max(frac)
    d_long = min(Wd * 0.6, (L - clr) / 2.0,
                 fmin * L - wire_w - clr,             # stop short of the first probe station
                 (1.0 - fmax) * L - wire_w - clr)     # ...and of the last, from the far end
    d_trans = min(Wd * 0.8, (Wd - clr) / 2.0)         # facing probes stop clear of the middle
    if d_long < wire_w or d_trans < wire_w:
        return fail("flake too small for non-overlapping Hall contacts")

    specs0, contacts = [], []

    def add(anchor, outdir, depth):
        specs0.append((np.asarray(anchor, float), np.asarray(outdir, float)))
        inner = anchor - depth * np.asarray(outdir, float)
        contacts.append(offset_polyline(np.vstack([inner, anchor]), wire_w))

    # Roles follow the order these are built in, which is the order they are returned in.
    # The sign is GEOMETRIC, not electrical: '-' is the -axis end / the -transverse side,
    # '+' the other. The tool does not choose which way current flows, but which SIDE a
    # transverse probe sits on does set the sign of the Hall voltage, so the pair must stay
    # distinguishable once the chip is off the stage.
    roles = ["I-", "I+"] + [f"V{n}{s}" for n in range(1, len(frac) + 1) for s in ("+", "-")]

    add(cen + umin * axis, -axis, d_long)        # longitudinal ends (current)
    add(cen + umax * axis, axis, d_long)
    for f in frac:                               # transverse probes (Hall voltage)
        base = cen + (umin + f * L) * axis
        add(base + wmax * trans, trans, d_trans)
        add(base + wmin * trans, -trans, d_trans)

    # Belt and braces: the caps above cover the default layout, but ``frac`` is caller-set
    # (two stations closer than a wire width would still collide), so verify pairwise and
    # refuse rather than ship a short.
    for i in range(len(contacts)):
        for j in range(i + 1, len(contacts)):
            if (contacts[i] is None or contacts[j] is None
                    or polygons_overlap(contacts[i], contacts[j], 0.0)):
                return fail("Hall contacts would overlap on this flake")

    # GLOBAL min-length matching (non-crossing) instead of the old per-contact nearest greedy.
    asg = _assign_star([a for a, _ in specs0], [o for _, o in specs0], pads)
    if asg is None:
        return fail("not enough well-placed pads for a 6-terminal Hall bar")
    used, specs, pad_rects = [], [], []
    for (anchor, outdir), j in zip(specs0, asg):
        used.append(j)
        specs.append({"anchor": anchor, "outDir": outdir, "pad": pads[j]})
        pad_rects.append(_inflate(pads[j].bbox, overhang_px))
    # Route each of the 6 leads AROUND any pad it isn't connecting to (no short); fall back to
    # lead-vs-lead only if the transverse pads are too close to fully clear.
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline, hard=False,
                                                  force=force, clearance=max(wire_w, gap_px),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    return {"contacts": contacts, "leads": leads, "pads": pad_rects,
            "used": used, "roles": roles, "etch": [], "msg": ""}

def _bbox_exposure(v, extra=(), margin=8.0):
    """A large-area etch EXPOSURE rectangle: the bounding box of ``v`` (plus any ``extra``
    polys -- stray shorting components, or the device's own electrodes) grown by ``margin`` px.

    Etching this region **minus** the keep shapes (``channel``) in ONE exposure both SHAPES the
    device (removes flake material outside the keep) and clears parallel-connecting stray
    material -- the keep shape is left UNEXPOSED as a hole. There is no polygon clipper here
    and none is needed: the mask is ``exposure(dt1) - keep(dt0)``, which ``gdsexport`` encodes
    as two datatypes on the etch layer. Returns a single closed ``[col,row]`` rectangle."""
    pts = [np.asarray(v, float)]
    for p in extra:
        if p is not None and len(p) >= 2:
            pts.append(np.asarray(p, float))
    P = np.vstack(pts)
    x0 = float(P[:, 0].min()) - margin; x1 = float(P[:, 0].max()) + margin
    y0 = float(P[:, 1].min()) - margin; y1 = float(P[:, 1].max()) + margin
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)

# ---------------------------------------------------------------- etch-shape hook
#
# An "etched" device = a KEEP shape cut out of the flake by an etch + metal contacts routed
# from that shape to the pads. Every such device differs ONLY in the geometry it fits inside
# the flake, so each one is just a fitter here: a function ``(v, ctx) -> shape dict`` (see
# ``hallbar.py`` for the dict: ``protect`` = polys to KEEP, ``contacts`` = the terminals).
# ``_gen_etched`` then does the shared work (pad assignment, routing, taper, exposure) for
# any of them. To ADD a shape: write ``fit_<x>_in_triangle`` in hallbar.py, add a ``_shape_x``
# adapter, and register it below -- nothing else in the pipeline changes.
#
# ``ctx`` carries: ``W`` (wire px), ``margin`` (px to stay inside the flake), ``channel_w``
# (the GUI's channel-width control, used as the default channel width where a shape has one),
# ``n_terminals`` / ``hall_pairs`` / ``hall_spacing`` (legacy scalars), and ``params`` =
# the caller's ``shape_params`` dict (per-shape geometry overrides; all optional -- anything
# left out is auto-fitted to the largest that fits).

def _mw(ctx):
    """``min_width`` as kwargs, or nothing -- each fitter keeps its OWN default floor (8 px
    for the bars, 6 for the cross/Corbino), so an unset field must not flatten them to one."""
    v = ctx["params"].get("min_width")
    return {} if v is None else {"min_width": float(v)}


def _shape_hallbar(v, ctx):
    from . import hallbar
    p = ctx["params"]
    if ctx["hall_pairs"] is not None:
        n_pairs = max(1, int(round(ctx["hall_pairs"])))     # N transverse voltage-probe pairs
    else:
        n_pairs = 2 if int(round(ctx["n_terminals"])) >= 6 else 1      # legacy fallback
    return hallbar.fit_hall_bar_in_triangle(
        v, n_pairs=n_pairs, aspect=float(p.get("aspect", 3.0)), margin=ctx["margin"],
        arm_spacing=ctx["hall_spacing"],
        width=p.get("width"), length=p.get("length"),
        arm_len=p.get("arm_len"), arm_w=p.get("arm_w"), **_mw(ctx))


def _shape_rect_bar(v, ctx):
    p = ctx["params"]
    from . import hallbar
    # Voltage taps: the edge gap comes from the routing gap (``ctx["gap"]``, the same G the
    # N-term FET spaces its contacts by) and the tap width from the wire width -- so a
    # rectangle bar's taps space exactly like an fetn's contacts. n_terminals == 2 keeps the
    # plain 2-terminal bar.
    return hallbar.fit_rect_bar_in_triangle(
        v, width=p.get("width", ctx["channel_w"]), length=p.get("length"),
        aspect=float(p.get("aspect", 3.0)), margin=ctx["margin"],
        n_terminals=int(round(ctx.get("n_terminals", 2) or 2)),
        tap_w=ctx.get("W"), tap_gap=ctx.get("gap"), **_mw(ctx))


def _shape_cross(v, ctx):
    p = ctx["params"]
    from . import hallbar
    return hallbar.fit_cross_in_triangle(
        v, arm_len=p.get("arm_len", p.get("length")),
        arm_w=p.get("arm_w", ctx["channel_w"]), margin=ctx["margin"], **_mw(ctx))


def _shape_ribbon(v, ctx):
    p = ctx["params"]
    from . import hallbar
    return hallbar.fit_ribbon_in_triangle(
        v, width=p.get("width", ctx["channel_w"]), length=p.get("length"),
        neck_w=p.get("neck_w"), neck_len=p.get("neck_len"),
        aspect=float(p.get("aspect", 3.0)), margin=ctx["margin"], **_mw(ctx))


def _shape_corbino(v, ctx):
    p = ctx["params"]
    from . import hallbar
    return hallbar.fit_corbino_in_triangle(
        v, r_out=p.get("r_out"), r_in=p.get("r_in"),
        slot_deg=float(p.get("slot_deg", 26.0)), margin=ctx["margin"], **_mw(ctx))


def _aim_corbino(v, ctx, g, pad_centers):
    """Re-cut the Corbino's escape slot to point at the pad its INNER contact was actually
    assigned (contact 0). The slot is where the inner lead leaves over bare substrate; aimed
    anywhere else, that lead crosses the kept ring and shorts the device -- the fit can't know
    the pad, so it guesses, and this corrects the guess once the assignment is known."""
    from . import hallbar
    if not pad_centers:
        return None
    d = np.asarray(pad_centers[0], float) - np.asarray(g["center"], float)
    n = float(np.hypot(*d))
    if n < 1e-6:
        return None
    p = ctx["params"]
    return hallbar.fit_corbino_in_triangle(
        v, r_out=p.get("r_out"), r_in=p.get("r_in"),
        slot_deg=float(p.get("slot_deg", 26.0)), margin=ctx["margin"], escape_dir=d / n)


# name -> {fit, label, fail, hard[, aim][, lead_clear_keep]}.
#   ``hard``            a lead may never cross a pad it isn't connecting to. Every etched
#                       device is a precision measurement -- a pad short is fatal, not
#                       cosmetic -- so all of them fail honestly rather than fall back to a
#                       grazing route (as ``_gen_hall`` does).
#   ``fail``            message when the flake can't host the shape.
#   ``aim``             optional ``(v, ctx, g, pad_centers) -> g'``: re-fit once the pad
#                       assignment is known, for a shape whose geometry depends on where its
#                       leads must go (the Corbino's escape slot).
#   ``lead_clear_keep`` verify no lead crosses the KEEP material. Only for shapes whose leads
#                       can re-enter it: the others anchor at the shape's outer extremities
#                       and leave outward, and their contacts overlap the keep by design.
#   ``convex``          the fitter accepts a convex N-gon, so it is inscribed inside the flake's
#                       convex hull (task C) rather than its enclosing triangle. Set for the
#                       bars; NOT the cross/Corbino, which centre on the triangle
#                       incentre/inradius (no N-gon form yet).
ETCH_SHAPES = {
    "hallbar": {"fit": _shape_hallbar, "label": "Hall bar", "hard": True, "convex": True,
                "fail": "flake too small/narrow for a Hall bar (needs a large area)"},
    "rect_bar": {"fit": _shape_rect_bar, "label": "rectangle bar", "hard": True, "convex": True,
                 "fail": "flake too small/narrow for a rectangle bar of that width/length"},
    "cross": {"fit": _shape_cross, "label": "van der Pauw cross", "hard": True,
              "fail": "flake too small for a van der Pauw cross (needs room in 4 directions)"},
    "ribbon": {"fit": _shape_ribbon, "label": "nanoribbon", "hard": True, "convex": True,
               "fail": "flake too small/narrow for a nanoribbon of that width/neck"},
    "corbino": {"fit": _shape_corbino, "label": "Corbino disc", "hard": True,
                "aim": _aim_corbino, "lead_clear_keep": True,
                "fail": "flake too small for a Corbino disc (needs a large inscribed circle)"},
}


#: The keep shape is fitted inside the TRIANGLE PROXY. For an irregular flake that proxy is
#: the *enclosing* triangle -- a superset of the real material -- so a channel can be
#: geometrically valid inside it yet etched over bare substrate: a dead device that looks
#: right in the overlay. When the caller supplies the traced ``outline``, the keep shape must
#: sit at least this fraction on real material, or the fit is refused (task A). ``force``
#: overrides, like the other hard etched-shape checks.
_MIN_KEEP_ON_MATERIAL = 0.90


def _keep_on_material_frac(keep_polys, outline):
    """Fraction of the keep shape's area (union of ``keep_polys``) that lies inside the traced
    material ``outline``. Rasterised on the keep shape's OWN bbox -- small, since a keep shape
    is device-sized -- because a polygon-area test ignores holes and a concave outline has
    them. Returns 1.0 when there is nothing to test (no keep shape, or no outline)."""
    keeps = [np.asarray(p, float) for p in (keep_polys or [])
             if p is not None and len(p) >= 3]
    if not keeps or outline is None:
        return 1.0
    outline = np.asarray(outline, float)
    if len(outline) < 3:
        return 1.0
    allk = np.vstack(keeps)
    x0 = int(np.floor(allk[:, 0].min())); y0 = int(np.floor(allk[:, 1].min()))
    x1 = int(np.ceil(allk[:, 0].max())); y1 = int(np.ceil(allk[:, 1].max()))
    Wg = max(1, x1 - x0 + 1); Hg = max(1, y1 - y0 + 1)
    step = 1
    while (Wg // step) * (Hg // step) > 2_000_000:      # cap the raster; keep shapes are small
        step += 1
    from skimage.draw import polygon as _sk_poly
    gh = max(1, Hg // step); gw = max(1, Wg // step)

    def _mask(polys):
        m = np.zeros((gh, gw), bool)
        for p in polys:
            rr, cc = _sk_poly((p[:, 1] - y0) / step, (p[:, 0] - x0) / step, shape=(gh, gw))
            m[rr, cc] = True
        return m

    keepm = _mask(keeps)
    k = int(keepm.sum())
    if k == 0:
        return 1.0
    return float((keepm & _mask([outline])).sum()) / k


def _gen_etched(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
                device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
                rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
                hall_spacing=None, force=False, min_clearance=None, trace=None,
                shape="hallbar", shape_params=None, outline=None):
    """Generate any ETCHED device (see ``ETCH_SHAPES``): fit ``shape`` inside the flake, emit
    its **channel** (the 2D material to KEEP -- everything else in the flake is etched away),
    and route each of its contacts out to a distinct pad. Unlike the plain metal patterns
    (``_gen_fet2`` / ``_gen_hall``), this reshapes the material.

    ``shape_params`` (dict) overrides that shape's geometry (e.g. ``{"width": 20,
    "length": 90}`` for a rectangle bar); anything omitted is auto-fitted. Pad assignment is
    the GLOBAL min-length matching (non-crossing) and every lead is routed AROUND the pads it
    isn't connecting to. Returns the standard result dict (+ ``channel`` / ``exposure``)."""
    from .geometry import offset_polyline
    v = np.asarray(v, float); W = max(0.5, wire_px); wire_w = W / 2.0
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "channel": [], "exposure": [], "msg": m}
    spec = ETCH_SHAPES.get(shape)
    if spec is None:
        return fail(f"unknown etch shape '{shape}'")
    # ``margin`` is the clearance the keep shape holds to the flake edge. It defaults to
    # 1.5x the wire width but is a real process parameter, so shape_params may pin it; done
    # HERE rather than per-adapter so it applies to every etched shape uniformly.
    _sp = dict(shape_params or {})
    _mg = _sp.get("margin")
    ctx = {"W": W,
           "margin": (float(_mg) if _mg is not None and float(_mg) > 0
                      else max(3.0, 1.5 * W)),
           "params": _sp,
           "channel_w": (float(channel_w) if channel_w and channel_w > 0 else None),
           "gap": (float(gap_px) if gap_px and gap_px > 0 else None),
           "n_terminals": n_terminals, "hall_pairs": hall_pairs, "hall_spacing": hall_spacing}
    # Task C -- inscribe inside the flake's CONVEX EXTENT, not its enclosing triangle, for the
    # shapes flagged ``convex`` (the bars, whose fitters take a convex N-gon). A hexagonal or
    # quadrilateral flake then hosts a device sized to its real span instead of losing half its
    # area to a triangle proxy. Derived from the traced ``outline`` the caller already passes
    # for the on-material guard, so A and C share one input. The cross/Corbino are not flagged:
    # their fitters centre on the triangle incentre/inradius, which have no N-gon form yet.
    fit_v = v
    if spec.get("convex") and outline is not None:
        from . import hallbar as _hb
        proxy = _hb.convex_proxy(outline, max_verts=8)
        if proxy is not None and len(proxy) >= 3:
            fit_v = proxy
    g = spec["fit"](fit_v, ctx)
    if g is None:
        return fail(spec["fail"])
    # Assign the terminals to pads by GLOBAL min-length matching (non-crossing, best pad
    # subset) instead of the old order-dependent greedy that tangled ~68% of irregular layouts.
    def _anchors_of(gg):
        return ([np.asarray(cs["anchor"], float) for cs in gg["contacts"]],
                [np.asarray(cs["outDir"], float) for cs in gg["contacts"]])

    anchors, outdirs = _anchors_of(g)
    asg = _assign_star(anchors, outdirs, pads)
    if asg is None:
        return fail(f"not enough well-placed pads for the {spec['label']} terminals "
                    f"(needs {len(anchors)})")
    aim = spec.get("aim")
    if aim is not None:                             # shape depends on where its leads go
        g2 = aim(v, ctx, g, [np.asarray(pads[j].center, float) for j in asg])
        if g2 is not None:
            g = g2
            anchors, outdirs = _anchors_of(g)       # re-match: the terminals moved
            asg = _assign_star(anchors, outdirs, pads)
            if asg is None:
                return fail(f"not enough well-placed pads for the {spec['label']} terminals "
                            f"(needs {len(anchors)})")
    used, specs, pad_rects, contacts = [], [], [], []
    # The fitters already know what each contact IS -- 'current' at the bar ends, 'voltage'
    # at each arm tip. That was computed and then thrown away here for years, so a caller
    # holding a finished Hall bar could not tell which pad to source current into. Number
    # each kind in the order the fitter emits them: I1, I2, V1, V2, ...
    roles, _seen = [], {}
    for cspec in g["contacts"]:
        kind = cspec.get("kind")
        if kind is None:
            roles.append(None)
            continue
        # Only 'current'/'voltage' get the short I/V names; every other kind keeps its own
        # word. A first-letter fallback looks tidy and is a trap: the fitters also emit
        # 'inner', 'outer' and 'vdp', so corbino's INNER electrode would come out "I1",
        # identical to a Hall bar's CURRENT contact, and a cross's four van-der-Pauw
        # contacts would read as "V1..V4" voltage probes when in vdP they carry current
        # too. Same string, different meaning, read at a probe station against a chip that
        # is already fabricated.
        stem = {"current": "I", "voltage": "V"}.get(kind, kind)
        _seen[stem] = _seen.get(stem, 0) + 1
        roles.append(f"{stem}{_seen[stem]}")
    for cspec, anchor, outdir, j in zip(g["contacts"], anchors, outdirs, asg):
        used.append(j)
        specs.append({"anchor": anchor, "outDir": outdir, "pad": pads[j]})
        pad_rects.append(_inflate(pads[j].bbox, overhang_px))
        if cspec.get("poly") is not None:
            contacts.append(np.asarray(cspec["poly"], float))   # shape drew it (disc / ring)
        else:
            # Contact localized at the terminal: spans its ``width`` (FULL channel width for a
            # current contact, arm-width for a voltage arm) PERPENDICULAR to outDir, and only
            # ~0.7*width along outDir -- so a current contact covers the channel end without
            # running down the channel into the transverse-arm region.
            cw = max(2.0 * wire_w, float(cspec.get("width", 2.0 * wire_w)))
            contacts.append(offset_polyline(
                np.vstack([anchor - 0.4 * cw * outdir, anchor + 0.3 * cw * outdir]), cw / 2.0))
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline,
                                                  hard=spec["hard"], force=force,
                                                  clearance=max(wire_w, gap_px),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    channel = [np.asarray(pp, float) for pp in g["protect"]]
    if spec.get("lead_clear_keep") and not force:
        # A lead running back over the KEEP material shorts the device (a Corbino inner lead
        # that misses its slot bridges the ring). ``aim`` should have prevented it; fail
        # honestly rather than emit a device that measures nothing.
        from .geometry import polygons_overlap
        for i, lead in enumerate(leads):
            if any(polygons_overlap(np.asarray(lead, float), ch, 0.0) for ch in channel):
                return fail(f"lead {i + 1} would cross the {spec['label']} channel "
                            f"(shorting it) - no pad reachable through the escape slot")
    # Task A -- refuse a keep shape that lands off the material. Only fires when the caller
    # passes the traced outline (the smart / scan / DL paths do; the plain triangle path
    # leaves it None and is unchanged). For a triangular flake the outline ~ the proxy, so
    # the keep shape is ~fully on material and this passes; for a concave one a channel in a
    # notch is caught here instead of on the wafer.
    if outline is not None and not force:
        frac = _keep_on_material_frac(channel, outline)
        if frac < _MIN_KEEP_ON_MATERIAL:
            return fail(f"the {spec['label']} would be etched partly over bare substrate "
                        f"(only {frac * 100:.0f}% of it lands on the flake; needs "
                        f">= {_MIN_KEEP_ON_MATERIAL * 100:.0f}%) -- this target is not "
                        f"triangular enough for a {spec['label']}. Draw the shape by hand, "
                        f"pick a smaller size, or Force.")
    # Large-area exposure: the flake neighbourhood to etch, with the keep shape (channel) as
    # the unexposed hole. generate_electrode_polys extends it with detected stray shorting
    # material so ONE exposure shapes the device AND clears the parallel connection.
    exposure = [_bbox_exposure(v, margin=max(8.0, 1.5 * W))]
    return {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
            "roles": roles,
            "channel": channel, "exposure": exposure, "etch": [], "msg": ""}


def _gen_hallbar(v, pads, wire_px, gap_px, overhang_px, wide_mult, **kw):
    """Hall bar = an ETCH-shaped channel + electrodes. Fits the largest proper Hall bar
    (channel L/W>=3, current pair at the ends + ``hall_pairs`` transverse arm pairs = N
    crosses along the bar; see ``hallbar.py``) inside the flake, emits its **channel**
    (bar+arms = the 2D material to KEEP; everything else in the flake is etched away), and
    routes each of its 2+2*hall_pairs contacts out to a distinct pad. Unlike ``_gen_hall``
    (electrodes only, no etch), this reshapes the material.

    ``hall_pairs`` (>=1) sets the number of transverse voltage-probe pairs directly (2+2N
    terminals; more probes want a larger flake + more surrounding pads). When it is None
    (unset), it falls back to the legacy ``n_terminals``-derived count (>=6 -> 2 pairs, else
    1) so old callers are unchanged. ``hall_spacing`` (px) sets the transverse-pair
    centre-to-centre spacing (clamped to fit the bar; None = fill the central 60%). The two
    **current** contacts span the FULL channel width at the ends (real-Hall-bar geometry);
    the voltage contacts are narrow at the arm tips.

    Thin wrapper: the Hall bar is the ``"hallbar"`` entry in :data:`ETCH_SHAPES`, so all the
    work is :func:`_gen_etched`'s."""
    kw.pop("shape", None)
    return _gen_etched(v, pads, wire_px, gap_px, overhang_px, wide_mult, shape="hallbar", **kw)

def _device_metal(res):
    """Every metal poly of a result: contacts + leads + the generated pad rects."""
    metal = [np.asarray(p, float) for p in (list(res.get("contacts") or [])
                                            + list(res.get("leads") or []))
             if p is not None and len(p) >= 3]
    return metal + [_rect_poly(r) for r in (res.get("pads") or [])]


def _etch_around_layers(v, res, *, margin, keep_metal):
    """ETCH EVERYTHING EXCEPT THE TARGET -> ``(exposure, channel)``.

    The exposure is ONE rectangle: the whole device's bounding box (the flake **and** its
    electrodes) grown by ``margin`` px. The keeps punched out of it are the target itself --
    the device's own keep shape when it has one (an etched ``rect_bar`` keeps its bar, not the
    whole flake), otherwise the flake outline -- plus, when ``keep_metal`` is on, all the
    metal. Everything else inside that rectangle is etched: neighbouring flakes, debris, and
    any stray material that could parallel-connect the device.

    Emitted through the SAME two keys as the Hall-bar etch (mask = ``exposure`` minus
    ``channel``), so gdsexport/GUI/GDS need no new layer: no polygon clipper here, and the
    keep reads as a hole via the etch layer's dt0/dt1 split."""
    metal = _device_metal(res)
    keeps = [np.asarray(p, float) for p in (res.get("channel") or [])]
    if not keeps:                                   # plain metal pattern -> the flake IS the target
        keeps = [np.asarray(v, float)]
    if keep_metal:
        keeps = keeps + metal
    return [_bbox_exposure(v, extra=metal, margin=float(margin))], keeps


def _terminal_seeds(v, pattern, *, W, G, n_terminals, hall_pairs, hall_spacing,
                    shape_params, channel_w):
    """``(anchor, outDir)`` per terminal for ``pattern``, derived WITHOUT routing -- the seed
    for virtual-pad placement (a pad must exist before the generator can route to it, but the
    generator is what computes the real anchors: this breaks that circle).

    The seeds only need to be approximately right: the generator re-derives its own anchors
    and the assignment machinery matches them to whatever pads exist. Returns [] if the
    pattern can't be seeded (e.g. an etch shape that doesn't fit the flake)."""
    v = np.asarray(v, float); cen = v.mean(0)
    if pattern in ETCH_SHAPES:                      # the fitter knows its own terminals
        ctx = {"W": W, "margin": max(3.0, 1.5 * W), "params": dict(shape_params or {}),
               "channel_w": (float(channel_w) if channel_w and channel_w > 0 else None),
               "n_terminals": n_terminals, "hall_pairs": hall_pairs,
               "hall_spacing": hall_spacing}
        g = ETCH_SHAPES[pattern]["fit"](v, ctx)
        if g is None:
            return []
        return [(np.asarray(c["anchor"], float), np.asarray(c["outDir"], float))
                for c in g["contacts"]]
    edges = _triangle_edges(v)
    if pattern == "hall":                           # mirrors _gen_hall's 6-terminal geometry
        le = max(edges, key=lambda e: e["length"])
        axis = le["dir"]; trans = np.array([-axis[1], axis[0]])
        us = [float(np.dot(vv - cen, axis)) for vv in v]
        ws = [float(np.dot(vv - cen, trans)) for vv in v]
        umin, umax = min(us), max(us); wmin, wmax = min(ws), max(ws); L = umax - umin
        seeds = [(cen + umin * axis, -axis), (cen + umax * axis, axis)]
        for f in (0.30, 0.70):
            base = cen + (umin + f * L) * axis
            seeds += [(base + wmax * trans, trans), (base + wmin * trans, -trans)]
        return seeds
    # parallel families (fet2 / fetn / fet3): N contacts along the flake's longest edge,
    # all leaving along its outward normal.
    e = max(edges, key=lambda x: x["length"])
    par_out = e["normal"]; sp = W + G
    uC = float(np.dot(cen - e["v1"], e["dir"]))
    if pattern == "fet3":                           # 2 parallel + 1 perpendicular
        seeds = [(e["v1"] + (uC - sp / 2.0) * e["dir"], par_out),
                 (e["v1"] + (uC + sp / 2.0) * e["dir"], par_out)]
        e3 = min((x for x in edges if x is not e), key=lambda x: x["length"])
        return seeds + [(e3["mid"], e3["normal"])]
    n = 2 if pattern == "fet2" else max(2, int(round(n_terminals)))
    return [(e["v1"] + (uC + (i - (n - 1) / 2.0) * sp) * e["dir"], par_out) for i in range(n)]


def _decollide(centers, min_d, iters=400):
    """Push apart pad centres until every pair is clear by ``min_d``, relaxing until stable.

    Terminals of a parallel FET sit only a wire-pitch apart on one edge, so their pads land
    on top of each other and must be spread. Pads are axis-aligned SQUARES, so clearance is
    the CHEBYSHEV distance, not the Euclidean one: two squares of side ``w`` miss each other
    as soon as ``|dx| >= w`` OR ``|dy| >= w``. Separating on ``hypot(dx, dy)`` would call two
    squares 94 px apart on the diagonal "clear" while they still overlap by 20 px on both
    axes. Each overlapping pair is pushed along its axis of least overlap (the minimum
    translation vector), which resolves the pair by the smallest move and so keeps the pads
    near their terminal's own lead direction."""
    C = np.asarray(centers, float).copy(); n = len(C)
    for _ in range(int(iters)):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dv = C[j] - C[i]
                ox = min_d - abs(float(dv[0])); oy = min_d - abs(float(dv[1]))
                if ox <= 0.0 or oy <= 0.0:
                    continue                                # already clear on one axis
                k = 0 if ox <= oy else 1                    # cheapest axis to separate on
                push = 0.5 * (ox if k == 0 else oy) + 0.05
                s = 1.0 if dv[k] >= 0 else -1.0             # (coincident -> split along +k)
                C[i][k] -= push * s; C[j][k] += push * s
                moved = True
        if not moved:
            break
    return C


def _virtual_pads(v, pattern, *, size, dist, W, G, overhang_px, clearance, n_terminals=2,
                  hall_pairs=None, hall_spacing=None, shape_params=None, channel_w=0.0):
    """Synthesize contact pads for a substrate that HAS none (task 4).

    One square pad of side ``size`` per terminal, placed ``dist`` px out from that terminal's
    anchor along its own lead direction, then spread until no two INFLATED pads (the
    ``overhang_px`` grown rect the router actually checks) come within ``clearance`` -- so the
    leads that widen toward them cannot collide. The real router still verifies every lead, so
    these are a *seed*, not a promise. Returns [] if the pattern can't be seeded."""
    from .pads import Pad
    seeds = _terminal_seeds(v, pattern, W=W, G=G, n_terminals=n_terminals,
                            hall_pairs=hall_pairs, hall_spacing=hall_spacing,
                            shape_params=shape_params, channel_w=channel_w)
    if not seeds:
        return []
    size = float(size); dist = float(dist); h = size / 2.0
    C = np.array([np.asarray(a, float) + dist * np.asarray(o, float) for a, o in seeds])
    # Separate the pads as the router sees them: the INFLATED rect (size + 2*overhang), left a
    # clear gap of ``clearance`` -- plus 2px, so a pair landing exactly on the limit isn't
    # rejected by a float comparison.
    C = _decollide(C, size + 2.0 * float(overhang_px) + max(float(clearance), 1.0) + 2.0)
    out = []
    for c in C:
        # source="virtual": these were INVENTED, not seen. The field's default ("threshold")
        # would claim they were measured off the frame, and anything telling real pads from
        # synthesized ones -- an overlay, a bench report -- would have no way to know better.
        # score stays 1.0: as on the cv2-free path that means "no such measure", not
        # confidence; there is no detection here to be confident about.
        out.append(Pad(center=np.asarray(c, float),
                       bbox=np.array([c[0] - h, c[1] - h, size, size], float),
                       area=size * size,
                       corners=np.array([[c[0] - h, c[1] - h], [c[0] + h, c[1] - h],
                                         [c[0] + h, c[1] + h], [c[0] - h, c[1] + h]], float),
                       source="virtual"))
    return out


def generate_electrode_polys(source, v, *, pattern="fet2", pad_thresh=0.85,
                             pad_min_area_frac=0.004, overhang_px=14.0,
                             wire_px=2.6, gap_px=6.0, wide_mult=3.0, win=None,
                             obstacles=None, device_pads=None, pads=None, timeout_s=None,
                             n_terminals=2, rot_deg=0.0, etch_bridges=True,
                             avoid_particles=False, hall_pairs=None, channel_w=0.0,
                             hall_spacing=None, force=False, min_clearance=None, trace=None,
                             shape_params=None, etch_around=False, etch_margin_px=25.0,
                             etch_keep_metal=False, virtual_pads=False,
                             force_virtual_pads=False, virtual_pad_px=None,
                             virtual_pad_dist_px=None, outline=None):
    """Generate an electrode set for flake ``v`` (3x2 px) using the autodraw engine.

    Routes to the **real** bright square contact pads detected in the image
    (``pad_thresh`` ~0.85 for these maps; 0.70 merges the array). Leads run **narrow
    at the flake contact and gradually widen toward the pad** (``wide_mult``×wire) so
    they don't break, with ≤45° chamfered bends. Each generated pad is the detected
    square grown by ``overhang_px`` on each side (so it overlaps + slightly exceeds
    it). No two terminals (contact+lead+pad) are allowed to touch (short).

    Sizes are pixels — the GUI converts µm parameters via the scale calibration.
    ``pattern``: ``fet2`` (parallel pair, default), ``fet3`` (2 ∥ + 1 ⊥), ``hall``
    (1 longitudinal + 2 transverse pairs). ``rot_deg`` tilts the parallel
    contacts/leads (``fet2``/``fetn``) off the edge normal by that many degrees, keeping
    the anchor spacing along the edge (crystallographic / obstacle alignment); a tilt that
    pushes a contact off the flake is rejected. Returns ``contacts``, ``leads``, ``pads``
    (inflated ``[x,y,w,h]``), ``detected`` (the underlying squares used), ``msg``.

    For the parallel patterns (``fet2``/``fetn``) the result also carries
    ``required_width`` (px = ``N*wire + (N-1)*gap``, the array footprint) and ``etch``:
    when ``etch_bridges`` is on and stray nearby material would short two leads (an
    accidental parallel connection), that material is emitted as an **etch mask** (its
    own layer) instead of rejecting the route — the etch removes the short.

    **Etched shapes.** ``pattern`` also takes any key of :data:`ETCH_SHAPES` (``hallbar``,
    ``rect_bar``, ``cross``, ``ribbon``, ``corbino``): the shape is cut out of the flake and
    its contacts routed out. ``shape_params`` (dict) pins that shape's geometry -- e.g.
    ``pattern="rect_bar", shape_params={"width": 20, "length": 90}`` -- and anything omitted
    is auto-fitted to the largest that fits. Such a result carries ``channel`` (the material
    to KEEP) and ``exposure`` (the region to etch); the mask is exposure MINUS channel.

    **Etch everything except the target** (``etch_around``, default off): emit an ``exposure``
    rectangle covering the flake AND its electrodes, grown by ``etch_margin_px``, keeping the
    target (the flake, or the etch shape's channel if the pattern has one) as a hole --
    everything else in that box (neighbouring flakes, debris, stray material) is etched.
    ``etch_keep_metal`` additionally keeps the metal as holes.

    **Virtual pads** for substrates with NO contact pads. ``virtual_pads=True`` synthesizes
    pads only as a FALLBACK, when detection finds none; ``force_virtual_pads=True`` always
    uses them, ignoring any real pads. One square pad per terminal, side ``virtual_pad_px``,
    placed ``virtual_pad_dist_px`` out along that terminal's own lead direction and spread so
    the leads still clear each other. Both sizes default to ``None`` = scale with the flake.
    Note the emitted pad is grown by ``overhang_px`` like a detected one, so the drawn square
    is ``virtual_pad_px + 2*overhang_px``.

    Both flags default OFF **by decision, not oversight** (ratified 2026-07-16). Synthesis was
    specified as automatic whenever detection finds nothing, and defaulting it ON is a one-word
    change here -- but it would silently convert today's honest "no contact pads detected"
    refusals into devices routed to pads that do not exist, moving autogen coverage on every
    existing caller. Turning it on is the caller's choice to make, so the GUI exposes it. Leave
    the default off unless that trade is re-decided.
    """
    v = np.asarray(v, float); cen = v.mean(0)
    side = float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))
    empty = {"contacts": [], "leads": [], "pads": [], "detected": [], "etch": [], "channel": [],
             "exposure": []}
    if side < 1:
        return {**empty, "msg": "degenerate triangle"}
    gen = {"fet3": _gen_fet3, "fet2": _gen_fet2, "hall": _gen_hall,
           "fetn": _gen_fetn}.get(pattern)
    if gen is None and pattern in ETCH_SHAPES:      # every etched device shares one generator
        gen = lambda *a, **k: _gen_etched(*a, shape=pattern, shape_params=shape_params,
                                          outline=outline, **k)
    if gen is None:
        return {**empty, "msg": f"unknown pattern '{pattern}'"}
    base = win if win else int(max(1000, 10 * side) if pattern == "hall"
                              else max(700, 6 * side))
    bridge = (lambda leads: _bridge_components(source, v, leads))  # etch polys (empty=clear)
    deadline = None
    if timeout_s and timeout_s > 0:
        import time
        deadline = time.time() + float(timeout_s)   # abort routing after timeout_s
    span = max(source.shape)
    max_win = min(span, 2000)                       # cap: huge crops are slow (detection
    #                                                 stays correct thanks to abs min area)
    obstacles = list(obstacles or [])
    if avoid_particles:                             # R9 (OPT-IN, default off): leads bypass
        try:                                        # dust / substrate fragments (can't be
            from . import census                    # etched). Tight `detect_particles`
            pwin = min(max_win, max(base, 1200))    # defaults; on dense triangle maps it
            obstacles = obstacles + census.detect_particles(source, cen[0], cen[1], pwin,
                                                            exclude_tri=v)  # can cost coverage
        except Exception:
            pass
    NO_PADS = ("no contact pads detected near the flake "
               "(lower the Pad-detect threshold, or it's not near pads)")

    def _route_with(pad_set):
        """Route to a candidate pad set and apply the parallel backstops. Returns
        ``(result_or_None, fail_msg)``."""
        if len(pad_set) < 2:
            return None, NO_PADS
        res = gen(v, pad_set, wire_px, gap_px, overhang_px, wide_mult,
                  obstacles=obstacles, device_pads=device_pads, bridge_check=bridge,
                  deadline=deadline, n_terminals=n_terminals, rot_deg=rot_deg,
                  etch_bridges=etch_bridges, hall_pairs=hall_pairs, channel_w=channel_w,
                  hall_spacing=hall_spacing, force=force, min_clearance=min_clearance, trace=trace)
        if not res["leads"]:
            return None, (res["msg"] or "could not route the leads")
        blocked = ""                                # backstop guards (gen avoids these too)
        if device_pads and not force:               # force=user chose to ignore restrictions
            uc = [_pad_center(b) for b in res["pads"]]
            tol = 0.5 * max((max(a, b) for (x, y, a, b) in res["pads"]), default=80.0)
            if any(_count_shared(uc, dev, tol) >= 2 for dev in device_pads):
                blocked = "would parallel-connect another device (shares both pads)"
        etch = list(res.get("etch") or [])
        if not blocked and not etch_bridges and not force:   # only reject a material short when
            try:                                    # NOT etching it away / NOT forcing
                if len(res["leads"]) >= 2 and _material_bridges(source, v, res["leads"]):
                    blocked = "parallel connection: stray material bridges the leads"
            except Exception:
                pass
        if blocked:
            return None, blocked
        detected = [tuple(pad_set[i].bbox) for i in res["used"]]
        # Hall-bar large-area exposure (T2): the flake-neighbourhood etch region with the bar
        # shape as a keep-out hole. EXTEND it with any stray material bridging the leads (the
        # parallel connection) + grow the region bbox to include them, so one exposure shapes
        # the bar AND clears the short. Other patterns keep their own per-short `etch` masks.
        exposure = list(res.get("exposure") or [])
        if exposure and len(res["leads"]) >= 2:
            try:
                stray = _bridge_components(source, v, res["leads"])
            except Exception:
                stray = []
            if stray:
                exposure = [_bbox_exposure(v, extra=stray, margin=max(8.0, wire_px))] + stray
        channel = list(res.get("channel") or [])
        if etch_around:                             # etch everything except the target
            exposure, channel = _etch_around_layers(v, res, margin=etch_margin_px,
                                                    keep_metal=etch_keep_metal)
        # ``roles`` names what each terminal IS (I+/V1-/...), index-aligned with contacts.
        # Only the generators that genuinely know fill it in; the rest report None per
        # terminal rather than invent a name, because a wrong role is worse than no role --
        # it is read at the probe station, months later, with the chip already fabricated.
        roles = list(res.get("roles") or [None] * len(res["contacts"]))
        return {"contacts": res["contacts"], "leads": res["leads"], "pads": res["pads"],
                "roles": roles,
                "detected": detected, "etch": etch, "channel": channel,
                "exposure": exposure,
                "required_width": res.get("required_width"), "msg": res["msg"]}, ""

    def _make_virtual():
        """``(pads, why)``: the synthesized pad set (task 4), or ``([], why)`` when the flake
        can't be seeded. Sizes default to the flake's own scale, so one setting works at any
        magnification."""
        vp = _virtual_pads(v, pattern,
                           size=(float(virtual_pad_px) if virtual_pad_px
                                 else max(60.0, 1.2 * side)),
                           dist=(float(virtual_pad_dist_px) if virtual_pad_dist_px
                                 else max(180.0, 3.0 * side)),
                           W=wire_px, G=gap_px, overhang_px=overhang_px,
                           clearance=max(wire_px / 2.0, gap_px if min_clearance is None
                                         else max(gap_px, float(min_clearance))),
                           n_terminals=n_terminals, hall_pairs=hall_pairs,
                           hall_spacing=hall_spacing, shape_params=shape_params,
                           channel_w=channel_w)
        if vp:
            return vp, ""
        # Nothing to seed from. For an etched pattern that means the shape doesn't fit this
        # flake -- report THAT, not "no pads", which sends the user tuning pad detection.
        return [], (ETCH_SHAPES[pattern]["fail"] if pattern in ETCH_SHAPES
                    else "could not place virtual pads for this flake/pattern")

    # Manual override: use synthesized pads and ignore any real ones (the GUI checkbox).
    if force_virtual_pads:
        vp, why = _make_virtual()
        if not vp:
            return {**empty, "msg": why}
        out, fail = _route_with(vp)
        return out if out is not None else {**empty, "msg": fail}

    def _fallback_virtual(fail_msg):
        """Real pads found NONE -> synthesize them (task 4). Only when detection genuinely
        came up empty: a flake that HAS pads but couldn't route is a routing problem, and
        inventing pads would paper over it."""
        if not virtual_pads or fail_msg != NO_PADS:
            return {**empty, "msg": fail_msg}
        vp, why = _make_virtual()
        if not vp:
            return {**empty, "msg": why or fail_msg}
        out, fail = _route_with(vp)
        return out if out is not None else {**empty, "msg": fail}

    # A1 fast path: caller supplied pre-detected pads (detect-once, reuse) -> filter to
    # a generous radius and route once. No per-flake pad detection (much faster).
    if pads is not None:
        near = [p for p in pads
                if float(np.hypot(*(np.asarray(p.center, float) - cen))) <= max_win]
        out, fail = _route_with(near)
        return out if out is not None else _fallback_virtual(fail)

    # Detection path: try nearby pads first; if EVERY pad pair in the window is blocked
    # (parallel / overlap / crossing / material bridge), widen the search radius and
    # retry so a farther, unshared/clear pad is reached instead of just failing.
    route_fail = ""
    for factor in (1.0, 2.0, 4.0):
        if deadline is not None and time.time() > deadline:
            route_fail = route_fail or "generation timed out"; break
        w = int(min(base * factor, max_win))
        out, fail = _route_with(_detect_pads_near(source, cen, side, pad_thresh=pad_thresh,
                                                  pad_min_area_frac=pad_min_area_frac, win=w))
        if out is not None:
            return out
        if fail != NO_PADS:                         # pads existed but routing was blocked
            route_fail = fail
        if w >= max_win:                            # window already maxed -> stop expanding
            break
    return _fallback_virtual(route_fail or NO_PADS)
