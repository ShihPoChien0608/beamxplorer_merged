"""Electrode geometry + pad routing — ports of ``drawElectrodeSet.m`` and
``buildPadRoute.m`` (the drawing is replaced by polygon construction).

* :func:`build_electrode_set` reproduces the centroid-anchored equidistant
  layout from ``3_terminal.md``: two parallel stubs on ``parEdge`` + one
  perpendicular stub on ``perpEdge`` (Phase A), then collision-aware tapered,
  chamfered pad routes (Phase B). It returns the polygons instead of drawing.
* :func:`build_pad_route` / :func:`route_pads` are the Phase-B wire builder and
  the L1→L2→L3 escalation orchestrator.

See ``spec_3_terminal.md`` in this package for the full geometry rules.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .geometry import (arc_chamfer, line_segment_intersect, offset_polyline,
                       pad_perp_entry, polygons_overlap)


@dataclass
class Route:
    polyline: np.ndarray
    widths: np.ndarray
    polygon: Optional[np.ndarray]
    length: float


def _base_cfg(wire_w):
    return {"wideW": 3 * wire_w, "taperFr": 0.18, "straightLen": 8 * wire_w,
            "detourOff": 0.0, "detourAdv": 0.0, "detourDir": np.array([0.0, 0.0])}


# ----------------------------------------------------- Phase B wire builder

def build_pad_route(edge_cross, outside_dir, pad, wire_w, max_bend_deg=45, cfg=None):
    """Build the tapered, chamfered wire from ``edge_cross`` out to ``pad``.

    Port of ``buildPadRoute.m``. Returns a :class:`Route` (``polygon`` is
    ``None`` for a degenerate build).
    """
    edge_cross = np.asarray(edge_cross, float)
    outside_dir = np.asarray(outside_dir, float)
    if cfg is None:
        cfg = _base_cfg(wire_w)

    wide_w = cfg["wideW"]
    taper_fr = cfg["taperFr"]
    straight_len = cfg["straightLen"]
    straight_end = edge_cross + straight_len * outside_dir

    detour_dir = np.asarray(cfg["detourDir"], float)
    if cfg["detourOff"] > 0 and np.hypot(*detour_dir) > 0:
        lateral = detour_dir / np.hypot(*detour_dir)
        deflect = straight_end + cfg["detourAdv"] * outside_dir + cfg["detourOff"] * lateral
        post_dir = deflect - straight_end
        post_len = np.hypot(*post_dir)
        if post_len < 1e-9:
            deflect = None
            anchor = straight_end
            anchor_in = outside_dir
        else:
            post_dir = post_dir / post_len
            anchor = deflect
            anchor_in = post_dir
    else:
        deflect = None
        anchor = straight_end
        anchor_in = outside_dir

    land_pt, pad_out_dir = pad_perp_entry(pad, anchor, wide_w)

    M = np.array([[anchor_in[0], -pad_out_dir[0]],
                  [anchor_in[1], -pad_out_dir[1]]])
    rhs = land_pt - anchor
    corner_valid = False
    t = s = 0.0
    if abs(np.linalg.det(M)) > 1e-9:
        ts = np.linalg.solve(M, rhs)
        t, s = float(ts[0]), float(ts[1])
        corner_valid = t > 1e-3 and s > 1e-3

    if corner_valid:
        corner = anchor + t * anchor_in
        rad = 0.5 * min(t, s)
        rad = max(min(rad, min(t, s) - wire_w), 0.0)
        A = corner - rad * anchor_in
        B = corner - rad * pad_out_dir
        arc_pts = arc_chamfer(A, B, anchor_in, -pad_out_dir, max_bend_deg)
        widen_end = anchor + taper_fr * (A - anchor)
        n_arc = arc_pts.shape[0]
        tail_pl = np.vstack([widen_end, arc_pts, land_pt])
        tail_w = np.concatenate([[wide_w], np.full(n_arc, wide_w), [wide_w]])
    else:
        shoulder_len = max(taper_fr * np.hypot(*(land_pt - anchor)), 2 * wire_w)
        widen_end = anchor + shoulder_len * anchor_in
        tail_pl = np.vstack([widen_end, land_pt])
        tail_w = np.array([wide_w, wide_w])

    if deflect is None:
        polyline = np.vstack([edge_cross, straight_end, tail_pl])
        widths = np.concatenate([[wire_w], [wire_w], tail_w])
    else:
        def_arc = arc_chamfer(straight_end, deflect, outside_dir, anchor_in, max_bend_deg)
        n_def = def_arc.shape[0]
        polyline = np.vstack([edge_cross, def_arc, tail_pl])
        widths = np.concatenate([[wire_w], np.full(n_def, wire_w), tail_w])

    polygon = offset_polyline(polyline, widths)
    length = float(np.sum(np.hypot(*np.diff(polyline, axis=0).T)))
    return Route(polyline=polyline, widths=widths, polygon=polygon, length=length)


# ----------------------------------------------------- routing orchestrator

def route_pads(specs, wire_w, max_bend_deg, clearance):
    """Build all three pad routes with collision-aware escalation.

    Port of ``routePads``: try the default config, then sweep L1 (narrower
    ``wideW``) × L2 (retreated shoulder), then L3 (single-wire detour),
    keeping the shortest collision-free combination. Returns ``(polys, msg)``;
    ``msg`` is empty on success.
    """
    base = _base_cfg(wire_w)

    trials = [[base, base, base]]
    for wide_mult in (3.0, 2.0, 1.5, 1.0):
        for taper_fr in (0.18, 0.35, 0.55, 0.8, 0.95):
            cfg = copy.deepcopy(base)
            cfg["wideW"] = wide_mult * wire_w
            cfg["taperFr"] = taper_fr
            trials.append([cfg, cfg, cfg])

    best = _evaluate_trials(trials, specs, wire_w, max_bend_deg, clearance)
    if best["polys"] is not None:
        return best["polys"], ""

    detour_trials = []
    for i in range(3):
        side = np.asarray(specs[i]["outDir"], float)
        lateral = np.array([-side[1], side[0]])
        for sgn in (-1, 1):
            dvec = sgn * lateral
            for off in wire_w * np.array([2, 4, 6, 8]):
                cfg = copy.deepcopy(base)
                cfg["wideW"] = 1.5 * wire_w
                cfg["taperFr"] = 0.55
                cfg["detourOff"] = float(off)
                cfg["detourAdv"] = float(off)
                cfg["detourDir"] = dvec
                plan = [base, base, base]
                plan[i] = cfg
                detour_trials.append(plan)

    best = _evaluate_trials(detour_trials, specs, wire_w, max_bend_deg, clearance)
    if best["polys"] is not None:
        return best["polys"], ""

    msg = (f"Pad routes cannot clear clearance {clearance:.1f} px. "
           f"Increase Spacing or reduce WireWidth.")
    return None, msg


def _evaluate_trials(trials, specs, wire_w, max_bend_deg, clearance):
    best = {"polys": None, "len_sum": np.inf}
    for cfgs in trials:
        polys = []
        lens = []
        bad = False
        for i in range(3):
            r = build_pad_route(specs[i]["anchor"], specs[i]["outDir"],
                                specs[i]["pad"], wire_w, max_bend_deg, cfgs[i])
            if r.polygon is None:
                bad = True
                break
            polys.append(r.polygon)
            lens.append(r.length)
        if bad:
            continue
        if _any_collision(polys, clearance):
            continue
        total = float(np.sum(lens))
        if total < best["len_sum"]:
            best = {"polys": polys, "len_sum": total}
    return best


def _any_collision(polys, clearance) -> bool:
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if polygons_overlap(polys[i], polys[j], clearance):
                return True
    return False


# ----------------------------------------------------- Phase A base stub

def _build_base_poly(edge_cross, inside_dir, wire_w, stub_inside):
    inner_tip = edge_cross + stub_inside * inside_dir
    return offset_polyline(np.vstack([inner_tip, edge_cross]), wire_w)


# ----------------------------------------------------- full electrode set

@dataclass
class ElectrodeSet:
    base_polys: List[np.ndarray]
    pad_polys: List[np.ndarray]
    msg: str

    @property
    def success(self) -> bool:
        return self.msg == ""

    @property
    def polys(self) -> List[np.ndarray]:
        return list(self.base_polys) + list(self.pad_polys)


def build_electrode_set(a, wire_width_px, spacing_px) -> ElectrodeSet:
    """Build the full 3-electrode geometry for assignment ``a``.

    Port of ``drawElectrodeSet.m`` (without drawing). ``spacing_px`` is the
    uniform gap *G* (centre-to-centre = W + G). Returns an :class:`ElectrodeSet`
    whose ``msg`` is empty on success or carries the feasibility error.

    The Phase-A base stubs are always returned (the MATLAB original draws them
    before Phase-B routing can fail); ``pad_polys`` is empty when routing or a
    feasibility check fails.
    """
    edges = a.edges
    pads = a.pads

    W = max(0.5, wire_width_px)
    wire_w = W / 2.0
    G = max(1.0, spacing_px)
    sp = W + G
    max_bend_ang = 45

    e = edges[a.par_edge]
    e3 = edges[a.perp_edge]

    par_inside = -e.normal
    perp_axis = np.array([-par_inside[1], par_inside[0]])
    if np.dot(perp_axis, a.centroid - e3.mid) < 0:
        perp_axis = -perp_axis
    lead_out_dir = -perp_axis

    uC = float(np.dot(a.centroid - e.v1, e.dir))
    wC = float(np.dot(a.centroid - e.v1, par_inside))

    sign_pa = np.sign(np.dot(perp_axis, e.dir))
    if sign_pa == 0:
        sign_pa = 1

    u_near = uC - sign_pa * sp / 2
    u_far = uC + sign_pa * sp / 2
    u_tip = uC + sign_pa * (W + G / 2)

    margin = wire_w + G / 2
    if min(u_near, u_far) < margin or max(u_near, u_far) > e.length - margin:
        msg = (f"Triangle too narrow on parEdge (len={e.length:.1f} px) for "
               f"W={W:.1f}, G={G:.1f}.")
        return ElectrodeSet([], [], msg)

    stub_inside_par = wC - G / 2
    if stub_inside_par < W:
        msg = (f"Triangle too shallow: parallel stub {stub_inside_par:.1f} < "
               f"W={W:.1f}. Reduce WireWidthPx or SpacingPx.")
        return ElectrodeSet([], [], msg)

    w_perp = wC + sp / 2
    p0 = e.v1 + w_perp * par_inside
    x3 = line_segment_intersect(p0, e.dir, e3.v1, e3.v2)
    if x3 is None:
        return ElectrodeSet([], [], "Perpendicular line does not intersect "
                                    "perpEdge within its segment.")

    u_land = float(np.dot(x3 - e.v1, e.dir))
    if sign_pa * (u_tip - u_land) <= 0:
        return ElectrodeSet([], [], "Perpendicular landing falls on wrong side "
                                    "of centroid.")

    stub_perp = abs(u_land - u_tip)
    if stub_perp < W:
        msg = (f"Perpendicular stub {stub_perp:.1f} < W={W:.1f} "
               f"(triangle too tight).")
        return ElectrodeSet([], [], msg)

    x_far = e.v1 + u_far * e.dir
    x_near = e.v1 + u_near * e.dir

    pad1 = pads[a.par_pads[0]]
    pad2 = pads[a.par_pads[1]]
    proj1 = float(np.dot(np.asarray(pad1.center, float) - e.mid, e.dir))
    proj2 = float(np.dot(np.asarray(pad2.center, float) - e.mid, e.dir))
    par_in = -e.normal
    par_out = e.normal

    if (proj1 > proj2) == (u_near > u_far):
        pad_near, pad_far = pad1, pad2
    else:
        pad_near, pad_far = pad2, pad1
    pad_perp = pads[a.perp_pad]

    # Phase A — base stubs inside the triangle.
    base_polys = [
        _build_base_poly(x_near, par_in, wire_w, stub_inside_par),
        _build_base_poly(x_far, par_in, wire_w, stub_inside_par),
        _build_base_poly(x3, perp_axis, wire_w, stub_perp),
    ]

    # Phase B — collision-aware pad routing.
    specs = [
        {"anchor": x_near, "outDir": par_out, "pad": pad_near},
        {"anchor": x_far, "outDir": par_out, "pad": pad_far},
        {"anchor": x3, "outDir": lead_out_dir, "pad": pad_perp},
    ]
    clearance = wire_w
    polys, msg = route_pads(specs, wire_w, max_bend_ang, clearance)
    if msg:
        return ElectrodeSet(base_polys, [], msg)
    return ElectrodeSet(base_polys, polys, "")
