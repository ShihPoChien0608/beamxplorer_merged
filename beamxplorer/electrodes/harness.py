"""Interactive matplotlib harnesses — ports of the figure-based MATLAB tools.

* :func:`autodraw_interactive` — ``autodrawElectrodes.m``: click a triangle,
  electrodes are routed and drawn; wire-width / spacing text boxes re-route.
* :func:`pick_triangle_harness_v2` — ``v2_pickTriangleHarness.m``: click-and-fit
  tester for the V2 triangle picker.
* :func:`diag_routes` — ``diagRoutes.m``: head-less route-config sweep that
  prints pairwise clearances / overlaps.

These are developer tools; matplotlib is imported lazily so the rest of the
package stays usable without it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import _imageops as io
from .assign import assign_electrodes
from .geometry import (line_segment_intersect, polygons_overlap,
                       _min_vertex_edge_dist)
from .pads import detect_contact_pads
from .pipeline import GOLD, MAGENTA, CYAN, autodraw_electrodes, default_image
from .route import build_pad_route
from .triangles_v2 import pick_triangle_by_click_v2


def _rgb01(c):
    return tuple(v / 255.0 for v in c)


def _resolve_image(img):
    if img is None:
        img = default_image()
        if img is None:
            raise FileNotFoundError(
                "No image given and no sample Materials/ folder found.")
        print(f"No image specified — using {Path(img).name}")
    return img


# ===================================================== autodraw interactive

def autodraw_interactive(img=None, *, wire_width_px=2.5, spacing_px=6,
                         pad_brightness=0.70, pad_min_area_frac=0.004,
                         method="v1", test_click=None):
    """Open the interactive AutoDraw window (matplotlib). Returns the figure.

    Click inside a triangular flake to route electrodes; edit the wire-width /
    spacing boxes to re-route. ``test_click=[x, y]`` drives one click
    non-interactively (the MATLAB ``'TestClick'`` hook).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Rectangle
    from matplotlib.widgets import TextBox

    img = _resolve_image(img)
    img_u8, img_d = io.read_gray(img)
    pads = detect_contact_pads(img_d, pad_brightness, pad_min_area_frac)

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("k")
    ax.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
    ax.set_axis_off()
    for pad in pads:
        x, y, w, h = [float(t) for t in pad.bbox]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=_rgb01(CYAN),
                               lw=0.8, ls="--"))

    def set_title(text, color="w"):
        ax.set_title(text, color=color, fontsize=11)

    set_title(f"Click inside a triangle — {len(pads)} pads detected")

    state = {"wire": float(wire_width_px), "spacing": float(spacing_px),
             "last_click": None, "artists": []}

    def clear_artists():
        for a in state["artists"]:
            a.remove()
        state["artists"] = []

    def draw_result(res):
        clear_artists()
        if res.triangle is not None:
            tv = np.vstack([res.triangle, res.triangle[0]])
            (ln,) = ax.plot(tv[:, 0], tv[:, 1], color=_rgb01(MAGENTA), lw=0.6)
            state["artists"].append(ln)
        for poly in res.polys:
            if poly is None or len(poly) < 3:
                continue
            patch = MplPolygon(np.asarray(poly), closed=True, facecolor=_rgb01(GOLD),
                               edgecolor="none", alpha=0.92)
            ax.add_patch(patch)
            state["artists"].append(patch)

    def run_click(x, y):
        state["last_click"] = (x, y)
        res = autodraw_electrodes(img_d, (x, y), wire_width_px=state["wire"],
                                  spacing_px=state["spacing"], pads=pads,
                                  method=method)
        draw_result(res)
        if res.triangle is None:
            set_title(res.msg, _rgb01((255, 102, 102)))
        elif res.ok:
            set_title("Electrodes routed — click again to re-pick", "w")
        else:
            set_title(res.msg, _rgb01((255, 128, 51)))
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is ax and event.xdata is not None:
            run_click(float(event.xdata), float(event.ydata))

    fig.canvas.mpl_connect("button_press_event", on_click)

    # Wire-width + spacing text boxes.
    ax_w = fig.add_axes([0.12, 0.02, 0.10, 0.045])
    ax_s = fig.add_axes([0.34, 0.02, 0.10, 0.045])
    tb_w = TextBox(ax_w, "Wire width (px) ", initial=f"{state['wire']:g}")
    tb_s = TextBox(ax_s, "Spacing (px) ", initial=f"{state['spacing']:g}")

    def on_wire(text):
        try:
            val = float(text)
        except ValueError:
            val = -1
        if val > 0:
            state["wire"] = val
            if state["last_click"]:
                run_click(*state["last_click"])
        else:
            tb_w.set_val(f"{state['wire']:g}")

    def on_spacing(text):
        try:
            val = float(text)
        except ValueError:
            val = -1
        if val > 0:
            state["spacing"] = val
            if state["last_click"]:
                run_click(*state["last_click"])
        else:
            tb_s.set_val(f"{state['spacing']:g}")

    tb_w.on_submit(on_wire)
    tb_s.on_submit(on_spacing)
    fig._autodraw_widgets = (tb_w, tb_s)   # keep refs alive

    if test_click is not None:
        run_click(float(test_click[0]), float(test_click[1]))
    return fig


# ===================================================== v2 pick harness

def pick_triangle_harness_v2(img=None, **opts):
    """Interactive click-and-fit tester for the V2 picker
    (``v2_pickTriangleHarness.m``). Returns the figure."""
    import matplotlib.pyplot as plt

    img = _resolve_image(img)
    img_u8, img_d = io.read_gray(img)
    name = Path(img).stem if isinstance(img, (str, Path)) else "image"

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("k")
    ax.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
    ax.set_axis_off()
    ax.set_title("Left-click a flake to fit a triangle.", color="w")

    counters = {"hit": 0, "miss": 0}

    def on_click(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        cx, cy = float(event.xdata), float(event.ydata)
        t0 = time.perf_counter()
        v = pick_triangle_by_click_v2(img_d, (cx, cy), **opts)
        dt = time.perf_counter() - t0
        if v is None:
            ax.plot(cx, cy, "yx", ms=12, mew=2)
            counters["miss"] += 1
            print(f"click ({cx:4.0f}, {cy:4.0f}) -> FAIL  ({dt:.2f}s)")
        else:
            a = io.polyarea(v[:, 0], v[:, 1])
            vc = np.vstack([v, v[0]])
            ax.plot(vc[:, 0], vc[:, 1], "r-", lw=1.5)
            ax.plot(v[:, 0], v[:, 1], "r.", ms=12)
            ax.plot(cx, cy, "g+", ms=10, mew=1.5)
            counters["hit"] += 1
            print(f"click ({cx:4.0f}, {cy:4.0f}) -> tri #{counters['hit']}  "
                  f"area={a:.0f}  ({dt:.2f}s)")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    return fig


# ===================================================== diag route sweep

def _min_pp(A, B):
    if polygons_overlap(A, B, 0):
        return -1.0
    return min(_min_vertex_edge_dist(A, B), _min_vertex_edge_dist(B, A))


def diag_routes(img=None, click_xy=(900, 900)):
    """Head-less route-config sweep (``diagRoutes.m``): prints pairwise
    clearances and overlap flags over the wideW × taperFr grid."""
    from .triangles_v1 import pick_triangle

    img = _resolve_image(img)
    _, img_d = io.read_gray(img)
    pads = detect_contact_pads(img_d, 0.70, 0.004)
    v = pick_triangle(img_d, click_xy)
    if v is None:
        print("No triangle at click; nothing to diagnose.")
        return
    a = assign_electrodes(v, pads)
    if a is None:
        print("Could not assign electrodes.")
        return

    W, G = 2.5, 6.0
    wire_w = W / 2
    e = a.edges[a.par_edge]
    e3 = a.edges[a.perp_edge]
    par_inside = -e.normal
    perp_axis = np.array([-par_inside[1], par_inside[0]])
    if np.dot(perp_axis, a.centroid - e3.mid) < 0:
        perp_axis = -perp_axis
    lead_out_dir = -perp_axis
    sp = W + G
    uC = float(np.dot(a.centroid - e.v1, e.dir))
    wC = float(np.dot(a.centroid - e.v1, par_inside))
    sign_pa = np.sign(np.dot(perp_axis, e.dir)) or 1
    u_near = uC - sign_pa * sp / 2
    u_far = uC + sign_pa * sp / 2
    w_perp = wC + sp / 2
    p0 = e.v1 + w_perp * par_inside
    x3 = line_segment_intersect(p0, e.dir, e3.v1, e3.v2)
    x_far = e.v1 + u_far * e.dir
    x_near = e.v1 + u_near * e.dir

    pad1 = pads[a.par_pads[0]]
    pad2 = pads[a.par_pads[1]]
    proj1 = float(np.dot(np.asarray(pad1.center) - e.mid, e.dir))
    proj2 = float(np.dot(np.asarray(pad2.center) - e.mid, e.dir))
    if (proj1 > proj2) == (u_near > u_far):
        pad_near, pad_far = pad1, pad2
    else:
        pad_near, pad_far = pad2, pad1
    pad_perp = pads[a.perp_pad]
    par_out = e.normal

    specs = [{"anchor": x_near, "outDir": par_out, "pad": pad_near},
             {"anchor": x_far, "outDir": par_out, "pad": pad_far},
             {"anchor": x3, "outDir": lead_out_dir, "pad": pad_perp}]
    base_cfg = {"wideW": 3 * wire_w, "taperFr": 0.18, "straightLen": 8 * wire_w,
                "detourOff": 0.0, "detourAdv": 0.0, "detourDir": np.array([0.0, 0.0])}

    for wide_mult in (3.0, 2.0, 1.5, 1.0):
        for taper_fr in (0.18, 0.35, 0.55, 0.8, 0.95):
            cfg = dict(base_cfg)
            cfg["wideW"] = wide_mult * wire_w
            cfg["taperFr"] = taper_fr
            polys = [build_pad_route(s["anchor"], s["outDir"], s["pad"],
                                     wire_w, 45, cfg).polygon for s in specs]
            d12 = _min_pp(polys[0], polys[1])
            d13 = _min_pp(polys[0], polys[2])
            d23 = _min_pp(polys[1], polys[2])
            ov12 = int(polygons_overlap(polys[0], polys[1], 6))
            ov13 = int(polygons_overlap(polys[0], polys[2], 6))
            ov23 = int(polygons_overlap(polys[1], polys[2], 6))
            print(f"wide={wide_mult:.1f} tFr={taper_fr:.2f} "
                  f"dists=[{d12:.2f} {d13:.2f} {d23:.2f}] "
                  f"ov6=[{ov12} {ov13} {ov23}]")
