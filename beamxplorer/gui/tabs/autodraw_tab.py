"""AutoDraw workbench tab: click-to-route electrodes, then a gated run strip.

Lazily imports the ``[autodraw]`` extras (numpy / pillow / gdstk / scipy /
scikit-image); without them the tab shows an install hint instead of failing.
Frames come from the camera (``grab_frame`` decoded to a numpy array) or an
image file; a click routes electrodes on a compute thread and draws the
harness overlays (dashed cyan pads, magenta triangle, gold electrodes). The
run strip is strictly ordered — Load design → Focus → Slice → Expose — with
the same branded emission confirm as the queue.
"""

from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import ttk, filedialog
from types import SimpleNamespace

from ... import prefs                    # per-user generator prefs + feedback log
from .. import theme as T
from .. import widgets as W
from ._base import Tab


def _finite_pair(v):
    """(x, y) floats if v is a finite 2-vector, else None (NaN/null-safe)."""
    try:
        x, y = float(v[0]), float(v[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _pt_in_tri(p, v) -> bool:
    """True if point ``p=(x,y)`` lies in triangle ``v`` (3x2 [x,y])."""
    if v is None:
        return False
    (x, y) = p
    (x1, y1), (x2, y2), (x3, y3) = [(float(a), float(b)) for a, b in v]
    d1 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d2 = (x - x3) * (y2 - y3) - (x2 - x3) * (y - y3)
    d3 = (x - x1) * (y3 - y1) - (x3 - x1) * (y - y1)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)

def _pt_in_poly(p, poly) -> bool:
    """True if ``p=(x,y)`` is inside polygon ``poly`` (Nx2), by even-odd ray
    casting. Pure Python on purpose: this module must import with the autodraw
    extras absent (that is what the degraded UI is for), so no numpy here."""
    if poly is None or len(poly) < 3:
        return False
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if (yi > y) != (yj > y) and \
                x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _poly_area(poly) -> float:
    """Shoelace area of ``poly`` (Nx2)."""
    n = len(poly)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


# Set this env var to force the degraded (deps-missing) UI for screenshots.
_FORCE_DEGRADED = "BEAMXPLORER_GUI_NO_AUTODRAW"


def _rgb_hex(rgb) -> str:
    return "#%02X%02X%02X" % (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _try_import_autodraw():
    """Import the AutoDraw stack; return a module bundle or None."""
    if os.environ.get(_FORCE_DEGRADED):
        return None
    try:
        import numpy as np
        from PIL import Image
        from beamxplorer import autodraw as ad
        from beamxplorer import project
        from beamxplorer.electrodes import pipeline, pads
        from beamxplorer.electrodes import generate as gen
        from beamxplorer.electrodes import _imageops as io
        from beamxplorer.electrodes import (pick_triangle,
                                            pick_triangle_by_click_v2)
        from beamxplorer.electrodes import recognizer
        from beamxplorer.electrodes import gdsexport
        from beamxplorer.electrodes import smartselect
        from beamxplorer.electrodes import scan
        from beamxplorer.electrodes import census
        from beamxplorer.electrodes import hallbar
        from beamxplorer.electrodes import testpattern
        from beamxplorer.electrodes import drc
        from beamxplorer.electrodes import terminalmap
        from beamxplorer.electrodes.geometry import offset_polyline
    except Exception:
        return None
    mods = {"np": np, "Image": Image, "ad": ad, "project": project,
            "offset_polyline": offset_polyline, "gdsexport": gdsexport,
            "smartselect": smartselect, "scan": scan, "census": census,
            "hallbar": hallbar, "testpattern": testpattern, "drc": drc,
            "terminalmap": terminalmap,
            "pipeline": pipeline, "pads": pads, "gen": gen, "io": io,
            # NOTE: no raw "detect_contact_pads" entry on purpose. Its min-area
            # gate is RELATIVE to the array handed to it, so calling it on a
            # full-res frame silently drops every pad (see _compute_rich). Pad
            # detection goes through gen.detect_pads_in_region, which holds the
            # floor absolute. The raw function is still reachable as
            # _mods["pads"].detect_contact_pads for a genuinely small region.
            "pick_triangle": pick_triangle,
            "pick_triangle_by_click_v2": pick_triangle_by_click_v2,
            "recognizer": recognizer}
    try:                                   # scan+stitch (optional; needs a rig)
        from beamxplorer import autorun
        mods["autorun"] = autorun
    except Exception:
        mods["autorun"] = None
    try:                                   # fast direct blit (avoids PNG encode)
        from PIL import ImageTk
        mods["ImageTk"] = ImageTk
    except Exception:
        mods["ImageTk"] = None
    return mods


# The canvas's REQUESTED size — a 4:3 floor, not its real size: it fills the left
# column and re-fits on <Configure>, so on any real monitor it is much larger.
# The request is what has to fit inside the cockpit's 980x680 minsize alongside
# the side column, so it stays modest on purpose.
_VIEW_W = 560
_VIEW_H = 420

# Floor for the side column's width. It grows to whatever the params need (see
# _build_side), so this only matters when they need less.
_SIDE_W = 300

# Half-width (px) of the native-res crop handed to a v1/v2 click picker, matching
# auto_pattern's `gui_pick(win=700)` / `--win` default. The pickers are
# click-LOCAL (v1 grows a box under the click; v2 takes its tolerance from the
# local contrast against a ring at r=80..200 px around the click), so cropping is
# quality-neutral -- it just stops v2 running whole-frame morphology it never
# reads. See `_click_pick`.
_CLICK_WIN = 700

# Smallest manual triangle (px^2) the draw tool will accept. Three corners in a
# line have ~0 area and are not a flake; a degenerate triangle would also hand
# the router a proxy with no interior to anchor contacts in.
_MIN_DRAW_AREA_PX = 1.0

# An outline bigger than this multiple of the picked triangle is a leaked fill,
# not the flake. Generous on purpose: a real triangle inscribes its flake, so an
# honest outline is only modestly larger (a concave or notched flake can exceed
# its fitted triangle). A leak overshoots by 100x-40000x, so anything in between
# is comfortably clear of both.
_OUTLINE_MAX_TRI_RATIO = 8.0

# Absolute ceiling for a click-grown mask, in px, as a multiple of the click
# crop. A flake occupying more than this much of a +/-700px window around the
# click is the fill walking the substrate, not a flake.
_SMART_MAX_AREA_PX = 0.10 * (2 * _CLICK_WIN) ** 2

# The scene's objects grouped by kind, each with a colour + visibility toggle
# (canvas) and a GDS layer assignment (export). Mirrors the bench's
# BUILTIN_LAYERS, but split one-per-GDS-kind so a layer maps to exactly one
# gdsexport entry and its number can be reassigned without ambiguity.
#
# ``gds`` is a key into gdsexport.LAYER_MAP, or None for a view-only layer that
# is never written (a traced outline and the detected substrate pads are
# reference marks, not metal). ``cats`` are the geometry lists a layer draws.
# Colours default to today's overlay palette, so the canvas looks unchanged
# until someone recolours a layer.
#
# NOTE: hiding a layer only hides it. Export always writes every layer that has
# a GDS assignment — on a litho tool, a decluttering click must never silently
# drop metal from the mask.
_LAYER_DEFS = [
    # (key, name, colour, gds key, geometry categories)
    ("target",   "Targets",       None,        "material", ("triangle",)),
    ("outline",  "Outlines",      "#00ff9d",   None,       ("outline",)),
    ("contact",  "Contacts",      None,        "contact",  ("contacts",)),
    ("lead",     "Leads",         None,        "lead",     ("leads",)),
    ("pad",      "Pads",          None,        "pad",      ("padrects",)),
    ("detected", "Detected pads", None,        None,       ("pads",)),
    ("etch",     "Etch",          "#d500f9",   "etch",     ("etch", "channel")),
    ("exposure", "Exposure",      "#ff6d00",   "exposure", ("exposure",)),
]


# Plain-metal patterns of the rich generator: they deposit metal without
# reshaping the flake, and have no registry of their own.
_METAL_PATTERNS = [
    ("2-term FET", "fet2"),
    ("N-term FET", "fetn"),
    ("3-term FET", "fet3"),
    ("Hall bar", "hall"),
]
# The classic 2-parallel + 1-perpendicular T, via pipeline.autodraw_electrodes
# rather than the rich generator.
_LEGACY_PATTERNS = [("3-term T (classic)", "3term")]

# NOTE: the ETCHED shapes no longer offer the Channel-width field. Each now has its
# own dimension field (Shape width, Arm width), and showing channel width as well
# would be two controls driving one number -- the confusion this file already had
# for the rectangle bar. The ENGINE keeps ctx["channel_w"] as a fallback for
# headless callers (`p.get("width", ctx["channel_w"])`); only the GUI stopped
# offering it there. Channel width remains a real control for fet2 / fetn, whose
# etched channel has no other field.

# shape_params key -> (field attr, patterns that use it, value is a LENGTH).
# Lengths are entered in µm and converted to px; ratios and angles are not.
# "cross" is included for "length" because its fitter reads
# ``arm_len``, falling back to ``length``.
#: Every etched shape, for the params that apply to all of them (edge clearance,
#: minimum feature). A literal because _SHAPE_PARAMS is built at import, before the
#: engine is loaded -- test_every_etch_shape_takes_the_shared_params guards the drift.
_ETCH_SHAPES_GUI = ("hallbar", "rect_bar", "cross", "ribbon", "corbino")

_SHAPE_PARAMS = [
    ("length", "_shape_len", ("hallbar", "rect_bar", "cross", "ribbon"), True),
    ("width", "_shape_width", ("hallbar", "rect_bar", "ribbon"), True),
    ("arm_len", "_arm_len", ("hallbar",), True),
    ("arm_w", "_arm_w", ("hallbar", "cross"), True),
    ("margin", "_etch_clear", _ETCH_SHAPES_GUI, True),
    ("min_width", "_min_feat", _ETCH_SHAPES_GUI, True),
    ("aspect", "_shape_aspect", ("hallbar", "rect_bar", "ribbon"), False),
    ("neck_w", "_neck_w", ("ribbon",), True),
    ("neck_len", "_neck_len", ("ribbon",), True),
    ("r_out", "_r_out", ("corbino",), True),
    ("r_in", "_r_in", ("corbino",), True),
    ("slot_deg", "_slot_deg", ("corbino",), False),
]


def _pattern_list(gen):
    """(label, engine code) for the pattern selector.

    The etched shapes are read from the generator's own ``ETCH_SHAPES`` registry
    instead of a list copied here, so a shape added there appears in the GUI
    without a matching edit in this file.

    Their labels take a "+ etch" suffix because the registry calls the etched
    Hall bar "Hall bar" — the exact name of the *unetched* metal ``hall``
    pattern. Two identical dropdown entries would be ambiguous to the operator
    and to ``_pattern_code``'s reverse lookup, and the suffix also keeps
    "Hall bar + etch" reading as it always has.
    """
    out = list(_METAL_PATTERNS)
    for code, spec in gen.ETCH_SHAPES.items():
        label = str(spec.get("label") or code)
        out.append((f"{label[:1].upper()}{label[1:]} + etch", code))
    return out + _LEGACY_PATTERNS


class AutoDrawTab(Tab):

    def __init__(self, master, app):
        super().__init__(master, app)
        # {"x":..,"y":..,"z":..} stage position at the last camera grab —
        # None until a grab completes, or after a file load (not pinned).
        self._grab_pos = None
        self._mods = _try_import_autodraw()
        if self._mods is None:
            self._build_degraded()
            return
        self._build_full()

    # -------------------------------------------------------- degraded mode

    def _build_degraded(self):
        sec = W.Section(self, "AutoDraw", "Optional feature not installed")
        sec.pack(fill="both", expand=True)
        ttk.Label(
            sec.body,
            text="The AutoDraw workbench needs the optional detection and "
                 "geometry libraries.",
            style="Secondary.TLabel", wraplength=520, justify="left"
        ).pack(anchor="w")
        hint = tk.Text(sec.body, height=3, bd=0, relief="flat", bg=T.GRAPHITE,
                       fg=T.ON_DARK, font=T.font("mono", T.FS_SM),
                       padx=T.PAD, pady=T.PAD_S, wrap="word")
        hint.insert("1.0", "pip install -e .[autodraw]\n"
                    "# numpy · pillow · scipy · scikit-image · matplotlib")
        hint.configure(state="disabled")
        hint.pack(fill="x", pady=(T.PAD, 0))
        ttk.Label(sec.body,
                  text="Everything else in the cockpit works without it. "
                       "Restart the cockpit after installing.",
                  style="Muted.TLabel", wraplength=520, justify="left"
                  ).pack(anchor="w", pady=(T.PAD, 0))

    # ------------------------------------------------------------ full mode

    def _build_full(self):
        p = self._mods["pipeline"]
        self._CYAN = _rgb_hex(p.CYAN)
        self._MAGENTA = _rgb_hex(p.MAGENTA)
        self._GOLD = _rgb_hex(p.GOLD)

        # state
        self._img = None            # numpy HxW uint8
        self._photo = None          # PhotoImage for display
        self._view = None           # [ix0, iy0, ix1, iy1] view rect in image px
        self._pan = None            # drag-pan record (see _on_press)
        self._edit = False          # "Edit routes" mode: drag electrode vertices
        self._edrag = None          # active route-handle drag (see _edit_hit)
        self._tdrag = None          # active target-corner drag: a vertex index
        self._draw = False          # "Draw triangle" mode: clicks place corners
        self._draw_pts = []         # corners placed so far (0-2)
        # "Measure scale" mode: drag a line over a feature of known length, type
        # that length in um, and the µm/px scale follows. A third click-redefining
        # mode alongside edit/draw, and mutually exclusive with them for the same
        # reason -- a click cannot mean two things.
        self._measure = False
        self._measure_line = None   # [[ax, ay], [bx, by]] in image px, or None
        self._mdrag = None          # endpoint being dragged (0 or 1), or None
        self._measure_len_px = 0.0  # cached length of the current line
        self._route_meta = {}       # params/pattern/force/drawn of the in-flight route
        self._touchpad = False      # laptop touchpad navigation mode
        self._img_path = None       # source image path (saved into a project)
        self._proj_path = None      # the .adproj this session was loaded from
        self._pads = None
        # (key, pads) for the rich path — see _compute_rich. Dropped, not just
        # invalidated, whenever the frame changes, so a recycled id() in the key
        # can never alias a stale frame's pads onto a new one.
        self._pads_cache = None
        # The current PICK — what Generate / G act on. `_last_click` is where the
        # operator clicked; `_last_tri` is set only when they drew the triangle
        # themselves, and then it overrides the detector on every re-route (a
        # re-pick would throw the correction away, which is the whole point of
        # having drawn it).
        self._last_click = None
        self._last_tri = None
        # The pending TARGET: the fitted shape Generate acts on, with draggable
        # corners. See the two-step generation block. None = nothing picked.
        self._pending = None
        self._route_failed = False  # the last route failed -> Force is worth offering
        self._result = None         # the most-recently routed device (for status)
        self._devices = []          # ALL routed devices: {res, obst, padc}
        # Whole-frame scan (scan.find_targets): CANDIDATES are outlined, not
        # routed. Clicking one adopts its fit as the pending target; Route all
        # walks `_route_queue` through the ordinary route path, one at a time,
        # so every device still sees the ones before it as obstacles.
        self._candidates = []       # list[scan.Target]
        # Alignment layer: feature OUTLINES thresholded from the scanned/loaded
        # image (substrate grid, pads, cross-marks), in full-frame px. They ride
        # GDS layer 63 on export so the maskless-litho tool can register to the
        # real substrate. Image-derived, not device geometry -- kept separate.
        self._align_polys = []
        # A standalone pad ARRAY (testpattern.pad_array) drawn as an overlay in
        # full-frame px. Exported on the contact layer, so it lands with the
        # device metal it is the landing grid for. Not a device, not detected pads.
        self._pad_array = []
        # An optional ProcessProfile (electrodes/process.py). None == today's behaviour:
        # the export DRC checks hard shorts only. Set one and it uses that process's
        # lift-off minimum gap instead, which flags shapes close enough to merge.
        self._profile = None
        self._route_queue = []      # candidates Route-all has yet to route
        self._routing_all = False   # a Route-all batch is in flight
        self._routed_all_n = 0      # device count that batch would reach if all ok
        self._design_polys_px = None
        self._um_per_px = None
        self._mosaic = None         # MosaicMap from the last scan (px<->stage)

        # LEFT is the workbench and NOTHING else, so the canvas gets the whole
        # column. Frame Source and Scan & Stitch used to sit in this stack and
        # charged the canvas ~300 px of height between them; the source is now a
        # toolbar row above the view, and Scan & Stitch is a collapsed panel in
        # the side column. Neither may go back into this stack: a section here
        # competes with the canvas for height, and the loser is whichever one is
        # packed second (measured: an expanded Scan & Stitch simply never mapped
        # at 1229x691, because the canvas had already claimed the cavity).
        #
        # RIGHT scrolls. Stacked, its sections are ~1050 px tall against the
        # ~790 px a 1080p screen leaves — so the Run Strip's last step was below
        # the window, and a step you cannot reach is a step that does not exist.
        left = ttk.Frame(self, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        right, rbody = self._build_side(self)
        right.pack(side="left", fill="y", padx=(T.PAD_L, 0))

        # Patterns come from the generator's registry (see _pattern_list), and
        # which of them the rich generator handles is the pipeline's own
        # RICH_PATTERNS — the same set it routes by, so the panel can never
        # disagree with the engine about what a pattern is.
        self._patterns = _pattern_list(self._mods["gen"])
        self._rich = tuple(self._mods["pipeline"].RICH_PATTERNS)
        self._all = tuple(c for _l, c in self._patterns)
        self._layers = self._default_layers()

        self._build_canvas(left)    # mounts the frame-source toolbar itself
        self._build_params(rbody)
        self._build_layers(rbody)
        self._build_runstrip(rbody)
        self._build_find(rbody)     # collapsed: whole-frame target scan
        self._build_calib(rbody)    # collapsed: measure a line -> set µm/px
        self._build_align(rbody)    # collapsed: image -> alignment layer (GDS 63)
        self._build_padarray(rbody) # collapsed: a regular grid of contact pads
        self._build_scan()          # off-canvas state; opened via the Scan… button
        self._side_wheel()          # the column is built; give it a mouse wheel
        self._update_gate()         # panel starts at step 1, not falsely live

        # First run: create this user's prefs seeded from the shared admin
        # defaults, then load the params for the current pattern
        # (BUILTIN <- admin[_default,pattern] <- user[_default,pattern]).
        try:
            prefs.ensure_user_seeded()
            self._load_pattern_prefs()
        except Exception:
            pass

    # ------------------------------------------------------- layout scaffolding

    def _build_side(self, parent):
        """The right-hand column: the same sections, in a vertical scroller.

        Returns ``(holder, body)`` — pack the holder, build into the body. The
        param stack is taller than a 1080p window can show once Pattern, Layers
        and the Run Strip are stacked, and a panel whose bottom is simply not
        reachable is a panel whose Run Strip does not exist. It scrolls instead,
        and the scrollbar appears only when there is something to scroll.
        """
        holder = ttk.Frame(parent, style="TFrame")
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        cv = tk.Canvas(holder, bg=T.BG, highlightthickness=0, bd=0,
                       width=_SIDE_W, takefocus=0)
        cv.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(holder, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        body = ttk.Frame(cv, style="TFrame")
        win = cv.create_window(0, 0, anchor="nw", window=body)
        self._side = SimpleNamespace(canvas=cv, bar=sb, body=body)

        def _sync(_e=None):
            # Width follows the content, as the un-scrolled column's did: a
            # fixed one would clip a field rather than scroll to it, and this
            # scroller only ever scrolls vertically.
            w = max(_SIDE_W, body.winfo_reqwidth())
            cv.itemconfigure(win, width=w)
            cv.configure(width=w, scrollregion=cv.bbox("all"))
            need = body.winfo_reqheight() > cv.winfo_height()
            if need and not sb.winfo_ismapped():
                sb.grid(row=0, column=1, sticky="ns")
            elif not need and sb.winfo_ismapped():
                sb.grid_remove()
                cv.yview_moveto(0.0)        # nothing below; don't strand the view

        body.bind("<Configure>", _sync)
        cv.bind("<Configure>", _sync)
        return holder, body

    def _side_wheel(self):
        """Give the side column a mouse wheel.

        Bound per widget, NEVER with bind_all — the wheel means zoom-on-cursor
        over the workbench canvas and pan in touchpad mode, and a global binding
        would let a scroll aimed at the view move this column instead (and vice
        versa). Entries and comboboxes keep their own wheel behaviour.
        """
        cv, sb = self._side.canvas, self._side.bar

        def _wheel(event):
            if not sb.winfo_ismapped():      # nothing to scroll -> not our event
                return None
            cv.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

        stack = [self._side.body]
        while stack:
            w = stack.pop()
            stack.extend(w.winfo_children())
            if w.winfo_class() in ("TCombobox", "TEntry", "Entry", "Spinbox"):
                continue
            w.bind("<MouseWheel>", _wheel, add="+")
        cv.bind("<MouseWheel>", _wheel, add="+")

    def _collapsible(self, parent, title, subtitle="", expanded=False):
        """A Section whose body folds away behind a +/- toggle in its header.

        For the things that are set once a session and then cost the workbench
        height for the rest of it."""
        sec = W.Section(parent, title, subtitle)
        btn = ttk.Button(sec.header_right, style="Ghost.TButton", width=3)
        state = {"open": True}                       # Section packs its body

        def _set(open_):
            state["open"] = open_
            if open_:
                sec.body.pack(fill="both", expand=True, padx=T.PAD_L,
                              pady=(0, T.PAD_L))
            else:
                sec.body.pack_forget()
            btn.configure(text=("-" if open_ else "+"))

        btn.configure(command=lambda: _set(not state["open"]))
        btn.pack(side="right")
        _set(bool(expanded))
        sec.set_open = _set                          # for tests / callers
        sec.is_open = lambda: state["open"]
        return sec

    def _build_canvas(self, parent):
        sec = W.Section(parent, "Workbench",
                        "Click a flake to fit a target · G generates it · "
                        "drag to pan · wheel to zoom")
        sec.pack(fill="both", expand=True)
        self._wb_sec = sec          # nothing else may be packed beside it
        self._status_chip = sec.add_chip("status", "No image", T.MUTED)
        self._build_source(sec.body)          # the frame-source toolbar row
        wrap = tk.Frame(sec.body, bg=T.GRAPHITE, width=_VIEW_W, height=_VIEW_H)
        wrap.pack(fill="both", expand=True, pady=(T.PAD_S, 0))
        wrap.pack_propagate(False)
        self.canvas = tk.Canvas(wrap, bg=T.GRAPHITE, highlightthickness=0,
                                bd=0, width=_VIEW_W, height=_VIEW_H)
        self.canvas.pack(fill="both", expand=True)
        # Empty-state prompt ONLY. It is a canvas item, so the first
        # _render_view's `canvas.delete("all")` destroys it — which is fine for
        # "open an image" (by then you have) but makes it the wrong place to
        # document the keys. Those live in the permanent label below instead.
        self._hint = self.canvas.create_text(
            10, 10, anchor="nw", fill=T.ON_DARK_MUTED,
            font=T.font("mono", T.FS_SM),
            text="Grab from camera or open an image, then click a flake.")
        c = self.canvas
        # left button = click-to-route OR drag-pan (disambiguated by movement);
        # middle button = always pan; wheel = zoom on cursor; WASD/arrows = pan.
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_motion)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Double-Button-1>", self._finish_draw_key, add="+")   # close a drawn shape
        c.bind("<ButtonPress-2>", self._on_press_mid)
        c.bind("<B2-Motion>", self._on_motion)
        c.bind("<ButtonRelease-2>", self._on_release)
        c.bind("<Button-3>", self._show_elec_menu)          # route edit menu
        c.bind("<MouseWheel>", self._on_wheel)              # mode-dependent
        c.bind("<Shift-MouseWheel>", self._on_wheel_hpan)   # horizontal two-finger
        c.bind("<Control-MouseWheel>", self._wheel_zoom)    # pinch / ctrl+scroll
        c.configure(takefocus=True)
        c.bind("<Enter>", lambda e: c.focus_set())
        for seq, (a, b) in {"a": (-0.2, 0), "Left": (-0.2, 0),
                            "d": (0.2, 0), "Right": (0.2, 0),
                            "w": (0, -0.2), "Up": (0, -0.2),
                            "s": (0, 0.2), "Down": (0, 0.2)}.items():
            key = f"<Key-{seq}>" if len(seq) == 1 else f"<{seq}>"
            c.bind(key, lambda e, x=a, y=b: self._pan_key(x, y))
        for key, _lbl, _what in self._canvas_keys():
            for seq in self._key_seqs(key):
                # Route through _fire_key rather than capturing the action here,
                # so the registry below is the ONE place a key's meaning lives.
                c.bind(seq, lambda e, k=key: self._fire_key(k), add="+")
        c.bind("<Configure>", lambda e: self._img is not None and self._repaint())
        # The touchpad toggle and the permanent key list used to be two rows under
        # the canvas, costing ~58 px of its height for things read once. They now
        # live in the Help popup (see _help_dialog). `_touch_var` is created here
        # so it persists whether or not the popup is open.
        self._touch_var = tk.BooleanVar(value=False)

    def _help_dialog(self):
        """Navigation help: the canvas keys and the touchpad toggle.

        The key list stays generated from `_key_hint_text()` -- the SAME registry
        the bindings come from -- so a key still cannot be added without the
        operator being told, it is just told here rather than on a permanent row."""
        dlg = tk.Toplevel(self.app.root)
        dlg.title("AutoDraw — navigation help")
        dlg.configure(bg=T.CARD)
        dlg.transient(self.app.root)
        W.set_window_icon(dlg)
        ttk.Label(dlg, text="Mouse", style="SectionTitle.TLabel"
                  ).pack(anchor="w", padx=T.PAD_L, pady=(T.PAD_L, T.PAD_S))
        ttk.Label(dlg, text="Click a flake to fit a target · drag to pan · wheel "
                  "zooms on the cursor · middle-drag always pans · right-click a "
                  "route to edit it.", style="Muted.TLabel", wraplength=360,
                  justify="left").pack(anchor="w", padx=T.PAD_L)
        ttk.Label(dlg, text="Keys over the view", style="SectionTitle.TLabel"
                  ).pack(anchor="w", padx=T.PAD_L, pady=(T.PAD_L, T.PAD_S))
        ttk.Label(dlg, text=self._key_hint_text(), style="Muted.TLabel",
                  wraplength=360, justify="left").pack(anchor="w", padx=T.PAD_L)
        ttk.Checkbutton(dlg, variable=self._touch_var, style="TCheckbutton",
                        command=self._toggle_touchpad,
                        text="Touchpad mode — two-finger scroll pans · Shift "
                             "scroll = horizontal · Ctrl scroll / pinch = zoom"
                        ).pack(anchor="w", padx=T.PAD_L, pady=(T.PAD_L, 0))
        ttk.Button(dlg, text="Done", style="Accent.TButton", command=dlg.destroy
                   ).pack(anchor="e", padx=T.PAD_L, pady=T.PAD_L)
        self._help_win = dlg
        return dlg

    # ------------------------------------------------------------ canvas keys
    #
    # Ported from auto_pattern's HOTKEYS registry (recognize.py), which exists so
    # a key cannot be added without also being documented. Same idea, smaller
    # scope: every ACTION key on the workbench canvas is listed here once, and
    # _build_canvas binds from this list while _key_hint_text renders it into the
    # note under the canvas.
    #
    # Bound on the CANVAS, never with bind_all. The canvas grabs focus on
    # <Enter>, and these letters mean something else elsewhere in the cockpit —
    # WASD pans here but MOVES THE STAGE on the camera tab. A global binding
    # would let a keystroke aimed at this tab drive the rig.

    def _canvas_keys(self):
        """``(key, label, what it does)`` for every action key on the canvas.

        Built fresh per call; ``_fire_key`` resolves the action by key, so this
        list is the single source of truth for both the binding and the hint.
        """
        return [
            ("g", "G", "generate the picked target"),
            ("f", "F", "fit the view"),
            ("plus", "+", "zoom in"),
            ("minus", "-", "zoom out"),
            ("Return", "Enter", "close the drawn shape"),
            ("Delete", "Del", "clear the current pick"),
            ("Control-s", "Ctrl+S", "save the project"),
            ("Control-o", "Ctrl+O", "open a project"),
            ("Control-e", "Ctrl+E", "export GDS"),
            ("Escape", "Esc", "cancel drawing / measuring"),
        ]

    def _key_action(self, key):
        return {"g": self._reroute,
                "f": self._fit_and_repaint,
                "plus": lambda: self._zoom_view(0.8),
                "minus": lambda: self._zoom_view(1.25),
                "Return": self._finish_draw_key,
                "Delete": self._delete_key,
                "Control-s": self._save_project,
                "Control-o": self._load_project,
                "Control-e": self._export_gds,
                "Escape": self._cancel_modes}.get(key)

    def _delete_key(self, _e=None):
        """Del over the view: clear the CURRENT pick (the fitted-but-not-committed target
        and the click that made it). Deliberately does NOT remove committed devices -- there
        is no undo, so that stays behind 'Clear all' and the right-click menu."""
        if self._pending is None and self._last_click is None:
            return
        self._pending = None
        self._last_click = None
        self._last_tri = None
        self._route_failed = False
        self._repaint()
        self._update_gate()
        self._set_status("Cleared the current pick", T.MUTED)

    def _zoom_view(self, factor):
        """Keyboard zoom, anchored on the view CENTRE (the +/- twin of _wheel_zoom, which
        anchors on the cursor). ``factor`` < 1 zooms in."""
        if self._img is None:
            return
        x0, y0, x1, y1 = self._view
        xd = (x0 + x1) / 2.0; yd = (y0 + y1) / 2.0
        nx0 = xd + (x0 - xd) * factor; nx1 = xd + (x1 - xd) * factor
        ny0 = yd + (y0 - yd) * factor; ny1 = yd + (y1 - yd) * factor
        if (nx1 - nx0) < 8 or (ny1 - ny0) < 8:              # max zoom-in
            return
        h, w = self._img.shape[:2]
        if (nx1 - nx0) > 8 * w and (ny1 - ny0) > 8 * h:     # too far out -> refit
            self._fit_view(); self._repaint(); return
        self._view = [nx0, ny0, nx1, ny1]
        self._repaint()

    def _finish_draw_key(self, _e=None):
        """Enter / double-click. A no-op outside draw mode, so the key stays predictable."""
        if self._draw:
            self._finish_draw()

    def _fire_key(self, key):
        fn = self._key_action(key)
        if fn is not None:
            fn()

    @staticmethod
    def _key_seqs(key):
        """Tk sequences for a registry key — both cases for a bare letter, so a
        stray Caps Lock does not make the key look broken."""
        if key == "plus":                    # +, with or without Shift, and the numpad
            return ["<plus>", "<equal>", "<KP_Add>"]
        if key == "minus":
            return ["<minus>", "<KP_Subtract>"]
        if key.startswith("Control-") and len(key) == len("Control-") + 1:
            c = key[-1]                       # bind both cases -> fires regardless of Shift
            return [f"<Control-{c.lower()}>", f"<Control-{c.upper()}>"]
        if len(key) == 1:
            return [f"<Key-{key.lower()}>", f"<Key-{key.upper()}>"]
        return [f"<{key}>"]

    def _key_hint_text(self):
        keys = " · ".join(f"{lbl} {what}"
                          for _k, lbl, what in self._canvas_keys())
        return f"Keys over the view:  {keys} · WASD / arrows pan"

    def _fit_and_repaint(self):
        if self._img is None:
            return
        self._fit_view()
        self._repaint()

    def _build_source(self, parent):
        """The frame-source + I/O TOOLBAR, one row directly above the view.

        Everything that starts or saves a session lives here so the operator never
        leaves the picture to do it: grab / open a frame, open the Scan popup,
        save / open a project, read or set the scale. Scan & Stitch and the
        project buttons used to be sections/rows elsewhere; folding them onto this
        line is what buys the canvas its height back (~90 px vs the old stack).
        The keys and touchpad toggle move behind the Help button on the right."""
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill="x")

        def _sep():
            ttk.Separator(row, orient="vertical").pack(side="left", fill="y",
                                                       padx=T.PAD, pady=1)

        self._grab_btn = ttk.Button(row, text="Grab From Camera",
                                    style="Accent.TButton",
                                    command=self._grab_camera)
        self._grab_btn.pack(side="left")
        self._open_btn = ttk.Button(row, text="Open Image…", style="TButton",
                                    command=self._open_image)
        self._open_btn.pack(side="left", padx=(T.PAD_S, 0))
        ttk.Button(row, text="Scan…", style="TButton",
                   command=self._scan_dialog).pack(side="left", padx=(T.PAD_S, 0))
        _sep()
        ttk.Button(row, text="Save…", style="Ghost.TButton",
                   command=self._save_project).pack(side="left")
        ttk.Button(row, text="Open…", style="Ghost.TButton",
                   command=self._load_project).pack(side="left", padx=(T.PAD_S, 0))
        _sep()
        self._upp = W.LabeledField(row, "Scale", unit="µm/px", width=8,
                                   initial="0.5076")
        self._upp.pack(side="left")
        self._upp_prov = ttk.Label(row, text="default (1.97 px/µm)",
                                   style="Muted.TLabel")
        self._upp_prov.pack(side="left", padx=(T.PAD_S, 0))
        # Help sits at the far right: navigation keys + the touchpad toggle, out
        # of the way until wanted (see _help_dialog).
        ttk.Button(row, text="Help", style="Ghost.TButton",
                   command=self._help_dialog).pack(side="right")

    def _build_find(self, parent):
        """Whole-frame target scan. Distinct from "Scan & Stitch" below, which
        moves the STAGE: this one only reads the frame already loaded."""
        sec = self._collapsible(
            parent, "Find Targets",
            "Sweep the whole frame in tiles; outlines first, routing is your call",
            expanded=False)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._find_sec = sec
        self._find_min = W.LabeledField(sec.body, "Min side", unit="um",
                                        width=8, initial="2")
        self._find_min.pack(fill="x")
        self._find_max = W.LabeledField(sec.body, "Max side", unit="um",
                                        width=8, initial="0")
        self._find_max.pack(fill="x")
        # The ML class gate has THREE states, and the engine spells them
        # `include_classes=None` (off) / `[]` (crystalline only) / `[...]` (plus
        # those) -- so the panel needs both a switch and a field, or "crystalline
        # only" would be unreachable. Off by DEFAULT: the classifier's
        # crystalline recall is ~25%, so gating strictly drops real flakes.
        self._find_gate = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="ML class gate (crystalline only)",
                        variable=self._find_gate,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        self._find_cls = W.LabeledField(sec.body, "Also keep", unit="",
                                        width=22, initial="")
        self._find_cls.pack(fill="x")
        self._find_blob = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Accept non-triangular blobs",
                        variable=self._find_blob,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        brow = ttk.Frame(sec.body, style="Card.TFrame")
        brow.pack(fill="x", pady=(T.PAD_S, 0))
        self._find_btn = ttk.Button(brow, text="Find targets",
                                    style="Accent.TButton", command=self._do_find)
        self._find_btn.pack(side="left")
        self._findall_btn = ttk.Button(brow, text="Route all", style="TButton",
                                       command=self._route_all)
        self._findall_btn.pack(side="left", padx=(T.PAD, 0))
        ttk.Button(brow, text="Clear", style="TButton",
                   command=self._clear_candidates).pack(side="left",
                                                        padx=(T.PAD, 0))
        self._find_note = ttk.Label(
            sec.body, text="Outlines every flake in the frame. Nothing is routed "
            "until you click one, or press Route all.", style="Muted.TLabel",
            wraplength=240, justify="left")
        self._find_note.pack(anchor="w", pady=(T.PAD_S, 0))
        self._findall_btn.state(["disabled"])

    def _build_calib(self, parent):
        """Set the µm/px scale by measuring a feature of known length on the view.

        Drag a line across something whose real size is known (a stage-micrometer
        tick, a pre-patterned mark, a scale bar), type that length in µm, and the
        Scale field in the toolbar follows. The result is exactly what everything
        downstream reads through `_ppu()`, so it feeds routing, Find, GDS export
        and the project file with no separate plumbing."""
        sec = self._collapsible(
            parent, "Measure Scale",
            "Drag a line to measure in um; or type a known length to set µm/px",
            expanded=False)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._calib_scale_sec = sec
        self._measure_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Measure on view (drag a line)",
                        variable=self._measure_var, style="TCheckbutton",
                        command=self._toggle_measure).pack(anchor="w")
        self._measure_px_lbl = ttk.Label(sec.body, text="Line: — px",
                                          style="Secondary.TLabel")
        self._measure_px_lbl.pack(anchor="w", pady=(T.PAD_S, 0))
        self._measure_um = W.LabeledField(sec.body, "Known length", unit="µm",
                                          width=8, initial="")
        self._measure_um.pack(fill="x")
        ttk.Button(sec.body, text="Set scale from line", style="Accent.TButton",
                   command=self._apply_measure_scale).pack(anchor="w",
                                                           pady=(T.PAD_S, 0))
        ttk.Label(sec.body, text="Zoom in first for a tighter measurement. Both "
                  "endpoints stay draggable; Esc leaves the mode.",
                  style="Muted.TLabel", wraplength=240,
                  justify="left").pack(anchor="w", pady=(T.PAD_S, 0))

    _ALIGN_HI = "#38BDF8"       # alignment-layer outlines on the canvas (GDS 63)

    def _build_align(self, parent):
        """Turn the scanned / loaded image into an ALIGNMENT layer.

        Thresholds the substrate's own features (the bright grid squares / pads /
        cross-marks) into outlines and rides them out on GDS layer 63, so the
        maskless-litho tool can register the pattern to the real chip -- the
        pre-scan-then-align workflow (see docs/resist_contrast.md). Reuses the
        engine's `census.polygonize_threshold`, the same routine the recognition
        GUI uses, so the two produce the identical layer."""
        sec = self._collapsible(
            parent, "Alignment Layer",
            "Threshold the image's own features onto GDS layer 63 for registration",
            expanded=False)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._align_sec = sec
        self._align_thresh = W.LabeledField(sec.body, "Threshold", unit="0-1",
                                            width=8, initial="")
        self._align_thresh.pack(fill="x")
        self._align_bright = tk.BooleanVar(value=True)
        ttk.Checkbutton(sec.body, text="Bright features (uncheck for dark marks)",
                        variable=self._align_bright,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        self._align_view_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Current view only (else whole frame)",
                        variable=self._align_view_only,
                        style="TCheckbutton").pack(anchor="w")
        brow = ttk.Frame(sec.body, style="Card.TFrame")
        brow.pack(fill="x", pady=(T.PAD_S, 0))
        ttk.Button(brow, text="Generate from image", style="Accent.TButton",
                   command=self._gen_align).pack(side="left")
        ttk.Button(brow, text="Clear", style="TButton",
                   command=self._clear_align).pack(side="left", padx=(T.PAD, 0))
        self._align_lbl = ttk.Label(sec.body, text="No alignment features yet.",
                                    style="Muted.TLabel", wraplength=240,
                                    justify="left")
        self._align_lbl.pack(anchor="w", pady=(T.PAD_S, 0))
        # The other registration mechanism: local cross fiducials around each
        # routed device (GDS 63 too). Independent of the image-derived features.
        self._align_marks_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Also add local marks around each device",
                        variable=self._align_marks_var,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        # Slice each device into its OWN GDS file, so the litho tool exposes them
        # separately -- each re-registered to its local marks. This is how per-area
        # local alignment bounds placement error to the local marks instead of the
        # whole field. Pairs naturally with the marks above.
        self._slice_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Export one file per device (for separate "
                        "exposure / local alignment)", variable=self._slice_var,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        ttk.Label(sec.body, text="Slicing writes <name>_dev1.gds, _dev2.gds … — turn "
                  "on the local marks so each slice carries its own fiducials.",
                  style="Muted.TLabel", wraplength=240,
                  justify="left").pack(anchor="w", pady=(T.PAD_S, 0))

    def _gen_align(self):
        """Threshold the image into alignment-layer outlines (blank = Otsu auto)."""
        if self._img is None:
            self._set_status("Load or grab a frame first", T.AMBER)
            return
        census = self._mods.get("census")
        if census is None:
            self._set_status("Alignment layer unavailable in this build", T.AMBER)
            return
        np = self._mods["np"]
        try:
            thr = self._opt_float(self._align_thresh)
        except ValueError:
            self._set_status("Threshold must be a number in 0-1 (or blank)", T.RED)
            return
        h, w = self._img.shape[:2]
        if self._align_view_only.get() and self._view is not None:
            x0, y0, x1, y1 = self._view
            x0 = max(0, int(x0)); y0 = max(0, int(y0))
            x1 = min(w, int(x1)); y1 = min(h, int(y1))
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        if x1 - x0 < 8 or y1 - y0 < 8:
            self._set_status("Alignment: region too small — zoom out or pan in", T.AMBER)
            return
        # Memory-bound the read to a ~2000 px long side, then scale the polys back
        # to full-frame px -- the same bound the recognition GUI uses so neither
        # loads a full ~129 MP frame.
        step = max(1, int(max(x1 - x0, y1 - y0) / 2000))
        crop = np.asarray(self._img[y0:y1:step, x0:x1:step])
        gray = crop if crop.ndim == 2 else crop[..., :3].mean(axis=2)
        bright = bool(self._align_bright.get())
        polys = census.polygonize_threshold(gray, thr, bright=bright,
                                            min_area=20, approx_tol=1.5)
        scaled = [np.asarray(p, float) * step + np.array([x0, y0], float)
                  for p in polys]
        self._align_polys = scaled
        self._repaint()
        self._align_lbl.configure(
            text=(f"{len(scaled)} feature(s) on the alignment layer (GDS 63), "
                  f"from the {'bright' if bright else 'dark'} threshold. They "
                  f"export with the devices.") if scaled
            else "No features found — try the other polarity or a set threshold.",
            foreground=T.INK_SECONDARY if scaled else T.AMBER)
        self._set_status(
            f"Alignment layer: {len(scaled)} feature(s)" if scaled
            else "Alignment: no features at that threshold",
            T.GREEN if scaled else T.AMBER)

    def _clear_align(self):
        self._align_polys = []
        self._repaint()
        self._align_lbl.configure(text="No alignment features yet.",
                                  foreground=T.MUTED)
        self._set_status("Alignment layer cleared", T.MUTED)

    def _draw_align(self):
        """The image-derived alignment outlines on the canvas. Tagged 'alignui',
        like the other non-device overlays, so the layer accounting never counts
        them as metal."""
        t = self._img_to_canvas
        for poly in self._align_polys:
            pts = []
            for vx, vy in poly:
                pts += list(t(float(vx), float(vy)))
            if len(pts) >= 6:
                self.canvas.create_polygon(pts, outline=self._ALIGN_HI, fill="",
                                           width=1, tags="alignui")

    # ------------------------------------------------------------- pad array

    _PADARRAY_HI = "#C0A000"        # the generated pad grid on the canvas

    def _build_padarray(self, parent):
        """Lay down a regular grid of square contact pads -- the pre-patterned pad grid a
        device routes to. Sizes are in µm and placed via the current scale, centred on the
        view, so the grid lands on the substrate you are looking at. Exports on the contact
        layer (7) with the device metal, via the shared engine routine
        `testpattern.pad_array`."""
        sec = self._collapsible(
            parent, "Pad Array",
            "A regular grid of contact pads (default 150 µm pads, 100 µm gaps)",
            expanded=False)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._padarray_sec = sec
        self._pa_rows = W.LabeledField(sec.body, "Rows", unit="", width=8, initial="3")
        self._pa_rows.pack(fill="x")
        self._pa_cols = W.LabeledField(sec.body, "Columns", unit="", width=8, initial="3")
        self._pa_cols.pack(fill="x")
        self._pa_pad = W.LabeledField(sec.body, "Pad size", unit="µm", width=8, initial="150")
        self._pa_pad.pack(fill="x")
        self._pa_gap = W.LabeledField(sec.body, "Gap", unit="µm", width=8, initial="100")
        self._pa_gap.pack(fill="x")
        # Ring of pads around a device sitting in the middle. Needs odd rows AND columns --
        # the engine refuses an even side rather than pick one of the four middle cells.
        self._pa_skip_center = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.body, text="Omit centre pad (odd rows/cols)",
                        variable=self._pa_skip_center,
                        style="TCheckbutton").pack(anchor="w", pady=(T.PAD_S, 0))
        brow = ttk.Frame(sec.body, style="Card.TFrame")
        brow.pack(fill="x", pady=(T.PAD_S, 0))
        ttk.Button(brow, text="Generate array", style="Accent.TButton",
                   command=self._gen_padarray).pack(side="left")
        ttk.Button(brow, text="Clear", style="TButton",
                   command=self._clear_padarray).pack(side="left", padx=(T.PAD, 0))
        self._pa_lbl = ttk.Label(sec.body, text="No pad array yet.",
                                 style="Muted.TLabel", wraplength=240, justify="left")
        self._pa_lbl.pack(anchor="w", pady=(T.PAD_S, 0))

    def _gen_padarray(self):
        """Build the pad grid (µm -> px via the scale), centred on the current view."""
        tp = self._mods.get("testpattern")
        if tp is None:
            self._set_status("Pad array unavailable in this build", T.AMBER)
            return
        np = self._mods["np"]
        try:
            rows = int(float(self._pa_rows.get() or 0))
            cols = int(float(self._pa_cols.get() or 0))
            pad_um = float(self._pa_pad.get() or 0)
            gap_um = float(self._pa_gap.get() or 0)
        except ValueError:
            self._set_status("Pad array: rows/cols/size/gap must be numbers", T.RED)
            return
        if rows < 1 or cols < 1 or pad_um <= 0:
            self._set_status("Pad array: need >=1 row/column and a pad size", T.AMBER)
            return
        ppu = self._ppu()
        if self._view is not None:
            cx = (self._view[0] + self._view[2]) / 2.0
            cy = (self._view[1] + self._view[3]) / 2.0
        elif self._img is not None:
            h, w = self._img.shape[:2]
            cx, cy = w / 2.0, h / 2.0
        else:
            cx = cy = 0.0
        skip_center = bool(self._pa_skip_center.get())
        try:
            polys = tp.pad_array(rows, cols, pad=pad_um * ppu, gap=gap_um * ppu,
                                 origin=(cx, cy), centered=True, skip_center=skip_center)
        except ValueError as exc:       # even side with 'omit centre' -- refuse, don't guess
            self._set_status(f"Pad array: {exc}", T.AMBER)
            return
        self._pad_array = [np.asarray(p, float) for p in polys]
        self._repaint()
        hole = " (centre omitted)" if skip_center else ""
        self._pa_lbl.configure(
            text=(f"{rows}x{cols} = {len(self._pad_array)} pads{hole}, {pad_um:g} µm on a "
                  f"{pad_um + gap_um:g} µm pitch. Exports on the contact layer."),
            foreground=T.INK_SECONDARY)
        self._set_status(f"Pad array: {len(self._pad_array)} pads "
                         f"({rows}x{cols})", T.GREEN)

    def _clear_padarray(self):
        self._pad_array = []
        self._repaint()
        self._pa_lbl.configure(text="No pad array yet.", foreground=T.MUTED)
        self._set_status("Pad array cleared", T.MUTED)

    def _draw_padarray(self):
        """The generated pad grid on the canvas. Tagged 'paui', a non-device overlay."""
        t = self._img_to_canvas
        for poly in self._pad_array:
            pts = []
            for vx, vy in poly:
                pts += list(t(float(vx), float(vy)))
            if len(pts) >= 6:
                self.canvas.create_polygon(pts, outline=self._PADARRAY_HI, fill="",
                                           width=1, tags="paui")

    def _do_find(self):
        """Scan the loaded frame for candidate targets. Off the Tk thread: a big
        frame is many tiles, each a full detector run."""
        if self._img is None:
            self._set_status("Load a frame first", T.AMBER)
            return
        scan = self._mods.get("scan")
        if scan is None:
            self._set_status("Target scan unavailable in this build", T.AMBER)
            return
        try:
            ppu = self._ppu()
            lo_um = float(self._find_min.get() or 0)
            hi_um = float(self._find_max.get() or 0)
        except ValueError:
            self._set_status("Min/Max side must be numbers", T.RED)
            return
        classes = [c.strip() for c in self._find_cls.get().split(",") if c.strip()]
        # Naming a class implies the gate -- otherwise the field would sit there
        # accepting input and quietly changing nothing.
        gate_on = bool(self._find_gate.get()) or bool(classes)
        blobs = bool(self._find_blob.get())
        img = self._img
        self._find_btn.state(["disabled"])
        self._set_status("Scanning the frame for targets...", T.AMBER)
        self._find_note.configure(text="Scanning...", foreground=T.AMBER)

        def prog(p):
            # Scan thread: bridge.log is the only thread-safe channel here.
            self.bridge.log(f"find: tile {p.tile_index + 1}/{p.n_tiles} — "
                            f"{p.total} target(s) so far", "info")

        def compute():
            return scan.find_targets(
                img, min_side_px=lo_um * ppu, max_side_px=hi_um * ppu,
                include_classes=(classes if gate_on else None),
                allow_non_triangle=blobs, progress=prog)

        self.bridge.run_compute(compute, on_done=self._found,
                                on_error=self._find_failed)

    def _found(self, targets):
        self._candidates = list(targets or [])
        self._find_btn.state(["!disabled"])
        self._findall_btn.state(["!disabled" if self._candidates else "disabled"])
        self._repaint()
        n = len(self._candidates)
        if n:
            self._set_status(f"{n} target(s) found — click one to select it",
                             T.GREEN)
            self._find_note.configure(
                text=f"{n} outlined. Click one to make it the pending target, "
                     "then Generate — or Route all to do every one.",
                foreground=T.MUTED)
        else:
            self._set_status("No targets passed the filters", T.AMBER)
            self._find_note.configure(
                text="Nothing passed the filters. Lower Min side, turn the class "
                     "gate off, or accept non-triangular blobs.", foreground=T.AMBER)

    def _find_failed(self, msg):
        self._find_btn.state(["!disabled"])
        self._set_status(f"Find targets failed: {msg}", T.RED)
        self._find_note.configure(text=str(msg), foreground=T.RED)
        self.bridge.log(f"find_targets failed: {msg}", "error")

    def _clear_candidates(self):
        """Drop the found candidates. Placed devices are untouched — this clears
        the search, not the design."""
        self._candidates = []
        self._route_queue = []          # also stops a Route-all batch in flight
        self._routing_all = False
        self._findall_btn.state(["disabled"])
        self._repaint()
        self._find_note.configure(text="Cleared.", foreground=T.MUTED)

    def _candidate_at(self, ix, iy):
        """The found candidate under an image-space point, or None."""
        for t in self._candidates:
            tri = getattr(t, "triangle", None)
            if tri is not None and _pt_in_tri((ix, iy), tri):
                return t
        return None

    def _is_routed(self, t) -> bool:
        for dev in self._devices:
            tri = getattr(dev["res"], "triangle", None)
            if tri is not None and _pt_in_tri(tuple(t.centroid), tri):
                return True
        return False

    def _adopt_candidate(self, t):
        """Make a found candidate the pending target. The scan already fitted
        this flake, so re-running the detector on the click could only produce a
        DIFFERENT (not better) fit — adopt the one the operator can see."""
        np = self._mods["np"]
        cx, cy = float(t.centroid[0]), float(t.centroid[1])
        if self._one_step():
            self._do_route(cx, cy, tri=np.asarray(t.triangle, float),
                           outline=t.outline)
            return
        self._pending = {"tri": np.asarray(t.triangle, float),
                         "outline": t.outline, "click": (cx, cy),
                         "label": t.label or "", "conf": float(t.score),
                         "drawn": False, "dev": None, "moved": False}
        self._repaint()
        self._update_gate()
        what = (f"Target {t.label} ({t.score:.0%})" if t.label
                else f"Target — side {t.side_px / max(self._ppu(), 1e-9):.1f} um")
        self._set_status(f"{what} — drag a corner to correct it, then Generate",
                         T.GREEN)

    def _draw_candidates(self):
        """Outline the found candidates that are neither pending nor routed —
        thin and dashed, so the pending target still reads as the selected one."""
        t = self._img_to_canvas
        lay = self._layer("outline")
        if lay is not None and not lay.get("visible", True):
            return
        colour = lay["color"] if lay is not None else self._CYAN
        pend = (self._pending or {}).get("click")
        for c in self._candidates:
            if pend is not None and _pt_in_tri(pend, c.triangle):
                continue                      # it is the pending target already
            if self._is_routed(c):
                continue                      # a device stands here now
            poly = c.outline if (c.outline is not None
                                 and len(c.outline) >= 3) else c.triangle
            pts = []
            for vx, vy in poly:
                pts += list(t(float(vx), float(vy)))
            self.canvas.create_polygon(pts, outline=colour, fill="", width=1,
                                       dash=(3, 3), tags="cand")

    def _route_all(self):
        """Route every found candidate. One at a time through the ordinary route
        path (chained in `_on_routed`), NOT in parallel: each device must see the
        ones already placed as obstacles, or they would cross each other."""
        if not self._candidates:
            self._set_status("Nothing found to route — Find targets first",
                             T.AMBER)
            return
        # `_do_route` bounces before dispatching (so `_on_routed` never fires and
        # the chain would stall here, silently) on exactly two conditions — and
        # both are batch-wide, so refusing the whole batch once is honest and
        # covers every item.
        if self._pattern_code() not in self._rich:
            self._set_status("'3-term T (classic)' picks its own triangle — it "
                             "cannot route found targets. Choose another pattern",
                             T.AMBER)
            return
        if self._read_params() is None:
            self._set_status("Bad parameter — fix the panel, then Route all",
                             T.RED)
            return
        self._route_queue = [c for c in self._candidates if not self._is_routed(c)]
        n = len(self._route_queue)
        if not n:
            self._set_status("Every found target is already routed", T.MUTED)
            return
        self._routing_all = True
        self._routed_all_n = len(self._devices) + n     # if every one succeeds
        self._set_status(f"Routing {n} found target(s)...", T.AMBER)
        self._route_next()

    def _route_next(self):
        """Pop the next queued candidate and route it."""
        if not self._route_queue:
            return
        t = self._route_queue.pop(0)
        np = self._mods["np"]
        self._do_route(float(t.centroid[0]), float(t.centroid[1]),
                       tri=np.asarray(t.triangle, float), outline=t.outline)

    def _build_scan(self):
        """Create the scan STATE, off-canvas. Scan & Stitch was a rail section
        charging the canvas ~200 px for a thing done once a session; it is now the
        'Scan…' toolbar button opening :meth:`_scan_dialog`. The fields live on a
        hidden holder so their vars persist (calibration is read by tests and by
        `_do_scan`) while the dialog is rebuilt each open, like the Settings one."""
        holder = ttk.Frame(self)                # parented, never packed
        self._scan_holder = holder
        self._grid = W.LabeledField(holder, "Grid (cols×rows)", unit="",
                                    width=8, initial="2x2")
        self._overlap = W.LabeledField(holder, "Overlap", unit="%",
                                       width=8, initial="30")
        self._calib = W.LabeledField(holder, "Calibration", unit="",
                                     width=22, initial="")
        # Widgets the dialog owns and the async scan touches: created per-open, so
        # every access from outside the dialog is guarded (see _scan_ui).
        self._scan_btn = None
        self._scan_note = None
        self._calib_prov = None
        self._calib_summary = ("none — assumes no rotation", T.MUTED)
        self._autoload_calib()

    def _scan_ui(self, attr):
        """A dialog-owned widget only if it currently exists -- the scan can finish
        after the popup is closed, and configuring a dead widget raises."""
        w = getattr(self, attr, None)
        try:
            return w if (w is not None and w.winfo_exists()) else None
        except Exception:
            return None

    def _scan_msg(self, text, color=T.MUTED):
        """Write the scan note IF the popup is open. The status chip in the header
        (via _set_status) is the always-visible channel, so nothing is lost when
        the note's popup is closed."""
        lbl = self._scan_ui("_scan_note")
        if lbl is not None:
            lbl.configure(text=text, foreground=color)

    def _scan_enable(self, on):
        """Enable/disable the run button only while the popup owns it."""
        btn = self._scan_ui("_scan_btn")
        if btn is not None:
            btn.state(["!disabled"] if on else ["disabled"])

    def _scan_dialog(self):
        """Grid / overlap / calibration + the Scan Chip run button, in a popup."""
        dlg = tk.Toplevel(self.app.root)
        dlg.title("Scan & Stitch")
        dlg.configure(bg=T.CARD)
        dlg.transient(self.app.root)
        W.set_window_icon(dlg)
        ttk.Label(dlg, text="Move the stage over a grid and stitch a mosaic to "
                  "route on. Moves the stage only — no laser.",
                  style="Secondary.TLabel", wraplength=360, justify="left"
                  ).pack(anchor="w", padx=T.PAD_L, pady=(T.PAD_L, T.PAD))

        def _row(label, var, width, unit=""):
            r = ttk.Frame(dlg, style="Card.TFrame")
            r.pack(fill="x", padx=T.PAD_L, pady=T.PAD_S)
            r.columnconfigure(0, minsize=110)
            ttk.Label(r, text=label, style="Secondary.TLabel"
                      ).grid(row=0, column=0, sticky="w")
            ttk.Entry(r, textvariable=var, width=width, style="Mono.TEntry",
                      font=T.font("mono", T.FS_MD)).grid(row=0, column=1, sticky="w")
            if unit:
                ttk.Label(r, text=unit, style="Muted.TLabel"
                          ).grid(row=0, column=2, sticky="w", padx=(T.PAD_S, 0))
            return r

        _row("Grid (cols×rows)", self._grid.var, 8)
        _row("Overlap", self._overlap.var, 8, "%")
        _row("Calibration", self._calib.var, 26)
        cbrow = ttk.Frame(dlg, style="Card.TFrame")
        cbrow.pack(fill="x", padx=T.PAD_L)
        ttk.Button(cbrow, text="Browse…", style="TButton",
                   command=self._pick_calib).pack(side="left")
        self._calib_prov = ttk.Label(cbrow, text=self._calib_summary[0],
                                     foreground=self._calib_summary[1],
                                     style="Muted.TLabel", wraplength=240,
                                     justify="left")
        self._calib_prov.pack(side="left", padx=(T.PAD, 0))
        self._show_calib()                      # refresh provenance into the label
        brow = ttk.Frame(dlg, style="Card.TFrame")
        brow.pack(fill="x", padx=T.PAD_L, pady=(T.PAD, T.PAD_S))
        self._scan_btn = ttk.Button(brow, text="Scan Chip", style="Accent.TButton",
                                    command=self._do_scan)
        self._scan_btn.pack(side="left")
        ttk.Button(brow, text="Done", style="Ghost.TButton", command=dlg.destroy
                   ).pack(side="left", padx=(T.PAD, 0))
        self._scan_note = ttk.Label(
            dlg, text="Connect to the rig, then scan.", style="Muted.TLabel",
            wraplength=360, justify="left")
        self._scan_note.pack(anchor="w", padx=T.PAD_L, pady=(0, T.PAD_L))
        self._scan_win = dlg
        return dlg

    # ------------------------------------------------------- calibration

    def _autoload_calib(self):
        """Pre-fill the calibration field from the usual locations, if one exists."""
        from pathlib import Path
        here = Path(__file__).resolve().parents[3]
        for cand in (here / "phase1_calib.json", here / "notebooks" / "phase1_calib.json"):
            if cand.is_file():
                self._calib.var.set(str(cand))
                self._show_calib(str(cand))
                return

    def _pick_calib(self):
        path = filedialog.askopenfilename(
            title="Open camera↔stage calibration (phase1_calib.json)",
            filetypes=[("Calibration JSON", "*.json"), ("All", "*")])
        if path:
            self._calib.var.set(path)
            self._show_calib(path)

    def _load_calib(self):
        """``(M_lin, note)`` from the calibration field, or ``(None, reason)``."""
        ar = self._mods.get("autorun")
        path = self._calib.get()
        if not path:
            return None, "no calibration set"
        if ar is None:
            return None, "beamxplorer.autorun unavailable"
        try:
            info = ar.load_calib(path)
        except Exception as e:
            return None, str(e)
        return info, ""

    def _show_calib(self, path=None):
        """Reflect the calibration's provenance -- measured vs assumed. The summary
        is cached so the Scan popup can show current state on open; the label is
        updated only when the popup is actually mounted (it owns the widget)."""
        info, why = self._load_calib()
        if info is None:
            text = ("none — assumes no rotation" if why == "no calibration set"
                    else f"unusable: {why}")
            color = T.MUTED if why == "no calibration set" else T.RED
        else:
            text, color = info["summary"], T.GREEN
        self._calib_summary = (text, color)
        lbl = self._scan_ui("_calib_prov")
        if lbl is not None:
            lbl.configure(text=text, foreground=color)
        return info

    # ----------------------------------------------------------- scan / stitch

    def _do_scan(self):
        ar = self._mods.get("autorun")
        if ar is None:
            self.bridge.log("Scan needs beamxplorer.autorun (autodraw extras)",
                            "warn")
            return
        if not self.bridge.connected or self.bridge.bx is None:
            self._scan_msg("Not connected — connect to the rig (or --sim) first.",
                           T.AMBER)
            self.bridge.log("Connect to the rig first to scan", "warn")
            return
        try:
            gtxt = self._grid.get().lower().replace(" ", "")
            if "x" in gtxt:
                nx, ny = (int(v) for v in gtxt.split("x")[:2])
            else:
                nx = ny = int(gtxt)
            nx, ny = max(1, nx), max(1, ny)
            overlap = max(0.0, min(0.9, float(self._overlap.get() or 30) / 100.0))
        except ValueError:
            self.bridge.log("Grid must be like '2x2'; overlap a percent", "warn")
            self._scan_msg("Bad grid/overlap.", T.RED)
            return
        np = self._mods["np"]
        bx = self.bridge.bx
        # Camera-pixel → stage-micron map. PREFER the rig-measured calibration:
        # it carries the camera's true rotation, skew and per-axis scale. The
        # scale-only fallback asserts the camera is exactly square to the stage,
        # which no real rig is — and since stitch_scan anchors every tile with
        # this matrix (the phase-correlation refinement is routinely rejected on
        # a periodic pad lattice), that assumption drifts the mosaic tile by tile.
        info, why = self._load_calib()
        if info is not None:
            M = info["M"]
            upp = float(info["um_per_px"])
            self._um_per_px = upp
            self._upp.set(f"{upp:g}")
            self._upp_prov.configure(text="from calibration", foreground=T.GREEN)
            self.bridge.log(f"scan: calibration {info['summary']}", "info")
        else:
            upp = self._upp.get_float(self._um_per_px)
            if not upp or upp <= 0:
                self._scan_msg("Set a valid µm/px scale, or load a calibration.",
                               T.AMBER)
                return
            M = ar.M_lin_from_scale(upp)
            if why != "no calibration set":
                self.bridge.log(f"scan: calibration unusable ({why}) — "
                                f"falling back to scale only", "warn")
            self.bridge.log("scan: no calibration — assuming zero camera rotation; "
                            "tiles may drift", "warn")
        self._show_calib()

        self._scan_enable(False)
        self._grab_btn.state(["disabled"])
        self._open_btn.state(["disabled"])
        self._set_status(f"Scanning {nx}×{ny}…", T.AMBER)
        self._scan_msg(f"Scanning {nx}×{ny} (overlap {overlap:.0%})…", T.MUTED)

        def on_event(*a, **k):
            ev = k or (a[0] if a and isinstance(a[0], dict) else {})
            kind = (ev.get("kind") or ev.get("event") or "").strip()
            if kind == "tile":
                self.bridge.log(
                    f"scan tile {ev.get('i', ev.get('index', '?'))}"
                    f"/{ev.get('n', ev.get('total', '?'))}", "info")
            elif kind:
                self.bridge.log(f"scan: {kind}", "info")

        def compute():
            return ar.stitch_scan(bx, M, grid=(nx, ny), overlap=overlap,
                                  center=True, square=True, autofocus="off",
                                  on_event=on_event)

        self.bridge.run_compute(compute, on_done=self._scanned,
                                on_error=self._scan_failed)

    def _scanned(self, mosaic):
        self._mosaic = mosaic
        np = self._mods["np"]
        self._set_image(mosaic.image)      # clears devices, fits the view
        h, w = mosaic.image.shape[:2]
        # PIN the mosaic to the stage: the image-CENTRE pixel maps to its true
        # stage position via the mosaic's px->stage map. Because
        # pixels_to_microns(origin="center") + this grab_pos reproduce
        # mosaic.stage_of() exactly, Load Design then places every routed device
        # at its in-situ stage coordinate (not the design lower-left). We also
        # use the scale that matches the mosaic map so µm<->px stay consistent.
        try:
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            s = np.asarray(mosaic.stage_of((cx, cy)), float).ravel()
            self._grab_pos = {"x": float(s[0]), "y": float(s[1])}
            # µm/px is the LENGTH of the mapped +col axis, not M_lin[0,0]: with a
            # rotated camera the scale is split across both components of the
            # column (and [0,0] alone would read ~0 on a 90°-mounted camera).
            upp = float(np.hypot(mosaic.M_lin[0, 0], mosaic.M_lin[1, 0])) \
                or float(mosaic.um_per_px)
            self._um_per_px = upp
            self._upp.set(f"{upp:g}")
            self._upp_prov.configure(text="from scan", foreground=T.GREEN)
        except Exception as e:             # pragma: no cover - defensive
            self._grab_pos = None
            self.bridge.log(f"scan pin unavailable ({e}) — design not pinned",
                            "warn")
        self._set_status(f"Mosaic {w}×{h} — click a flake", T.GREEN)
        self._scan_msg(f"Stitched {w}×{h} mosaic. Click flakes to route "
                       "(in-situ pinned).", T.MUTED)
        self._scan_done_ui()

    def _scan_failed(self, msg):
        self._set_status("Scan failed", T.RED)
        self._scan_msg(f"Scan failed: {msg}", T.RED)
        self.bridge.log(f"Scan failed: {msg}", "error")
        self._scan_done_ui()

    def _scan_done_ui(self):
        self._scan_enable(True)
        self._grab_btn.state(["!disabled"])
        self._open_btn.state(["!disabled"])

    # Hover descriptions. Kept next to the fields they explain so a new field
    # without a tip is easy to spot. GUI text only (never printed), so the µm /
    # >= / -> here are safe against the cp936 console.
    _METHOD_DESC = {
        "v2": "Robust classical detector (default): a de-noising ensemble with "
              "watershed splitting and a RANSAC 3-line triangle fit. Best all-round "
              "choice.",
        "v1": "Simple classical detector: faster, less robust. Try it when v2 "
              "over-splits an already-clean flake.",
        "smart": "Multi-seed flood segmenter. Makes NO triangle assumption, so use it "
                 "for irregular, broken or polycrystalline targets.",
        "opencv": "cv2.grabCut click-to-mask segmenter. Needs the opencv-python extra; "
                  "falls back to v2 when it is absent.",
    }
    _PATTERN_DESC = {                       # keyed by engine code (see _pattern_code)
        "fet2": "2-terminal FET: a parallel pair of contacts that overrun the flake. "
                "The default.",
        "fetn": "N parallel contacts along one edge (set 'N electrodes'). A TLM ladder "
                "/ multi-probe FET.",
        "fet3": "3-terminal FET: two parallel contacts plus one perpendicular.",
        "hall": "Hall bar, metal only (no etch): one longitudinal pair plus transverse "
                "voltage pairs.",
        "hallbar": "Etched Hall bar: a channel (L/W >= 3) cut from the flake, with "
                   "current contacts and 'Hall pairs' transverse voltage probes.",
        "rect_bar": "Etched rectangle bar: a uniform-width channel, current contacts at "
                    "the ends, plus N-2 voltage taps along one edge (set 'N electrodes').",
        "cross": "Etched van der Pauw / Greek cross: four arm-tip contacts for sheet "
                 "resistance and Hall.",
        "ribbon": "Etched nanoribbon: a rectangle bar pinched to a narrow neck (a "
                  "constriction / point contact).",
        "corbino": "Etched Corbino disc: an annular channel with radial current, slotted "
                   "so the inner lead can escape (single metal layer).",
        "3term": "3-terminal T (classic): the original 2-parallel + 1-perpendicular router "
                 "(pipeline.autodraw_electrodes). It picks its own triangle from the click. "
                 "Use '3-term FET' for the rich generator's version.",
    }
    _PARAM_DESC = {                         # keyed by field attribute name
        "_wire": "Width of each electrode wire / contact, in µm.",
        "_gap": "Minimum gap between adjacent leads, in µm. On a rectangle bar it also "
                "sets the voltage-tap spacing (centre pitch = wire + gap).",
        "_overhang": "How far each lead overshoots onto its contact pad, in µm.",
        "_widen": "Factor by which a lead widens toward its pad (x the wire width) to "
                  "lower contact resistance.",
        "_nterm": "Number of contacts for the N-terminal patterns: the parallel FET, and "
                  "the rectangle bar (2 current ends + N-2 edge taps).",
        "_hallpairs": "Number of transverse voltage-probe pairs on the etched Hall bar "
                      "(gives 2 + 2N terminals).",
        "_chanw": "Width of the etched channel under a plain FET's contacts, in µm. "
                  "Blank = no channel etch. The etched SHAPES set their width with "
                  "their own Shape width / Arm width fields instead.",
        "_hallspace": "Centre-to-centre spacing of the Hall bar's transverse pairs, in "
                      "µm. Blank = fill the central 60% of the bar.",
        "_rot": "Rotate the whole electrode pattern, in degrees.",
        "_padthresh": "Brightness threshold (0-1) for detecting contact pads near the "
                      "flake.",
        "_timeout": "Per-flake routing time budget, in seconds, before the router gives "
                    "up on that flake.",
        "_etch": "If stray material would short two leads, emit an etch mask to cut it "
                 "rather than rejecting the route (1 = on).",
        "_avoid": "Route leads around detected particles / debris on the substrate "
                  "(1 = on).",
        "_shape_len": "Length of the etched shape's channel (Hall bar, rectangle bar, "
                      "ribbon) or the cross's arm span, in µm. Blank = auto-fit the "
                      "largest that fits.",
        "_shape_width": "Width of the etched channel (Hall bar, rectangle bar, ribbon), "
                        "in µm. Blank = derive it from the aspect ratio. Pin BOTH length "
                        "and width and the shape is placed exactly or refused -- never "
                        "silently shrunk.",
        "_arm_len": "How far each transverse voltage arm protrudes from the Hall bar's "
                    "channel, in µm. Blank = 0.6 x the channel width.",
        "_arm_w": "Width of a transverse voltage arm (Hall bar) or of a cross arm, in µm. "
                  "Blank = 0.3 x the channel width (Hall bar) / a third of the arm span "
                  "(cross).",
        "_etch_clear": "Clearance the etched shape keeps to the flake's edge, in µm. "
                       "Blank = 1.5 x the wire width. Raise it if the flake edge is ragged.",
        "_min_feat": "Smallest channel / arm width the fitter may produce, in µm. A shape "
                     "that would come out narrower is REFUSED rather than fitted. Blank = "
                     "the shape's own floor.",
        "_shape_aspect": "Length-to-width ratio used when the etched shape is auto-sized "
                         "(>= 3 recommended). Ignored once length and width are both set.",
        "_neck_w": "Width of the nanoribbon's central constriction, in µm.",
        "_neck_len": "Length of the nanoribbon's constriction, in µm.",
        "_r_out": "Outer radius of the Corbino disc's annular channel, in µm.",
        "_r_in": "Inner radius of the Corbino disc's annular channel, in µm.",
        "_slot_deg": "Angular width of the Corbino's escape slot, in degrees (the inner "
                     "lead leaves through it).",
        "_vpads": "If NO contact pads are found, synthesize virtual pads so the device "
                  "can still route. Off by default.",
        "_vpads_force": "Always use synthesized virtual pads, ignoring any detected ones. "
                        "Off by default.",
        "_vpad_size": "Size of a synthesized virtual pad, in µm. Blank = scale it with "
                      "the flake.",
        "_vpad_dist": "Distance from the flake to place synthesized virtual pads, in µm. "
                      "Blank = scale it with the flake.",
        "_etch_around": "Etch away everything except the target flake and its device, "
                        "leaving it isolated (1 = on).",
        "_etch_margin": "Margin kept around the device when etching around the target, "
                        "in µm.",
        "_etch_keep_metal": "When etching around, keep the electrode metal as holes in "
                            "the etch mask (1 = on).",
    }

    def _build_params(self, parent):
        sec = W.Section(parent, "Pattern & Routing",
                        "Pick a device pattern, then click a flake")
        sec.pack(fill="x")
        body = sec.body
        # pattern selector
        prow = ttk.Frame(body, style="Card.TFrame")
        prow.pack(fill="x")
        prow.columnconfigure(0, minsize=110)
        ttk.Label(prow, text="Pattern", style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        self._pattern_label = tk.StringVar(value=self._patterns[0][0])
        combo = ttk.Combobox(prow, textvariable=self._pattern_label, width=22,
                             state="readonly",
                             values=[lbl for lbl, _ in self._patterns])
        combo.grid(row=0, column=1, sticky="w")
        combo.bind("<<ComboboxSelected>>", self._on_pattern_change)
        self._pattern_combo = combo

        # Every parameter field (created unpacked); visibility is per-pattern.
        RICH, ALL = self._rich, self._all
        self._wire = W.LabeledField(body, "Wire width", unit="µm", width=8, initial="1.0")
        self._gap = W.LabeledField(body, "Gap", unit="µm", width=8, initial="1.0")
        self._overhang = W.LabeledField(body, "Pad overhang", unit="µm", width=8, initial="7.0")
        self._widen = W.LabeledField(body, "Lead widen", unit="×", width=8, initial="10")
        self._nterm = W.LabeledField(body, "N electrodes", unit="", width=8, initial="4")
        self._hallpairs = W.LabeledField(body, "Hall pairs", unit="", width=8, initial="2")
        self._chanw = W.LabeledField(body, "Channel width", unit="µm", width=8, initial="0")
        self._hallspace = W.LabeledField(body, "Hall spacing", unit="µm", width=8, initial="5.0")
        self._rot = W.LabeledField(body, "Rotation", unit="deg", width=8, initial="0")
        self._padthresh = W.LabeledField(body, "Pad thresh", unit="", width=8, initial="0.85")
        self._timeout = W.LabeledField(body, "Timeout", unit="s", width=8, initial="10")
        self._etch = W.LabeledField(body, "Etch shorts", unit="0/1", width=8, initial="1")
        self._avoid = W.LabeledField(body, "Avoid particles", unit="0/1", width=8, initial="0")
        # Etched-shape geometry (shape_params). BLANK = let the generator
        # auto-fit the largest that fits, which is its documented contract and
        # the right default — so these start empty and stay empty unless asked.
        self._shape_len = W.LabeledField(body, "Shape length", unit="µm", width=8, initial="")
        self._shape_width = W.LabeledField(body, "Shape width", unit="µm", width=8, initial="")
        self._arm_len = W.LabeledField(body, "Arm length", unit="µm", width=8, initial="")
        self._arm_w = W.LabeledField(body, "Arm width", unit="µm", width=8, initial="")
        self._etch_clear = W.LabeledField(body, "Edge clearance", unit="µm", width=8, initial="")
        self._min_feat = W.LabeledField(body, "Min feature", unit="µm", width=8, initial="")
        self._shape_aspect = W.LabeledField(body, "Shape aspect", unit="L/W", width=8, initial="")
        self._neck_w = W.LabeledField(body, "Neck width", unit="µm", width=8, initial="")
        self._neck_len = W.LabeledField(body, "Neck length", unit="µm", width=8, initial="")
        self._r_out = W.LabeledField(body, "Outer radius", unit="µm", width=8, initial="")
        self._r_in = W.LabeledField(body, "Inner radius", unit="µm", width=8, initial="")
        self._slot_deg = W.LabeledField(body, "Slot angle", unit="deg", width=8, initial="")
        # Virtual pads — for substrates with no contact pads at all. Both flags
        # default OFF: firing automatically would quietly turn today's honest
        # "no contact pads detected" failure into a device wired to pads that
        # do not exist on the chip.
        self._vpads = W.LabeledField(body, "Virtual pads if none", unit="0/1", width=8, initial="0")
        self._vpads_force = W.LabeledField(body, "Force virtual pads", unit="0/1", width=8, initial="0")
        self._vpad_size = W.LabeledField(body, "Virtual pad size", unit="µm", width=8, initial="")
        self._vpad_dist = W.LabeledField(body, "Virtual pad dist", unit="µm", width=8, initial="")
        # Etch everything except the target.
        self._etch_around = W.LabeledField(body, "Etch around target", unit="0/1", width=8, initial="0")
        self._etch_margin = W.LabeledField(body, "Etch margin", unit="µm", width=8, initial="12.5")
        self._etch_keep_metal = W.LabeledField(body, "Etch keeps metal", unit="0/1", width=8, initial="0")
        # The MAIN panel keeps what is tuned PER DEVICE, in this order.
        # (field, patterns it applies to) — packed in this order when visible.
        #
        # Every shape DIMENSION lives here, not behind Settings: the size of the
        # device is the thing an operator changes per flake, and burying it made
        # the etched shapes look as though they had no dimensional control at all
        # (the Hall bar genuinely had none until its L/W were added). Only the
        # per-PROCESS limits and the set-once flags stay in Settings, below.
        # Visibility is per-pattern, so no pattern shows more than ~11 rows.
        self._param_rows = [
            # electrode basics
            (self._wire, ALL), (self._gap, ALL),
            (self._overhang, RICH), (self._widen, RICH),
            # terminal counts
            (self._nterm, ("fetn", "rect_bar")),
            (self._hallpairs, ("hallbar",)),
            # channel / body dimensions
            (self._chanw, ("fet2", "fetn")),
            (self._shape_len, ("hallbar", "rect_bar", "cross", "ribbon")),
            (self._shape_width, ("hallbar", "rect_bar", "ribbon")),
            (self._shape_aspect, ("hallbar", "rect_bar", "ribbon")),
            # arm / probe dimensions
            (self._arm_len, ("hallbar",)),
            (self._arm_w, ("hallbar", "cross")),
            (self._hallspace, ("hallbar",)),
            # shape-specific dimensions
            (self._neck_w, ("ribbon",)),
            (self._neck_len, ("ribbon",)),
            (self._r_out, ("corbino",)),
            (self._r_in, ("corbino",)),
            (self._slot_deg, ("corbino",)),
        ]
        # Set-and-forget params live behind the Settings button instead of
        # crowding the panel. They are still real LabeledFields parented here —
        # never packed — so `.var` stays live and _PREF_FIELDS / _read_params /
        # the prefs round-trip keep working untouched. The dialog just mounts
        # entries bound to those same vars.
        # (field, patterns, label, unit). A "0/1" unit renders as a checkbox.
        # What is LEFT here is deliberately not geometry: process limits that
        # belong to the resist/tool rather than the device, and set-once flags.
        self._settings_rows = [
            # Process limits — a property of the process, not of this device.
            (self._etch_clear, _ETCH_SHAPES_GUI, "Edge clearance", "µm"),
            (self._min_feat, _ETCH_SHAPES_GUI, "Min feature", "µm"),
            (self._rot, ("fet2", "fetn"), "Rotation", "deg"),
            (self._padthresh, RICH, "Pad thresh", ""),
            (self._timeout, RICH, "Timeout", "s"),
            (self._etch, ("fet2", "fetn"), "Etch shorts", "0/1"),
            (self._avoid, RICH, "Avoid particles", "0/1"),
            (self._vpads, RICH, "Virtual pads if none", "0/1"),
            (self._vpads_force, RICH, "Force virtual pads", "0/1"),
            (self._vpad_size, RICH, "Virtual pad size", "µm"),
            (self._vpad_dist, RICH, "Virtual pad dist", "µm"),
            (self._etch_around, RICH, "Etch around target", "0/1"),
            (self._etch_margin, RICH, "Etch margin", "µm"),
            (self._etch_keep_metal, RICH, "Etch keeps metal", "0/1"),
        ]

        # Method + Generate live at the bottom; params pack in front of them.
        self._method_row = ttk.Frame(body, style="Card.TFrame")
        self._method_row.pack(fill="x", pady=(T.PAD_S, 0))
        self._method_row.columnconfigure(0, minsize=110)
        ttk.Label(self._method_row, text="Method", style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        # v2 = robust classical (default); v1 = simple classical; smart =
        # multi-seed flood segmenter (any shape, no triangle assumption — use it
        # for irregular / broken / polycrystal flakes); opencv = the cv2.grabCut
        # mask segmenter (needs the [dl] extra's opencv-python, else it falls
        # back to v2).
        self._method = tk.StringVar(value="v2")
        self._method_combo = ttk.Combobox(
            self._method_row, textvariable=self._method, width=8,
            state="readonly", values=("v2", "v1", "smart", "opencv"))
        self._method_combo.grid(row=0, column=1, sticky="w")
        ttk.Button(self._method_row, text="Settings…", style="Ghost.TButton",
                   command=self._settings_dialog
                   ).grid(row=0, column=2, sticky="w", padx=(T.PAD, 0))
        # Generate and Force are GATED, on the Run Strip's principle: a step that
        # cannot work yet is disabled, and a note names the next real action.
        # Both need a prior canvas click, which nothing on the panel announced —
        # pressing Generate first only logged "Click a flake first" to the
        # Console tab, so the panel looked inert. Force goes further: it is
        # meaningless until a route has actually failed, and until now it was
        # explained only in the failure message of the failure it prevents.
        brow = ttk.Frame(body, style="Card.TFrame")
        brow.pack(anchor="w", pady=(T.PAD, 0))
        self._gen_btn = ttk.Button(brow, text="Generate", style="Accent.TButton",
                                   command=self._reroute)
        self._gen_btn.pack(side="left")
        self._force_btn = ttk.Button(brow, text="Force", style="Ghost.TButton",
                                     command=self._force_route)
        self._force_btn.pack(side="left", padx=(T.PAD, 0))
        ttk.Button(brow, text="Clear all", style="Ghost.TButton",
                   command=self._clear_devices).pack(side="left", padx=(T.PAD, 0))
        self._step_note = ttk.Label(body, text="", style="Muted.TLabel",
                                    wraplength=210, justify="left")
        self._step_note.pack(anchor="w", pady=(T.PAD_S, 0))
        brow2 = ttk.Frame(body, style="Card.TFrame")
        brow2.pack(anchor="w", pady=(T.PAD_S, 0))
        self._edit_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(brow2, text="Edit routes (drag vertices)",
                        variable=self._edit_var, style="TCheckbutton",
                        command=self._toggle_edit).pack(side="left")
        brow2b = ttk.Frame(body, style="Card.TFrame")
        brow2b.pack(anchor="w", pady=(T.PAD_S, 0))
        self._draw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(brow2b, text="Draw shape (N clicks, Enter closes)",
                        variable=self._draw_var, style="TCheckbutton",
                        command=self._toggle_draw).pack(side="left")
        # What the drawn polygon BECOMES. Route keeps the historical behaviour (it is
        # still a routed device); the other two make the drawing an etch authoring tool,
        # which is how a large film is cut to a chosen outline with no electrodes at all.
        brow2d = ttk.Frame(body, style="Card.TFrame")
        brow2d.pack(anchor="w", pady=(T.PAD_S, 0))
        brow2d.columnconfigure(0, minsize=110)
        ttk.Label(brow2d, text="Drawing makes", style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        self._draw_mode_label = tk.StringVar(value=self._DRAW_MODES[0][0])
        ttk.Combobox(brow2d, textvariable=self._draw_mode_label, width=22,
                     state="readonly",
                     values=[lbl for lbl, _ in self._DRAW_MODES]
                     ).grid(row=0, column=1, sticky="w")
        # Two-step generation is the default (see the two-step block): the click
        # fits a target, Generate routes it. This is the way back to routing on
        # the click for anyone whose flakes the detector gets right first time.
        brow2c = ttk.Frame(body, style="Card.TFrame")
        brow2c.pack(anchor="w", pady=(T.PAD_S, 0))
        self._one_step_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(brow2c, text="One-step: a click routes immediately",
                        variable=self._one_step_var, style="TCheckbutton",
                        command=self._toggle_one_step).pack(side="left")
        brow3 = ttk.Frame(body, style="Card.TFrame")
        brow3.pack(anchor="w", pady=(T.PAD_S, 0))
        ttk.Button(brow3, text="Save my defaults", style="Ghost.TButton",
                   command=self._save_my_defaults).pack(side="left")
        ttk.Button(brow3, text="Apply learned", style="Ghost.TButton",
                   command=self._apply_learned).pack(side="left", padx=(T.PAD, 0))
        ttk.Button(brow3, text="Admin…", style="Ghost.TButton",
                   command=self._admin_dialog).pack(side="left", padx=(T.PAD, 0))
        # Save/Open project moved to the frame-source toolbar (Save… / Open…),
        # next to Grab / Open Image, so I/O lives on one row above the view.

        self._attach_tooltips()
        self._apply_pattern_visibility()

    def _attach_tooltips(self):
        """Hover descriptions for the pattern, the method and every parameter.

        ``self._field_desc`` maps each LabeledField OBJECT to its text, so the
        Settings dialog -- which builds its own rows around the same fields -- can
        look a tip up by field without re-deriving the attribute name. The pattern
        tip is a callable so one bind tracks whatever is currently selected; the
        method tip lists all four so they can be compared without selecting each."""
        self._field_desc = {getattr(self, attr): desc
                            for attr, desc in self._PARAM_DESC.items()
                            if hasattr(self, attr)}
        # Pattern: current selection, resolved live on each hover.
        W.Tooltip(self._pattern_combo,
                  lambda: self._PATTERN_DESC.get(self._pattern_code(), ""))
        # Method: all four, so the choice can be made from the tip itself.
        W.Tooltip(self._method_combo,
                  "\n".join(f"{k} — {v}" for k, v in self._METHOD_DESC.items()))
        # The always-on-panel parameter fields (the rest live in Settings, tipped
        # there in _settings_dialog).
        for field, _pats in self._param_rows:
            desc = self._field_desc.get(field)
            if desc:
                W.Tooltip(field, desc)

    def _update_gate(self):
        """Reflect the workbench sequence on the panel: frame -> click a flake
        -> Generate. ONE place answers "what do I do now", so the note and the
        button states can never disagree with each other."""
        picked = self._last_click is not None or self._pending is not None
        if self._measure:
            note = ("Measuring scale: drag a line across a feature of known "
                    "length, type it in µm, Set scale. Esc leaves the mode.")
            colour = T.AMBER
        elif self._draw:
            _n = len(self._draw_pts)
            _made = {"route": "a routed device", "keep": "a keep shape (everything "
                     "around it etches)", "remove": "an etch region"}[self._draw_mode()]
            note = (f"Drawing {_made}: {_n} corner{'s' if _n != 1 else ''} placed. "
                    + ("Enter or double-click closes it. " if _n >= 3
                       else f"Click at least {3 - _n} more. ") + "Esc cancels.")
            colour = T.AMBER
        elif self._img is None:
            note = "Step 1 of 3 — grab or open a frame."
            colour = T.MUTED
        elif self._route_failed:
            note = ("Route failed. Force ignores the routing restrictions — "
                    "then tick 'Edit routes' to correct it by hand.")
            colour = T.AMBER
        elif self._pending is not None and self._pending.get("dev") is None:
            note = ("Step 3 of 3 — the target is fitted, not routed. Drag a "
                    "corner to correct the shape, then Generate (or G over the "
                    "view) routes it.")
            colour = T.MUTED
        elif self._pending is not None:      # generated; the target is still live
            note = ("Routed. Drag a target corner to correct the shape, then "
                    "Generate (or G) re-routes this device from it.")
            colour = T.MUTED
        elif not picked:
            note = ("Step 2 of 3 — click a flake on the view. " +
                    ("It routes on the click; Generate then re-routes it with "
                     "these settings." if self._one_step() else
                     "It fits the target and draws it, without routing; "
                     "Generate then routes that shape."))
            colour = T.MUTED
        else:
            # "re-runs the last pick", NOT "re-routes": Generate replays the
            # pick through _route, so on a flake that already has a device the
            # first press removes it exactly as clicking it again would. That
            # is pre-existing behaviour (Force, by contrast, calls _do_route and
            # never toggles) — the note describes what the button does, rather
            # than promising what its name implies.
            note = ("Step 3 of 3 — Generate (or G over the view) re-runs the "
                    "last pick, exactly like clicking that spot again.")
            colour = T.MUTED
        self._step_note.configure(text=note, foreground=colour)
        self._gen_btn.state(["!disabled"] if picked else ["disabled"])
        self._force_btn.state(["!disabled"] if self._route_failed
                              else ["disabled"])

    def _on_pattern_change(self, event=None):
        self._apply_pattern_visibility()
        try:                        # each pattern carries its own saved defaults
            self._load_pattern_prefs()
        except Exception:
            pass

    def _apply_pattern_visibility(self):
        """Show only the parameters that apply to the current pattern, keeping
        the fixed field order (packed before the Method row)."""
        pat = self._pattern_code()
        for widget, _pats in self._param_rows:
            widget.pack_forget()
        for widget, pats in self._param_rows:
            if pat in pats:
                widget.pack(fill="x", before=self._method_row)

    def _ppu(self) -> float:
        """Pixels per micron from the µm/px scale field (default 1.97 px/µm)."""
        upp = self._upp.get_float(self._um_per_px)
        if upp and upp > 0:
            return 1.0 / float(upp)
        return 1.97

    def _cv2_ok(self) -> bool:
        """Whether opencv-python (cv2) is importable — needed by the 'opencv'
        (GrabCut) recognition method. Cached."""
        if not hasattr(self, "_cv2_flag"):
            try:
                import cv2  # noqa: F401
                self._cv2_flag = True
            except Exception:
                self._cv2_flag = False
        return self._cv2_flag

    def _click_pick(self, picker, img_d, ix, iy, win=_CLICK_WIN):
        """Run a v1/v2 click picker on a native-res CROP around the click and
        rebase its vertices to full-frame coords. Returns ``3x2`` or None.

        Mirrors auto_pattern's `fit_or_toggle` (crop -> pick -> ``v + [x0, y0]``);
        `_dl_triangle` already crops the same way (win=350). Both pickers are
        click-local, so this does not change WHICH triangle is found -- it bounds
        the work: on a full-res 129 MP map v2 spent ~2.3 s and ~1 GB per click
        building whole-frame masks it only ever reads next to the click.
        """
        np = self._mods["np"]
        h, w = img_d.shape[:2]
        cx, cy = int(round(ix)), int(round(iy))
        x0 = max(0, cx - win); x1 = min(w, cx + win)
        y0 = max(0, cy - win); y1 = min(h, cy + win)
        crop = np.ascontiguousarray(img_d[y0:y1, x0:x1])
        v = picker(crop, (cx - x0, cy - y0))
        if v is None:
            return None
        return np.asarray(v, float) + np.array([x0, y0], float)

    def _dl_triangle(self, img_u8, ix, iy):
        """OpenCV/GrabCut click -> (routing TRIANGLE, real material OUTLINE). Segments a flake MASK
        around the click (cv2.grabCut) and returns BOTH the fitted routing triangle AND the true
        boundary polygon (``mask_to_polygon``), so the tab can TRACE irregular / polycrystal / broken
        flakes whose real shape isn't a triangle -- electrodes still route to the triangle proxy.
        Crops + DOWNSAMPLES around the click (grabCut cost ~ pixels x iters) for interactivity; both
        polygons are scaled back to full-res coords. Returns ``(3x2 or None, Nx2 or None)``."""
        np = self._mods["np"]
        Image = self._mods["Image"]
        rec = self._mods["recognizer"]
        h, w = img_u8.shape[:2]
        win = 350                          # crop half-width around the click
        x0 = max(0, int(ix) - win); x1 = min(w, int(ix) + win)
        y0 = max(0, int(iy) - win); y1 = min(h, int(iy) + win)
        crop = img_u8[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        ds = 2 if max(ch, cw) > 400 else 1             # 2x-downsample big crops
        if ds > 1:
            crop = np.asarray(Image.fromarray(crop).resize(
                (max(1, cw // ds), max(1, ch // ds))))
        cxy = ((ix - x0) / ds, (iy - y0) / ds)
        seg = rec.segment_flake(crop, cxy, method="dl", backend="grabcut",
                                classify=False, iters=3)

        def _back(p):                                  # crop+downsample -> full-res [x,y]
            if p is None:
                return None
            p = np.asarray(p, float).copy()
            p[:, 0] = p[:, 0] * ds + x0
            p[:, 1] = p[:, 1] * ds + y0
            return p

        return _back(seg.triangle), _back(seg.polygon)

    def _smart_triangle(self, img_u8, ix, iy):
        """Click -> (routing TRIANGLE, real OUTLINE, label, confidence) via the
        multi-seed flood segmenter.

        The v1/v2 pickers assume the target IS a triangle and fail on anything
        else. This one assumes nothing: it grows the connected object under the
        click, traces its true boundary, and fits a triangle only as the
        ROUTER'S PROXY — so irregular, broken and polycrystal flakes can be
        selected and routed like any other. Returns ``(None, None, ...)`` if the
        fill found nothing or ran away into the substrate."""
        np = self._mods["np"]
        ss = self._mods["smartselect"]
        rec = self._mods["recognizer"]
        # Same crop + absolute ceiling as _trace_outline: this is the SAME fill,
        # and unbounded it walks a dense map from flake to flake. Rebased below.
        h, w = img_u8.shape[:2]
        cx, cy = int(round(ix)), int(round(iy))
        x0 = max(0, cx - _CLICK_WIN); x1 = min(w, cx + _CLICK_WIN)
        y0 = max(0, cy - _CLICK_WIN); y1 = min(h, cy + _CLICK_WIN)
        crop = np.ascontiguousarray(img_u8[y0:y1, x0:x1])
        mask, _feats, label, conf = ss.select_and_classify(
            crop, (cx - x0, cy - y0), max_area_px=_SMART_MAX_AREA_PX)
        if mask is None:
            return None, None, None, 0.0

        def _back(p):                   # crop -> full-frame [x, y]; the mask is
            if p is None:               # cropped now, so its coords are crop-local
                return None
            return np.asarray(p, float) + [x0, y0]

        return (_back(rec.mask_to_triangle(mask)), _back(rec.mask_to_polygon(mask)),
                label, float(conf))

    def _trace_outline(self, img_u8, ix, iy, tri=None):
        """Best-effort real material boundary at the click, so the classical
        (v1/v2) pickers — which only ever return a triangle — can still show the
        flake's actual shape.

        Returns None rather than a guess: a flood can leak into the substrate,
        and a wrong boundary drawn over the flake is worse than none. The guard
        is that the traced polygon must contain the picked triangle's centroid,
        which a leaked or unrelated blob generally will not."""
        try:
            np = self._mods["np"]
            ss = self._mods["smartselect"]
            rec = self._mods["recognizer"]
            # On a CROP, for the same reason as _click_pick: the flood is
            # click-local, but handed the whole frame it allocated and walked
            # 129 MP of masks it never reads away from the click -- 5.1 s of a
            # 7.0 s click, measured, and the largest single cost left in one.
            h, w = img_u8.shape[:2]
            cx, cy = int(round(ix)), int(round(iy))
            x0 = max(0, cx - _CLICK_WIN); x1 = min(w, cx + _CLICK_WIN)
            y0 = max(0, cy - _CLICK_WIN); y1 = min(h, cy + _CLICK_WIN)
            crop = np.ascontiguousarray(img_u8[y0:y1, x0:x1])
            mask = ss.smart_select(crop, (cx - x0, cy - y0),
                                   max_area_px=_SMART_MAX_AREA_PX)
            if mask is None:
                return None
            poly = rec.mask_to_polygon(mask)
            if poly is not None:
                poly = np.asarray(poly, float) + [x0, y0]   # rebase to full frame
        except Exception:
            return None                    # tracing is a bonus, never fatal
        if poly is None or len(poly) < 3:
            return None
        if tri is not None:
            np = self._mods["np"]
            tri = np.asarray(tri, float)
            c = tri.mean(0)
            if not _pt_in_poly((float(c[0]), float(c[1])), poly):
                return None
            # The triangle and the outline are two independent reads of the SAME
            # object, so they have to roughly agree — and when the fill leaks they
            # disagree enormously. Centroid-containment alone cannot see that: a
            # blob covering most of the frame contains the centroid trivially,
            # which is exactly how a runaway got drawn over the flake and called
            # the material. Area is the cheapest thing that disagrees.
            a_tri = _poly_area(tri)
            a_poly = _poly_area(np.asarray(poly, float))
            if a_tri > 0 and a_poly > _OUTLINE_MAX_TRI_RATIO * a_tri:
                self.bridge.log(
                    "outline is %.0fx the picked triangle — treating it as a "
                    "leaked fill and drawing none" % (a_poly / a_tri), "warn")
                return None
        return poly

    def _no_target_msg(self, method) -> str:
        return ("Nothing selectable at that click — try again"
                if method == "smart" else
                "No triangle found at that click — try again")

    def _fit_target(self, img_u8, img_d, ix, iy, method, tri=None, outline=None):
        """The click -> ``(triangle, outline, label, confidence)``.

        The ONE place a detector is called from, so two-step generation fits
        exactly the target the router would have picked for itself: step 1 calls
        this, step 2 hands the (possibly corrected) triangle straight back as
        ``tri`` and no detector runs a second time. ``outline`` is a boundary
        already traced for this target, carried through rather than re-traced.
        Runs on a compute thread."""
        np = self._mods["np"]
        if tri is not None:
            # This triangle IS the answer -- the operator drew it, corrected it,
            # or step 1 already fitted it. No detector runs and no boundary is
            # traced: a flood here could only contradict what they just said the
            # flake is, and the Targets layer already draws their shape.
            return np.asarray(tri, float), outline, None, 0.0
        label = None
        conf = 0.0
        outline = None
        if method == "opencv":
            v, outline = self._dl_triangle(img_u8, ix, iy)   # grabCut mask -> triangle + outline
        elif method == "smart":
            v, outline, label, conf = self._smart_triangle(img_u8, ix, iy)
        elif method == "v2":
            v = self._click_pick(self._mods["pick_triangle_by_click_v2"], img_d, ix, iy)
        else:
            v = self._click_pick(self._mods["pick_triangle"], img_d, ix, iy)
        if v is not None and outline is None:
            # v1/v2 hand back a triangle only — trace the real boundary so the
            # operator can see how well the routing proxy fits the material.
            outline = self._trace_outline(img_u8, ix, iy, v)
        return v, outline, label, conf

    def _pattern_code(self) -> str:
        lbl = self._pattern_label.get()
        for l, code in self._patterns:
            if l == lbl:
                return code
        return "fet2"

    def _build_runstrip(self, parent):
        sec = W.Section(parent, "Run Strip",
                        "Load → Focus → Slice → Expose")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._steps = {}
        specs = [("load", "1  Load Design", self._do_load),
                 ("focus", "2  Focus", self._do_focus),
                 ("slice", "3  Slice", self._do_slice),
                 ("expose", "4  Expose", self._do_expose)]
        for key, label, cmd in specs:
            btn = ttk.Button(sec.body, text=label, style="TButton",
                             command=cmd)
            btn.pack(fill="x", pady=1)
            btn.state(["disabled"])
            self._steps[key] = btn
        ttk.Button(sec.body, text="Abort", style="Danger.TButton",
                   command=self.bridge.abort_expose).pack(fill="x",
                                                          pady=(T.PAD, 0))
        self._run_note = ttk.Label(sec.body, text="Route electrodes first.",
                                   style="Muted.TLabel", wraplength=200,
                                   justify="left")
        self._run_note.pack(anchor="w", pady=(T.PAD_S, 0))

    # ---------------------------------------------------------------- layers

    def _default_layers(self):
        """The built-in layers, seeded from the current overlay palette so the
        canvas looks exactly as it did before layers existed."""
        gx = self._mods["gdsexport"]
        palette = {"target": self._MAGENTA, "contact": self._GOLD,
                   "lead": self._GOLD, "pad": self._GOLD,
                   "detected": self._CYAN}
        out = []
        for key, name, colour, gds, cats in _LAYER_DEFS:
            out.append({
                "key": key, "name": name,
                "color": colour or palette.get(key, "#FFFFFF"),
                "visible": True, "gds": gds, "cats": cats,
                # the GDS layer NUMBER this kind writes to (reassignable)
                "gds_num": (None if gds is None
                            else int(gx.LAYER_MAP[gds]["layer"])),
            })
        return out

    def _layer(self, key):
        for lay in self._layers:
            if lay["key"] == key:
                return lay
        return None

    def _build_layers(self, parent):
        sec = W.Section(parent, "Layers",
                        "Show / colour on the canvas · GDS layer on export")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._layer_vis = {}
        self._layer_gds = {}
        self._layer_swatch = {}
        for lay in self._layers:
            row = ttk.Frame(sec.body, style="Card.TFrame")
            row.pack(fill="x", pady=1)
            vis = tk.BooleanVar(value=lay["visible"])
            self._layer_vis[lay["key"]] = vis
            ttk.Checkbutton(row, variable=vis, style="TCheckbutton",
                            command=lambda k=lay["key"]: self._toggle_layer(k)
                            ).pack(side="left")
            sw = tk.Label(row, text="   ", bg=lay["color"], bd=1,
                          relief="solid", cursor="hand2")
            sw.pack(side="left", padx=(0, T.PAD_S))
            sw.bind("<Button-1>", lambda e, k=lay["key"]: self._pick_colour(k))
            self._layer_swatch[lay["key"]] = sw
            ttk.Label(row, text=lay["name"], style="Secondary.TLabel"
                      ).pack(side="left")
            if lay["gds"] is None:      # view-only reference, never exported
                ttk.Label(row, text="view only", style="Muted.TLabel"
                          ).pack(side="right")
                continue
            gv = tk.StringVar(value=str(lay["gds_num"]))
            self._layer_gds[lay["key"]] = gv
            ttk.Entry(row, textvariable=gv, width=4, style="Mono.TEntry",
                      font=T.font("mono", T.FS_SM)).pack(side="right")
            ttk.Label(row, text="GDS", style="Muted.TLabel"
                      ).pack(side="right", padx=(0, T.PAD_S))
        ttk.Label(sec.body,
                  text="Hiding a layer only hides it — export always writes "
                       "every layer that has a GDS number.",
                  style="Muted.TLabel", wraplength=210, justify="left"
                  ).pack(anchor="w", pady=(T.PAD_S, 0))
        ttk.Button(sec.body, text="Export GDS…", style="Ghost.TButton",
                   command=self._export_gds).pack(anchor="w", pady=(T.PAD_S, 0))

    def _restore_layers(self, saved):
        """Re-apply a project's layer colours / visibility / GDS numbers.

        Matched by key and merged onto the defaults, so a project written by an
        older build (or one missing a layer) still opens — the unknown or
        absent layers just keep their defaults."""
        by_key = {d.get("key"): d for d in saved if isinstance(d, dict)}
        for lay in self._layers:
            d = by_key.get(lay["key"])
            if not d:
                continue
            if d.get("color"):
                lay["color"] = d["color"]
                sw = self._layer_swatch.get(lay["key"])
                if sw is not None:
                    sw.configure(bg=lay["color"])
            if "visible" in d:
                lay["visible"] = bool(d["visible"])
                var = self._layer_vis.get(lay["key"])
                if var is not None:
                    var.set(lay["visible"])
            if d.get("gds_num") is not None and lay["gds"] is not None:
                lay["gds_num"] = int(d["gds_num"])
                var = self._layer_gds.get(lay["key"])
                if var is not None:
                    var.set(str(lay["gds_num"]))

    def _toggle_layer(self, key):
        lay = self._layer(key)
        lay["visible"] = bool(self._layer_vis[key].get())
        self._repaint()

    def _pick_colour(self, key):
        from tkinter import colorchooser
        lay = self._layer(key)
        rgb, hexa = colorchooser.askcolor(color=lay["color"],
                                          parent=self.app.root,
                                          title=f"{lay['name']} colour")
        if not hexa:
            return
        lay["color"] = hexa
        self._layer_swatch[key].configure(bg=hexa)
        self._repaint()

    def _layer_map(self):
        """gdsexport LAYER_MAP with this session's layer-number assignments."""
        gx = self._mods["gdsexport"]
        lm = {k: dict(v) for k, v in gx.LAYER_MAP.items()}
        for lay in self._layers:
            if lay["gds"] is None:
                continue
            var = self._layer_gds.get(lay["key"])
            if var is None:
                continue
            try:
                n = int(float(var.get()))
            except ValueError:
                raise ValueError(f"{lay['name']}: GDS layer must be a number")
            if not 0 <= n <= 255:
                raise ValueError(f"{lay['name']}: GDS layer must be 0-255")
            lay["gds_num"] = n
            lm[lay["gds"]]["layer"] = n
        return lm

    def _confirm_drc(self):
        """Last gate before the irreversible step: does any device short its own terminals?

        Export is where a design stops being editable and starts being fabricated, so it is
        the right place for the final check -- a shorted device routes, exports and
        fabricates without complaint, and you discover it at the probe station with the
        sample already processed.

        This WARNS, it does not block. ``Force`` deliberately emits a best-effort route
        whose leads may touch, for the operator to hand-correct; a hard refusal here would
        break that workflow and train people to route around the check. So the operator is
        told exactly what is shorted and chooses. Returns True to continue exporting.
        """
        drc = self._mods.get("drc")
        if drc is None or not self._devices:
            return True
        # With a process profile loaded, ask the stronger question: not just "is this a
        # hard short?" but "are these two shapes close enough to merge in lift-off?".
        # Without one the clearance is 0.0, which is exactly today's behaviour -- adopting
        # a profile is what opts you in, never a default inherited from a docstring.
        clearance = 0.0
        prof = getattr(self, "_profile", None)
        if prof is not None:
            try:
                clearance = prof.drc_clearance_px(self._ppu())
            except Exception:
                clearance = 0.0
        findings, forced = [], False
        for i, d in enumerate(self._devices):
            try:
                vs = drc.check_device(d["res"], clearance=clearance)
            except Exception:               # a checker fault must never block an export
                continue
            if vs:
                forced = forced or bool(d.get("forced"))
                findings.append((i + 1, vs))
        if not findings:
            return True
        for n, vs in findings:
            self.bridge.log(f"DRC device {n}: {drc.format_violations(vs)}", "warn")
        total = sum(len(vs) for _, vs in findings)
        lines = [f"device {n}: {v.desc}" for n, vs in findings for v in vs[:3]]
        if forced:
            lines.append("(a forced route was used -- touching leads may be intended)")
        self._set_status(f"DRC: {len(findings)} device(s) with shorted terminals", T.RED)
        return W.confirm(
            self, "Shorted terminals",
            f"{total} short(s) across {len(findings)} device(s). A device whose terminals "
            f"are already connected will measure the metal, not the flake.",
            detail_lines=lines, ok_text="Export anyway", cancel_text="Go back",
            danger=True)

    def _export_gds(self):
        """Write the placed devices (and any alignment layer / pad array) to a layered GDS."""
        if not self._devices and not self._align_polys and not self._pad_array:
            self.bridge.log("Nothing to export — route a device, generate an alignment "
                            "layer, or generate a pad array first", "warn")
            self._set_status("Nothing to export", T.AMBER)
            return
        try:
            lm = self._layer_map()
        except ValueError as e:
            self._set_status(str(e), T.RED)
            self.bridge.log(f"Export GDS: {e}", "warn")
            return
        ppu = self._ppu()
        if not ppu or ppu <= 0:
            self._set_status("Set a valid µm/px scale first", T.AMBER)
            return
        if not self._confirm_drc():
            return
        init = os.path.splitext(self._proj_path or self._img_path
                                or "devices")[0] + ".gds"
        path = filedialog.asksaveasfilename(
            title="Export GDS", defaultextension=".gds",
            initialfile=os.path.basename(init),
            initialdir=os.path.dirname(init) or None,
            filetypes=[("GDSII layout", "*.gds"), ("All", "*")])
        if not path:
            return
        gx = self._mods["gdsexport"]
        sets = [self._device_geom(d["res"]) for d in self._devices]
        # A generated pad ARRAY rides the pad (== contact) layer as its own set, so it
        # exports as metal alongside the devices it is the landing grid for.
        if self._pad_array:
            np = self._mods["np"]
            bboxes = []
            for poly in self._pad_array:
                a = np.asarray(poly, float)
                mn = a.min(0); mx = a.max(0)
                bboxes.append((float(mn[0]), float(mn[1]),
                               float(mx[0] - mn[0]), float(mx[1] - mn[1])))
            sets = sets + [{"pads": bboxes, "contacts": [], "leads": [], "channel": [],
                            "etch": [], "exposure": [], "detected": []}]
        # Targets ride the reference 'material' layer only if that layer is on
        # — it is a drawing aid, not metal, so it is opt-out.
        tgt_layer = self._layer("target")
        targets = [getattr(d["res"], "triangle", None) for d in self._devices] \
            if tgt_layer["gds"] else []
        targets = [t for t in targets if t is not None]
        # Image-derived alignment features -> layer 63; plus optional local cross
        # fiducials around each device.
        align_polys = list(self._align_polys) or None
        align_marks = bool(self._align_marks_var.get())
        # Slice one GDS file per device (only meaningful when there ARE devices).
        slice_devices = bool(self._slice_var.get()) and bool(self._devices)
        self._set_status("Writing GDS…", T.AMBER)

        devices = list(self._devices)
        tm = self._mods.get("terminalmap")

        def build():
            out = gx.export_gds(path, sets, ppu, targets=targets,
                                align_polys=align_polys, align_marks=align_marks,
                                slice_devices=slice_devices,
                                layer_map=lm, cell_name="AUTODRAW")
            # The terminal map travels WITH the GDS: which pad is I+, which is V1-, in
            # microns. Without it that mapping exists only in the operator's head, and it
            # is read weeks later at a probe station with the chip already fabricated.
            # A sidecar failure must never lose the GDS that was just written.
            if tm is not None:
                try:
                    self._sidecar = tm.write_terminal_map(path, devices, ppu)
                except Exception as exc:            # noqa: BLE001 - reported, not fatal
                    self._sidecar = None
                    self.bridge.log(f"Terminal map not written: {exc}", "warn")
            return out

        self.bridge.run_compute(build, on_done=self._exported,
                                on_error=self._export_failed)

    def _exported(self, result):
        # export_gds returns (path, counts), or ([paths], counts) when sliced.
        paths, counts = result
        summary = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
        if isinstance(paths, (list, tuple)):
            self._set_status(f"Exported {len(paths)} sliced GDS files — {summary}",
                             T.GREEN)
            self.bridge.log(f"Exported {len(paths)} device files ({summary}); "
                            f"first: {paths[0] if paths else '(none)'}")
        else:
            self._set_status(f"Exported GDS — {summary}", T.GREEN)
            self.bridge.log(f"Exported GDS ({summary}) -> {paths}")
        if getattr(self, "_sidecar", None):
            self.bridge.log(f"Terminal map -> {self._sidecar}")

    def _export_failed(self, msg):
        self._set_status("GDS export failed", T.RED)
        self.bridge.log(f"Export GDS failed: {msg}", "error")

    # --------------------------------------------------------- frame source

    def _grab_camera(self):
        if not self.bridge.connected:
            self.bridge.log("Connect first to grab a frame", "warn")
            return
        # A new frame clears every routed device, so ask here at the user's
        # click rather than later inside the async callback.
        if not self._confirm_discard_edits("Grabbing a new frame"):
            return
        self._set_status("Grabbing…", T.AMBER)
        self._grab_pos = None       # invalidate until the fresh read lands
        # detection wants full resolution (downsample=1)
        self.bridge.call("grab_frame", format="png", downsample=1,
                         log_call=False, on_result=self._got_camera_frame,
                         on_error=lambda m: self._set_status(m, T.RED))
        self.bridge.call("get_mag_settings", log_call=False,
                         on_result=self._got_scale, on_error=lambda m: None)
        self.bridge.call("get_position", log_call=False,
                         on_result=self._got_grab_pos, on_error=lambda m: None)

    def _got_grab_pos(self, pos: dict):
        self._grab_pos = pos

    def _got_scale(self, r: dict):
        upp = r.get("fields", {}).get("umPerPx")
        if upp is not None:
            self._um_per_px = float(upp)
            self._upp.set(f"{upp:g}")
            self._upp_prov.configure(text="from camera", foreground=T.GREEN)

    def _got_camera_frame(self, resp: dict):
        np = self._mods["np"]
        ad = self._mods["ad"]

        def decode():
            img = ad.decode_frame(resp)     # HxW uint8 (PIL under the hood)
            return np.asarray(img)

        self.bridge.run_compute(decode, on_done=self._set_image,
                                on_error=lambda m: self._set_status(m, T.RED))

    def _open_image(self):
        if not self._confirm_discard_edits("Opening another frame"):
            return
        path = filedialog.askopenfilename(
            title="Open frame",
            filetypes=[("Images", "*.png *.bmp *.jpg *.tif"), ("All", "*")])
        if not path:
            return
        self._grab_pos = None       # a file load has no known stage position
        np = self._mods["np"]
        Image = self._mods["Image"]

        def load():
            return np.asarray(Image.open(path).convert("L"))

        self.bridge.run_compute(
            load, on_done=lambda img: self._set_image(img, from_file=True,
                                                      path=path),
            on_error=lambda m: self._set_status(m, T.RED))

    def _set_image(self, img, from_file: bool = False, path=None):
        self._img = img
        self._img_path = path       # a camera grab has no path -> None
        self._pads = None
        self._pads_cache = None     # new frame -> new pads, never reuse
        self._result = None
        self._devices = []          # a new frame clears all routed devices
        self._design_polys_px = None
        self._pan = None
        # The pick belongs to the OLD frame. Keeping it would leave Generate
        # live, pointing at coordinates that now mean something else entirely.
        self._last_click = None
        self._last_tri = None
        self._pending = None
        self._tdrag = None
        self._route_failed = False
        h, w = img.shape[:2]
        self._fit_view()
        self._repaint()
        self._reset_runstrip()
        self._update_gate()
        self._set_status(f"{w}×{h} px — click a flake", T.INK_SECONDARY)
        if from_file:
            self._upp_prov.configure(text="manual — verify", foreground=T.AMBER)

    # ------------------------------------------------------- view / transform

    def _canvas_size(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        return (cw if cw > 1 else _VIEW_W), (ch if ch > 1 else _VIEW_H)

    def _fit_view(self):
        """Set the view rect (image px) so the whole frame fits, centred, with
        the canvas aspect ratio (so the resized crop is never distorted)."""
        h, w = self._img.shape[:2]
        cw, ch = self._canvas_size()
        if w * ch >= h * cw:               # image wider than canvas -> fit width
            span_x = float(w); span_y = w * ch / cw
        else:                              # taller -> fit height
            span_y = float(h); span_x = h * cw / ch
        cx, cy = w / 2.0, h / 2.0
        self._view = [cx - span_x / 2, cy - span_y / 2,
                      cx + span_x / 2, cy + span_y / 2]

    def _img_to_canvas(self, ix, iy):
        x0, y0, x1, y1 = self._view
        cw, ch = self._canvas_size()
        return ((ix - x0) / (x1 - x0) * cw, (iy - y0) / (y1 - y0) * ch)

    def _canvas_to_img(self, cx, cy):
        x0, y0, x1, y1 = self._view
        cw, ch = self._canvas_size()
        return (x0 + cx / cw * (x1 - x0), y0 + cy / ch * (y1 - y0))

    def _render_view(self):
        """Composite the visible viewport crop onto a canvas-sized bitmap
        (letterboxed on black) and blit it — bounded work at any zoom."""
        Image = self._mods["Image"]
        cw, ch = self._canvas_size()
        x0, y0, x1, y1 = self._view
        h, w = self._img.shape[:2]
        sx = cw / (x1 - x0)                 # canvas px per image px (== sy)
        frame = Image.new("L", (cw, ch), 0)
        cx0 = max(0, int(math.floor(x0))); cy0 = max(0, int(math.floor(y0)))
        cx1 = min(w, int(math.ceil(x1))); cy1 = min(h, int(math.ceil(y1)))
        if cx1 > cx0 and cy1 > cy0:
            crop = Image.fromarray(self._img[cy0:cy1, cx0:cx1]).convert("L")
            dw = max(1, int(round((cx1 - cx0) * sx)))
            dh = max(1, int(round((cy1 - cy0) * sx)))
            crop = crop.resize((dw, dh))
            ox = int(round((cx0 - x0) * sx)); oy = int(round((cy0 - y0) * sx))
            frame.paste(crop, (ox, oy))
        itk = self._mods.get("ImageTk")
        if itk is not None:                 # direct blit — ~20x faster than PNG
            self._photo = itk.PhotoImage(frame)
        else:                               # fallback: PNG → base64 → PhotoImage
            import io as _io
            import base64 as _b64
            buf = _io.BytesIO()
            frame.save(buf, format="png", compress_level=1)
            self._photo = tk.PhotoImage(
                data=_b64.b64encode(buf.getvalue()).decode())
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo,
                                 tags="frame")

    def _repaint(self):
        """Redraw the base frame for the current view, then every placed device."""
        if self._img is None:
            return
        self._render_view()
        for dev in self._devices:
            self._draw_overlays(dev["res"])
        if self._align_polys:               # image-derived alignment outlines
            self._draw_align()
        if self._pad_array:                 # the generated contact-pad grid
            self._draw_padarray()
        if self._candidates:                # found-but-not-yet-routed outlines
            self._draw_candidates()
        if self._pending is not None:       # the target + its corner handles
            self._draw_pending()
        if self._edit:                      # draggable route-vertex handles
            self._draw_edit_handles()
        if self._draw:                      # the mode banner + placed corners
            self._draw_overlay()
        if self._measure:                   # the scale line + its endpoint handles
            self._draw_measure()

    def _set_status(self, text: str, color=T.MUTED):
        self._status_chip.set(text=text, color=color)

    # ------------------------------------------------------ pan / zoom / click

    def _on_press(self, event):
        if self._img is None:
            return
        self.canvas.focus_set()
        if self._measure:           # measure mode: grab an endpoint, else new line
            ix, iy = self._canvas_to_img(event.x, event.y)
            hit = self._measure_handle_at(ix, iy)
            if hit is None:
                self._measure_line = [[ix, iy], [ix, iy]]
                hit = 1             # drag the far end out from the press point
            self._mdrag = hit
            self._update_measure_readout()
            self._repaint()
            return
        if self._edit:              # edit mode: try to grab a route vertex first
            hit = self._edit_hit(*self._canvas_to_img(event.x, event.y))
            if hit is not None:
                self._edrag = hit
                return
        elif not self._draw:       # else: a corner of the target awaiting Generate
            vi = self._target_vertex_at(*self._canvas_to_img(event.x, event.y))
            if vi is not None:
                self._tdrag = vi
                return
        self._pan = {"px": event.x, "py": event.y, "view": list(self._view),
                     "moved": False, "mid": False}

    def _on_press_mid(self, event):
        if self._img is None:
            return
        self.canvas.focus_set()
        self._pan = {"px": event.x, "py": event.y, "view": list(self._view),
                     "moved": True, "mid": True}

    def _on_motion(self, event):
        if self._mdrag is not None:         # dragging a measure-line endpoint
            ix, iy = self._canvas_to_img(event.x, event.y)
            self._measure_line[self._mdrag] = [ix, iy]
            self._update_measure_readout()
            self._repaint()
            return
        if self._tdrag is not None:         # dragging a target corner
            self._target_move(self._tdrag, *self._canvas_to_img(event.x, event.y))
            return
        if self._edrag is not None:         # dragging a route vertex
            self._edit_move(self._edrag, *self._canvas_to_img(event.x, event.y))
            return
        pan = self._pan
        if not pan or self._img is None:
            return
        if not pan["mid"] and abs(event.x - pan["px"]) < 3 \
                and abs(event.y - pan["py"]) < 3:
            return                          # dead zone -> still a click
        pan["moved"] = True
        cw, ch = self._canvas_size()
        vx0, vy0, vx1, vy1 = pan["view"]
        ddx = (event.x - pan["px"]) * (vx1 - vx0) / cw
        ddy = (event.y - pan["py"]) * (vy1 - vy0) / ch
        self._view = [vx0 - ddx, vy0 - ddy, vx1 - ddx, vy1 - ddy]
        self._repaint()

    def _on_release(self, event):
        if self._mdrag is not None:         # finished dragging a measure endpoint
            self._mdrag = None
            self._update_measure_readout()
            self._repaint()
            return
        if self._tdrag is not None:         # finished dragging a target corner
            self._tdrag = None
            self._update_gate()
            self._set_status(
                "Target corrected — G / Generate re-routes it"
                if (self._pending or {}).get("dev") is not None
                else "Target corrected — press G / Generate to route it", T.GREEN)
            return
        if self._edrag is not None:         # finished dragging a route vertex
            dev = self._edrag.get("dev")
            if dev is not None:
                dev["edited"] = True
            self._edrag = None
            self._design_polys_px = self._all_design_polys()
            self._record_feedback("adjust", dev)
            self._set_status("Route edited — drag more, or Load Design", T.GREEN)
            return
        pan = self._pan
        self._pan = None
        if pan is None:
            return
        if self._edit:                      # in edit mode a plain click never routes
            return
        if not pan["moved"] and not pan["mid"]:     # a click, not a drag
            ix, iy = self._canvas_to_img(event.x, event.y)
            if self._draw:                  # draw mode: clicks place corners
                self._draw_add_point(ix, iy)
                return
            self._route(ix, iy)

    def _on_wheel(self, event):
        """Plain wheel / two-finger vertical scroll. Mouse mode -> zoom on the
        cursor (classic). Touchpad mode -> pan vertically (laptop convention);
        Ctrl+scroll (pinch) still zooms, Shift+scroll pans horizontally."""
        if self._touchpad:
            self._wheel_pan(0.0, -0.18 if event.delta > 0 else 0.18)
        else:
            self._wheel_zoom(event)

    def _on_wheel_hpan(self, event):
        self._wheel_pan(-0.18 if event.delta > 0 else 0.18, 0.0)

    def _wheel_pan(self, dxf, dyf):
        if self._img is None:
            return
        self._pan_key(dxf, dyf)

    def _toggle_touchpad(self):
        self._touchpad = bool(self._touch_var.get())
        self._set_status(
            "Touchpad: two-finger scroll pans · Shift=horizontal · Ctrl=zoom"
            if self._touchpad else "Mouse: wheel zooms on the cursor",
            T.INK_SECONDARY)

    def _wheel_zoom(self, event):
        if self._img is None:
            return
        factor = 0.8 if event.delta > 0 else 1.25   # in / out, anchored on cursor
        xd, yd = self._canvas_to_img(event.x, event.y)
        x0, y0, x1, y1 = self._view
        nx0 = xd + (x0 - xd) * factor; nx1 = xd + (x1 - xd) * factor
        ny0 = yd + (y0 - yd) * factor; ny1 = yd + (y1 - yd) * factor
        if (nx1 - nx0) < 8 or (ny1 - ny0) < 8:       # max zoom-in
            return
        h, w = self._img.shape[:2]
        if (nx1 - nx0) > 8 * w and (ny1 - ny0) > 8 * h:   # too far out -> refit
            self._fit_view(); self._repaint(); return
        self._view = [nx0, ny0, nx1, ny1]
        self._repaint()

    def _pan_key(self, dxf, dyf):
        if self._img is None:
            return
        x0, y0, x1, y1 = self._view
        dx = dxf * (x1 - x0); dy = dyf * (y1 - y0)
        self._view = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        self._repaint()

    def _reroute(self):
        """G / Generate: turn the target that is showing into metal.

        Under two-step generation this is the second half of a pick — the click
        fitted a target and drew it, this routes it — so a misrecognised shape
        costs a corner drag rather than a wasted route."""
        if self._pending is not None:
            self._generate_pending(force=False)
            return
        # Reachable with nothing picked via the G key, which does not know the
        # button is disabled — so say it on the status chip, where the operator
        # is looking, and not only in the Console tab.
        if self._last_click is None:
            self._set_status("Click a flake on the view first", T.AMBER)
            self.bridge.log("Click a flake first", "warn")
            return
        # `tri` carries a drawn triangle back through, so re-routing a manual
        # pick keeps the operator's shape instead of re-running the detector
        # that could not find it in the first place.
        self._route(*self._last_click, tri=self._last_tri)

    @staticmethod
    def _opt_float(field):
        """A field's value, or None when it is blank.

        Blank and 0 must not collapse: for the optional generator params, blank
        means "auto-fit / scale with the flake", while 0 is a real request for a
        degenerate shape. ``float(x or 0)`` would silently turn the former into
        the latter."""
        s = field.get().strip()
        return float(s) if s else None      # ValueError -> _read_params' guard

    def _read_shape_params(self, pattern, ppu):
        """The current pattern's ``shape_params``, in px.

        Only the keys that apply to this shape are considered, and any the user
        left blank are OMITTED rather than defaulted — that is what lets the
        generator auto-fit them to the largest that fits."""
        out = {}
        for key, attr, pats, is_len in _SHAPE_PARAMS:
            if pattern not in pats:
                continue
            v = self._opt_float(getattr(self, attr))
            if v is None:
                continue
            out[key] = v * ppu if is_len else v
        return out

    def _read_params(self):
        """Read the µm / count parameter fields into engine kwargs (px where the
        engine wants pixels; µm are converted via the µm/px scale). Returns a
        dict, or None if a field is non-numeric."""
        try:
            ppu = self._ppu()
            wire_um = float(self._wire.get() or 1.0)
            gap_um = float(self._gap.get() or 1.0)
            overhang_um = float(self._overhang.get() or 7.0)
            widen = float(self._widen.get() or 10.0)
            nterm = max(2, int(float(self._nterm.get() or 2)))
            hall_pairs = max(1, int(float(self._hallpairs.get() or 2)))
            chan_w_um = max(0.0, float(self._chanw.get() or 0.0))
            hall_space_um = float(self._hallspace.get() or 0.0)
            rot = float(self._rot.get() or 0.0)
            pad_thresh = float(self._padthresh.get() or 0.85)
            timeout = float(self._timeout.get() or 10.0)
            etch = float(self._etch.get() or 1.0) > 0.5
            avoid = float(self._avoid.get() or 0.0) > 0.5
            pattern = self._pattern_code()
            shape_params = self._read_shape_params(pattern, ppu)
            vpads = float(self._vpads.get() or 0.0) > 0.5
            vpads_force = float(self._vpads_force.get() or 0.0) > 0.5
            vpad_size_um = self._opt_float(self._vpad_size)
            vpad_dist_um = self._opt_float(self._vpad_dist)
            etch_around = float(self._etch_around.get() or 0.0) > 0.5
            etch_margin_um = self._opt_float(self._etch_margin)
            etch_keep_metal = float(self._etch_keep_metal.get() or 0.0) > 0.5
        except ValueError:
            return None
        return {
            "ppu": ppu, "pad_thresh": pad_thresh,
            "wire_px": max(0.5, wire_um * ppu), "gap_px": max(1.0, gap_um * ppu),
            "overhang_px": overhang_um * ppu, "wide_mult": widen,
            "timeout_s": timeout, "n_terminals": int(nterm), "rot_deg": rot,
            "etch_bridges": etch, "avoid_particles": avoid,
            "hall_pairs": int(hall_pairs), "channel_w": chan_w_um * ppu,
            "hall_spacing": (hall_space_um * ppu if hall_space_um > 0 else None),
            # None here means "generator decides": blank shape params auto-fit,
            # and blank virtual-pad sizes scale with the flake.
            "shape_params": shape_params or None,
            "virtual_pads": vpads, "force_virtual_pads": vpads_force,
            "virtual_pad_px": (vpad_size_um * ppu if vpad_size_um else None),
            "virtual_pad_dist_px": (vpad_dist_um * ppu if vpad_dist_um else None),
            "etch_around": etch_around,
            # the generator's own default is 25 px; keep a physical 12.5 µm here
            # so the margin means the same thing at any magnification
            "etch_margin_px": ((etch_margin_um if etch_margin_um is not None
                                else 12.5) * ppu),
            "etch_keep_metal": etch_keep_metal,
        }

    # ------------------------------------------- per-user prefs / feedback loop

    # generator param field <-> prefs key (the µm / counts / flags we persist).
    # Every field the Settings dialog shows must be reachable from here or one of
    # the two lists below, or "Save my defaults" silently drops it.
    _PREF_FIELDS = [("wire_um", "_wire"), ("gap_um", "_gap"),
                    ("overhang_um", "_overhang"), ("wide_mult", "_widen"),
                    ("n_terminals", "_nterm"), ("hall_pairs", "_hallpairs"),
                    ("chan_w_um", "_chanw"), ("hall_spacing_um", "_hallspace"),
                    ("elec_rot_deg", "_rot"), ("pad_thresh", "_padthresh"),
                    ("timeout_s", "_timeout"),
                    ("etch_shorts", "_etch"), ("avoid_particles", "_avoid"),
                    ("virtual_pads", "_vpads"),
                    ("force_virtual_pads", "_vpads_force"),
                    ("etch_around", "_etch_around"),
                    ("etch_keep_metal", "_etch_keep_metal"),
                    ("etch_margin_um", "_etch_margin")]

    # BLANK-ABLE fields (prefs.OPTIONAL). Blank means "generator fits it", so a
    # blank is stored by OMITTING the key — never as 0, which asks for a
    # degenerate shape. Absent on load therefore means "clear the field", not
    # "leave whatever the last pattern put there".
    _PREF_FIELDS_OPT = [("shape_len_um", "_shape_len"),
                        ("shape_width_um", "_shape_width"),
                        ("arm_len_um", "_arm_len"), ("arm_w_um", "_arm_w"),
                        ("etch_clear_um", "_etch_clear"),
                        ("min_feat_um", "_min_feat"),
                        ("shape_aspect", "_shape_aspect"),
                        ("neck_w_um", "_neck_w"), ("neck_len_um", "_neck_len"),
                        ("r_out_um", "_r_out"), ("r_in_um", "_r_in"),
                        ("slot_deg", "_slot_deg"),
                        ("vpad_size_um", "_vpad_size"),
                        ("vpad_dist_um", "_vpad_dist")]

    # Flags that change every routed device but live behind Settings…, so a saved
    # default would apply with nothing on the panel to show for it. Announce them.
    _STICKY_FLAGS = [("_vpads_force", "forces virtual pads"),
                     ("_vpads", "falls back to virtual pads"),
                     ("_etch_around", "etches around the target"),
                     ("_avoid", "avoids particles")]

    def _fields_to_prefs(self):
        out = {}
        for key, attr in self._PREF_FIELDS:
            try:
                out[key] = float(getattr(self, attr).get())
            except Exception:
                pass
        for key, attr in self._PREF_FIELDS_OPT:
            try:
                raw = getattr(self, attr).get().strip()
            except Exception:
                continue
            if not raw:
                continue                    # blank = auto-fit -> omit the key
            try:
                out[key] = float(raw)
            except Exception:
                pass
        return out

    def _prefs_to_fields(self, params, *, clear_missing=False):
        """Push saved params into the fields.

        ``clear_missing`` blanks any OPTIONAL field the params don't carry —
        right when loading a pattern or a project (absent means auto-fit), wrong
        when applying a sparse suggestion, which must not wipe what's set."""
        def _put(attr, v):
            getattr(self, attr).set(f"{v:g}" if isinstance(v, float) else str(v))

        for key, attr in self._PREF_FIELDS:
            if key in params and hasattr(self, attr):
                _put(attr, params[key])
        for key, attr in self._PREF_FIELDS_OPT:
            if not hasattr(self, attr):
                continue
            if key in params:
                _put(attr, params[key])
            elif clear_missing:
                getattr(self, attr).set("")

    def _sticky_flags_on(self):
        """Which Settings-only flags are currently ON, in words."""
        on = []
        for attr, what in self._STICKY_FLAGS:
            try:
                if getattr(self, attr).get().strip() == "1":
                    on.append(what)
            except Exception:
                pass
        return on

    def _load_pattern_prefs(self):
        """Load the effective params for the CURRENT pattern into the fields."""
        self._prefs_to_fields(prefs.effective_params(self._pattern_code()),
                              clear_missing=True)
        on = self._sticky_flags_on()
        if on:
            # Never silently: a saved flag changes the output of every device and
            # is invisible until you open Settings…
            try:
                self._set_status("Your '%s' defaults: %s — see Settings…"
                                 % (self._pattern_code(), ", ".join(on)), T.AMBER)
            except Exception:
                pass

    def _save_my_defaults(self):
        """Save the current fields as THIS user's defaults for THIS pattern.
        No password — the user file is theirs."""
        try:
            pat = self._pattern_code()
            saved = self._fields_to_prefs()
            f = prefs.save_user_params(saved, pattern=pat)
            # Name the count: the dialog promises these are kept, so say how many
            # actually were rather than leaving the user to trust it.
            self._set_status(f"Saved {len(saved)} settings as your '{pat}' "
                             "defaults", T.GREEN)
            self.bridge.log(f"Saved your {pat} defaults ({len(saved)} keys) -> {f}")
        except Exception as e:
            self.bridge.log(f"Could not save prefs: {e}", "warn")

    def _apply_learned(self):
        pat = self._pattern_code()
        sug = {}
        try:
            sug = prefs.suggest_from_feedback(pat)
        except Exception:
            pass
        if not sug:
            self._set_status(f"Not enough '{pat}' feedback yet to learn "
                             "defaults", T.AMBER)
            return
        self._prefs_to_fields(sug)
        self._set_status(f"Applied learned '{pat}' defaults (median of your "
                         "kept devices)", T.GREEN)

    def _record_feedback(self, kind, dev=None):
        """Log one feedback event with CONTEXT (what makes the choice
        conditional), so a later training step can learn per-context.

        An operator-drawn shape rides in ``context``, not as a new ``kind``:
        ``kind`` is a documented enum {accept, adjust, force, reject} and
        ``suggest_from_feedback`` learns from the accept/adjust ones — a drawn
        device IS accepted, so inventing a 'draw' kind would silently drop it
        out of the very thing the log feeds.
        """
        try:
            ctx = {"method": self._method.get()}
            ctx["drawn"] = bool(dev.get("drawn") if dev is not None
                                else self._route_meta.get("drawn"))
            res = self._result
            tri = getattr(res, "triangle", None) if res is not None else None
            if tri is not None:
                np = self._mods["np"]
                v = np.asarray(tri, float)
                ctx["flake_side_px"] = round(float(np.mean(
                    [np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)])), 1)
            ctx["ppu"] = round(self._ppu(), 4)
            prefs.record_feedback(kind, self._pattern_code(),
                                  self._fields_to_prefs(), context=ctx)
        except Exception:
            pass

    def _settings_dialog(self):
        """The set-and-forget generator params, off the main panel.

        Entries bind to the hidden LabeledFields' own StringVars, so edits are
        live — there is nothing to apply, and every existing reader (routing,
        prefs, save) sees them immediately. Only the rows that apply to the
        current pattern are shown, matching the panel's own visibility rule."""
        pat = self._pattern_code()
        dlg = tk.Toplevel(self.app.root)
        dlg.title("AutoDraw settings")
        dlg.configure(bg=T.CARD)
        dlg.transient(self.app.root)
        W.set_window_icon(dlg)
        ttk.Label(dlg, text=f"Generator settings for '{pat}'. Changes apply "
                            "immediately; 'Save my defaults' on the panel keeps "
                            "them for next time. Leave a shape or virtual-pad "
                            "size blank to let the generator fit it.",
                  style="Secondary.TLabel", wraplength=380, justify="left"
                  ).pack(anchor="w", padx=T.PAD_L, pady=(T.PAD_L, T.PAD))
        rows = [r for r in self._settings_rows if pat in r[1]]
        if not rows:
            ttk.Label(dlg, text="This pattern has no extra settings.",
                      style="Muted.TLabel").pack(anchor="w", padx=T.PAD_L)
        for field, _pats, label, unit in rows:
            row = ttk.Frame(dlg, style="Card.TFrame")
            row.pack(fill="x", padx=T.PAD_L, pady=T.PAD_S)
            row.columnconfigure(0, minsize=130)
            ttk.Label(row, text=label, style="Secondary.TLabel"
                      ).grid(row=0, column=0, sticky="w")
            if unit == "0/1":
                # A flag reads better as a checkbox, but it stays the SAME
                # StringVar underneath ("1"/"0"), so _read_params and the prefs
                # round-trip see exactly what they always did.
                ttk.Checkbutton(row, variable=field.var, onvalue="1",
                                offvalue="0", style="TCheckbutton"
                                ).grid(row=0, column=1, sticky="w")
            else:
                ttk.Entry(row, textvariable=field.var, width=8,
                          style="Mono.TEntry", font=T.font("mono", T.FS_MD)
                          ).grid(row=0, column=1, sticky="w", padx=(0, T.PAD_S))
                if unit:
                    ttk.Label(row, text=unit, style="Muted.TLabel"
                              ).grid(row=0, column=2, sticky="w")
            # Same hover description as the panel field, now that the row is built.
            desc = self._field_desc.get(field)
            if desc:
                W.Tooltip(row, desc)
        brow = ttk.Frame(dlg, style="Card.TFrame")
        brow.pack(anchor="e", padx=T.PAD_L, pady=T.PAD_L)
        ttk.Button(brow, text="Reset to saved", style="Ghost.TButton",
                   command=self._reset_settings).pack(side="left")
        ttk.Button(brow, text="Done", style="Accent.TButton",
                   command=dlg.destroy).pack(side="left", padx=(T.PAD, 0))
        self._settings_win = dlg
        return dlg

    def _reset_settings(self):
        """Put every field back to this pattern's saved defaults."""
        try:
            self._load_pattern_prefs()
            self._set_status(f"Settings reset to your saved "
                             f"'{self._pattern_code()}' defaults", T.GREEN)
        except Exception as e:
            self.bridge.log(f"Could not reload prefs: {e}", "warn")

    def _admin_dialog(self):
        """GUI unlock: type the admin passphrase to write the SHARED admin
        defaults (for the current pattern) from the current fields. Needs BOTH
        the passphrase and OS write permission on the shared admin dir."""
        pat = self._pattern_code()
        dlg = tk.Toplevel(self.app.root)
        dlg.title("Admin defaults")
        dlg.configure(bg=T.CARD)
        dlg.transient(self.app.root)
        dlg.grab_set()
        locked = prefs.admin_is_locked()
        msg = (f"Enter the admin passphrase to write the SHARED defaults for "
               f"'{pat}'." if locked else
               f"No admin passphrase is set yet — the phrase you enter now "
               f"becomes it (pattern '{pat}').")
        ttk.Label(dlg, text=msg, style="Secondary.TLabel", wraplength=400,
                  justify="left").pack(anchor="w", padx=T.PAD_L,
                                       pady=(T.PAD_L, T.PAD_S))
        ttk.Label(dlg, text=str(prefs.admin_path()), style="Muted.TLabel",
                  wraplength=400, justify="left").pack(anchor="w", padx=T.PAD_L)
        pw = tk.StringVar()
        ent = ttk.Entry(dlg, textvariable=pw, show="*", width=34)
        ent.pack(anchor="w", padx=T.PAD_L, pady=T.PAD)
        ent.focus_set()
        note = ttk.Label(dlg, text="", style="Muted.TLabel", wraplength=400,
                         justify="left")
        note.pack(anchor="w", padx=T.PAD_L)

        def _apply(_ev=None):
            ok, m = prefs.set_admin_defaults(self._fields_to_prefs(), pw.get(),
                                             pattern=pat)
            note.configure(text=m, foreground=T.GREEN if ok else T.RED)
            if ok:
                self.bridge.log(m)
                dlg.after(1200, dlg.destroy)

        row = ttk.Frame(dlg, style="Card.TFrame")
        row.pack(anchor="e", padx=T.PAD_L, pady=T.PAD_L)
        ttk.Button(row, text="Write admin defaults", style="Accent.TButton",
                   command=_apply).pack(side="left")
        ttk.Button(row, text="Cancel", style="Ghost.TButton",
                   command=dlg.destroy).pack(side="left", padx=(T.PAD, 0))
        ent.bind("<Return>", _apply)

    def _route(self, ix, iy, tri=None):
        """The operator picked at (ix, iy). ``tri`` is their OWN triangle when
        they drew it by hand, and then the detector is skipped entirely.

        Recording the pick here (rather than in the click handler) means every
        route path leaves one behind, so Generate / G always know what to act on.
        """
        self._last_click = (ix, iy)
        self._last_tri = tri            # a bare click means "detector, you pick"
        # Click inside an already-routed flake -> remove that device (toggle off).
        for i, dev in enumerate(self._devices):
            if _pt_in_tri((ix, iy), getattr(dev["res"], "triangle", None)):
                if not self._confirm_discard_edits("Removing this device",
                                                   [dev]):
                    return
                del self._devices[i]
                if self._pending is not None and self._pending.get("dev") is dev:
                    self._pending = None    # its target went with it
                self._result = self._devices[-1]["res"] if self._devices else None
                self._design_polys_px = self._all_design_polys()
                self._repaint(); self._reset_runstrip()
                self._set_status(
                    f"Removed device — {len(self._devices)} left", T.INK_SECONDARY)
                self._update_gate()
                return
        # Click inside a found candidate -> adopt the fit the scan already made
        # and showed them, rather than re-detecting the same flake behind their
        # back and possibly selecting a different shape than the one they aimed at.
        if tri is None:
            cand = self._candidate_at(ix, iy)
            if cand is not None:
                self._adopt_candidate(cand)
                return
        # Two-step, unless asked otherwise — and never for the legacy 3-term T,
        # which routes from a CLICK (pipeline.autodraw_electrodes picks its own
        # triangle and has no override). Showing corner handles for a shape that
        # cannot be honoured would be an offer to correct something that then
        # silently is not corrected; and since two-step hands the target back as
        # `tri`, _do_route would refuse every Generate on that pattern outright.
        if tri is None and not self._one_step() and \
                self._pattern_code() in self._rich:
            self._pick_target(ix, iy)       # two-step: fit and show, don't route
            return
        self._do_route(ix, iy, force=False, tri=tri)

    # ---------------------------------------------------- two-step generation
    #
    # Ported from auto_pattern's bench, where picking a target and generating its
    # electrodes are two separate acts. Routing on the click reads as faster, and
    # is — right up until the detector fits the wrong shape, which is the case
    # the manual draw tool and the Force button both exist for. Then the route is
    # wasted work on a proxy the operator was always going to correct, and it has
    # to be thrown away and re-run anyway. So the click ends at a TARGET with
    # draggable corners, and Generate (or G) turns that target into metal.
    #
    # `_pending` is that target, and it stays live after generating: its corners
    # keep their handles, so a shape can be corrected and re-generated without
    # re-picking it. `dev` is the device it produced, so a re-generate REPLACES
    # that device rather than stacking a second one onto the same flake.

    def _one_step(self) -> bool:
        return bool(self._one_step_var.get())

    def _toggle_one_step(self):
        self._update_gate()
        self._set_status(
            "One-step: a click routes immediately" if self._one_step()
            else "Two-step: a click fits the target, G / Generate routes it",
            T.INK_SECONDARY)

    def _pick_target(self, ix, iy):
        """Step 1: fit the target under the click and show it, WITHOUT routing."""
        self._set_status("Finding the target…", T.AMBER)
        img = self._img
        method = self._method.get()
        if method == "opencv" and not self._cv2_ok():   # same fallback as _do_route
            self.bridge.log("OpenCV (cv2) not installed — using v2. Install it "
                            "with: pip install -e .[dl]", "warn")
            method = "v2"

        def compute():
            img_u8, img_d = self._mods["io"].read_gray(img)
            return self._fit_target(img_u8, img_d, ix, iy, method)

        self.bridge.run_compute(
            compute, on_done=lambda r: self._target_picked(ix, iy, method, r),
            on_error=lambda m: self._set_status(m, T.RED))

    def _target_picked(self, ix, iy, method, found):
        """Step 1 finished: hold the target and draw it with draggable corners."""
        v, outline, label, conf = found
        if v is None:
            self._pending = None
            self._repaint()
            self._update_gate()
            self._set_status(self._no_target_msg(method), T.AMBER)
            return
        self._pending = {"tri": v, "outline": outline, "click": (ix, iy),
                         "label": label, "conf": conf, "drawn": False,
                         "dev": None, "moved": False}
        self._repaint()
        self._update_gate()
        # smart-select also says WHAT it thinks it grabbed — worth showing, since
        # a "particle" or "pad" hit means the click missed the flake, and that is
        # exactly the misfit the operator is here to catch before routing.
        what = f"Target {label} ({conf:.0%})" if label else "Target found"
        self._set_status(
            f"{what} — drag a corner to correct it, then G / Generate",
            T.GREEN if (not label or label in ("triangle", "flake_other"))
            else T.AMBER)

    def _generate_pending(self, force=False):
        """Step 2: route the pending target."""
        p = self._pending
        dev = p.get("dev")
        if dev is not None and dev in self._devices:
            # It has been generated once already, so this is a re-generate: drop
            # the device it made. Leaving it would put two devices on one flake.
            if not self._confirm_discard_edits("Re-generating this device",
                                               [dev]):
                return
            self._devices.remove(dev)
            self._result = self._devices[-1]["res"] if self._devices else None
            self._design_polys_px = self._all_design_polys()
            p["dev"] = None
        self._do_route(p["click"][0], p["click"][1], force=force, tri=p["tri"],
                       outline=p.get("outline"),
                       # A corner they dragged makes the shape theirs, not the
                       # detector's — which is exactly what `drawn` records.
                       drawn=bool(p.get("drawn") or p.get("moved")))

    def _force_route(self):
        """Re-route the last click IGNORING restrictions (lead overlap / parallel
        pad-share / not-enough-outward). The generator returns a set even if it
        breaks a rule; the user then hand-corrects it by dragging vertices."""
        if self._pending is not None:
            self._generate_pending(force=True)
            return
        if self._last_click is None:
            self._set_status("Click a flake on the view first", T.AMBER)
            self.bridge.log("Click a flake first", "warn")
            return
        self._do_route(self._last_click[0], self._last_click[1], force=True,
                       tri=self._last_tri)

    def _do_route(self, ix, iy, force=False, tri=None, outline=None, drawn=None):
        if tri is not None and self._pattern_code() not in self._rich:
            # The legacy 3-term T routes from a CLICK: pipeline.autodraw_electrodes
            # picks its own triangle and has no override. Say so, rather than
            # route the detector's triangle and pass it off as the operator's.
            # The target is kept, so switching pattern + Generate works.
            #
            # Reachable by picking a target under a rich pattern and THEN
            # switching to this one — clicking with it selected never fits a
            # target in the first place (see _route).
            self._set_status("'3-term T (classic)' picks its own triangle — it "
                             "cannot route this one. Choose another pattern, "
                             "then Generate", T.AMBER)
            self.bridge.log("The legacy 3-term T path picks its own triangle, "
                            "so it cannot route a target you drew or corrected; "
                            "choose a rich pattern (2-term FET etc.) and press "
                            "Generate", "warn")
            return
        self._set_status("Forcing…" if force else "Routing…", T.AMBER)
        pipeline = self._mods["pipeline"]
        img = self._img
        P = self._read_params()
        if P is None:
            self.bridge.log("Pattern parameters must be numeric", "warn")
            self._set_status("Bad parameter", T.RED)
            return
        method = self._method.get()
        if method == "opencv" and not self._cv2_ok():   # graceful fallback
            self.bridge.log("OpenCV (cv2) not installed — using v2. Install it "
                            "with: pip install -e .[dl]", "warn")
            method = "v2"
        pattern = self._pattern_code()
        cached_pads = self._pads
        # Snapshot how this route was asked for; _on_routed stores it on the
        # device so save/load and the feedback log see the settings that
        # actually produced it.
        # "drawn" is PROVENANCE: this device's shape came from the operator, not
        # the detector. Nothing consumes it yet — it is recorded now because it
        # cannot be recovered later, and a manual draw is exactly the correction
        # a training pass would want as a label.
        #
        # It is passed IN, never inferred from `tri is not None`: under two-step
        # generation every Generate hands back a triangle, so inferring it would
        # mark every device on the chip operator-drawn and the label would mean
        # nothing. `None` keeps the old inference for callers that pass a bare
        # drawn triangle and nothing else.
        if drawn is None:
            drawn = tri is not None
        self._route_meta = {"eparams": self._fields_to_prefs(),
                            "epattern": pattern, "forced": bool(force),
                            "drawn": bool(drawn)}
        # Cross-set avoidance: other devices' metal are obstacles; their used pad
        # centres forbid a 2nd shared pad (an accidental parallel connection).
        obstacles, device_pads = self._cross_set()

        if pattern not in self._rich:        # the legacy 3-terminal-T path
            wire_px, gap_px = P["wire_px"], P["gap_px"]
            # the legacy 3-term-T detector only does v1/v2 — map the mask
            # segmenters onto v2
            m3 = method if method in ("v1", "v2") else "v2"

            def compute():
                return pipeline.autodraw_electrodes(
                    img, (ix, iy), wire_width_px=wire_px, spacing_px=gap_px,
                    method=m3, pads=cached_pads)
        else:
            def compute():
                return self._compute_rich(img, ix, iy, pattern, method, P,
                                          obstacles, device_pads, force, tri,
                                          outline)

        self.bridge.run_compute(compute, on_done=self._on_routed,
                                on_error=lambda m: self._set_status(m, T.RED))

    def _cross_set(self):
        """(obstacles, device_pads) gathered from every placed device."""
        obstacles, device_pads = [], []
        for dev in self._devices:
            obstacles += dev["obst"]
            if dev["padc"]:
                device_pads.append(dev["padc"])
        return obstacles, device_pads

    def _all_design_polys(self):
        polys = []
        for dev in self._devices:
            polys += [p for p in dev["res"].polys if p is not None and len(p) >= 3]
        return polys

    # ------------------------------------------ derived geometry (rebuildable)

    def _pad_rect_poly(self, rect):
        np = self._mods["np"]
        x, y, w, h = [float(t) for t in rect]
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)

    def _rebuild_polys(self, res):
        """Recompute ``res.polys`` (what gets exposed) from the ribbons.

        Kept as a derived view so a structural edit — insert/remove a vertex,
        delete a line — is a single source-of-truth change. Vertex DRAGS mutate
        the arrays in place and need no rebuild; anything that replaces or
        empties an array does.

        No-op for the legacy 3-term ``AutodrawResult``, whose ``polys`` is a
        read-only property over base/pad polys and which has no ribbons."""
        if getattr(res, "contacts", None) is None or \
                getattr(res, "leads", None) is None:
            return list(res.polys)
        polys = [p for p in (list(res.contacts) + list(res.leads))
                 if p is not None and len(p) >= 3]
        polys += [self._pad_rect_poly(r)
                  for r in (getattr(res, "padrects", None) or [])]
        res.polys = polys
        return polys

    def _rebuild_obst(self, dev):
        """Refresh a device's obstacle set (its metal, as other devices see it)
        after its geometry changed, so later routes still avoid the real shape."""
        np = self._mods["np"]
        res = dev["res"]
        if getattr(res, "contacts", None) is not None and \
                (res.contacts or res.leads or getattr(res, "detected", None)):
            dev["obst"] = [np.asarray(p, float) for p in
                           (list(res.contacts) + list(res.leads))
                           if p is not None and len(p) >= 3]
        else:                               # 3-term T (AutodrawResult)
            dev["obst"] = [np.asarray(p, float) for p in res.polys
                           if p is not None and len(p) >= 3]

    def _refresh_device(self, dev):
        """One device's geometry changed: rebuild what is derived from it, mark
        it hand-edited, and redraw."""
        self._rebuild_polys(dev["res"])
        self._rebuild_obst(dev)
        dev["edited"] = True
        self._design_polys_px = self._all_design_polys()
        self._repaint()

    # ------------------------------------------- protecting hand-edited routes

    def _edited_devices(self):
        return [d for d in self._devices if d.get("edited")]

    def _confirm_discard_edits(self, action: str, devs=None) -> bool:
        """Ask before an action throws away manual route edits.

        A hand-corrected route is operator work the generator cannot reproduce —
        re-running it yields the machine's answer again, not the correction. So
        anything that would overwrite or drop an edited device asks first;
        untouched devices are regenerated silently as before."""
        devs = self._edited_devices() if devs is None else \
            [d for d in devs if d.get("edited")]
        if not devs:
            return True
        n = len(devs)
        return W.confirm(
            self.app.root, "Discard manual edits?",
            f"{action} discards hand-edited routes on "
            f"{n} device{'s' if n > 1 else ''}. The generator cannot reproduce "
            f"those corrections — they are gone for good.",
            detail_lines=[f"{n} edited device{'s' if n > 1 else ''} affected",
                          "Save the project first to keep them"],
            ok_text="Discard edits", danger=True)

    # ------------------------------------------------------- save / load project

    def _device_geom(self, res):
        """The savable geometry of one device (everything the overlays and the
        GDS need to be rebuilt without re-routing)."""
        return {
            "contacts": list(getattr(res, "contacts", None) or []),
            "leads": list(getattr(res, "leads", None) or []),
            "channel": list(getattr(res, "channel", None) or []),
            "etch": list(getattr(res, "etch", None) or []),
            "exposure": list(getattr(res, "exposure", None) or []),
            "pads": list(getattr(res, "padrects", None) or []),
            "detected": list(getattr(res, "detected", None) or []),
        }

    def _save_project(self):
        """Write the whole session to a ``.adproj`` so it can be reopened later
        with every hand edit intact."""
        if not self._devices:
            self.bridge.log("Nothing to save — route a device first", "warn")
            self._set_status("Nothing to save", T.AMBER)
            return
        project = self._mods["project"]
        init = self._proj_path or project.default_path(self._img_path)
        path = filedialog.asksaveasfilename(
            title="Save AutoDraw project", defaultextension=".adproj",
            initialfile=os.path.basename(init),
            initialdir=os.path.dirname(init) or None,
            filetypes=[("AutoDraw project", "*.adproj"), ("All", "*")])
        if not path:
            return
        devices = [{"id": i + 1,
                    "triangle": getattr(d["res"], "triangle", None),
                    "outline": getattr(d["res"], "outline", None),
                    "geom": self._device_geom(d["res"]),
                    "eparams": d.get("eparams"), "epattern": d.get("epattern"),
                    "forced": d.get("forced"), "edited": d.get("edited"),
                    "drawn": d.get("drawn")}
                   for i, d in enumerate(self._devices)]
        # The image-wide detected pads are a property of the FRAME, not of any
        # one device — store them once and hand the same list back to every
        # device on load.
        pads_px = [[float(v) for v in p.bbox] for p in (self._pads or [])]
        # Read every Tk var HERE, on the Tk thread: the closure below runs on a
        # compute thread, where touching a widget/var is undefined behaviour.
        img = self._img
        img_path = self._img_path
        upp = self._upp.get_float(self._um_per_px)
        pattern = self._pattern_code()
        params = self._fields_to_prefs()
        method = self._method.get()
        try:
            self._layer_map()           # commits the GDS entries into _layers
        except ValueError as e:
            self._set_status(str(e), T.RED)
            self.bridge.log(f"Save project: {e}", "warn")
            return
        layers = [{k: lay[k] for k in ("key", "color", "visible", "gds_num")}
                  for lay in self._layers]
        self._set_status("Saving project…", T.AMBER)

        def build():
            # Fiducial fit is the expensive part (a matched filter over the
            # whole frame), so it runs here on the compute thread — and a frame
            # with no crosses simply yields no site ids.
            grid = project.fit_chip_grid(img)
            proj = project.build(image=img_path, scale=upp, params=params,
                                 pattern=pattern, devices=devices, grid=grid,
                                 extra={"pads_px": pads_px, "method": method,
                                        "layers": layers})
            project.save(path, proj)
            sited = sum(1 for d in proj["devices"] if d.get("site"))
            return path, len(proj["devices"]), sited

        self.bridge.run_compute(build, on_done=self._saved,
                                on_error=self._save_failed)

    def _saved(self, result):
        path, n, sited = result
        self._proj_path = path
        note = (f"{sited}/{n} chip-sited" if sited else
                "no chip fiducials found — devices saved without a site id")
        self._set_status(f"Saved {n} device(s) — {note}",
                         T.GREEN if sited else T.AMBER)
        self.bridge.log(f"Saved project ({n} device(s), {note}) -> {path}")

    def _save_failed(self, msg):
        self._set_status("Save failed", T.RED)
        self.bridge.log(f"Save project failed: {msg}", "error")

    def _load_project(self):
        """Reopen a ``.adproj``: restore the image, scale, params and pattern,
        then REDRAW each device's saved geometry.

        It deliberately does not re-route. Re-routing would regenerate the
        machine's answer and throw away every manual vertex edit — redrawing the
        stored geometry is the only thing that carries hand corrections across
        sessions."""
        if not self._confirm_discard_edits("Load a project"):
            return
        project = self._mods["project"]
        path = filedialog.askopenfilename(
            title="Open AutoDraw project",
            filetypes=[("AutoDraw project", "*.adproj"), ("All", "*")])
        if not path:
            return
        try:
            proj = project.load(path)
        except (OSError, ValueError) as e:
            self._set_status("Not a project file", T.RED)
            self.bridge.log(f"Load project failed: {e}", "error")
            return
        img_path = proj.get("image")
        if img_path and os.path.exists(img_path):
            np = self._mods["np"]
            Image = self._mods["Image"]

            def load():
                return np.asarray(Image.open(img_path).convert("L"))

            self.bridge.run_compute(
                load,
                on_done=lambda im: self._project_image_ready(proj, path, im,
                                                             img_path),
                on_error=lambda m: self._load_failed(m))
            return
        if self._img is None:
            self._set_status("Project image missing — open a frame first", T.RED)
            self.bridge.log(
                f"Project image not found ({img_path or 'none recorded'}) and no "
                "frame is open — open the frame, then load the project again",
                "error")
            return
        self.bridge.log(
            f"Project image not found ({img_path or 'none recorded'}) — "
            "restoring the geometry onto the current frame", "warn")
        self._restore_project(proj, path)

    def _project_image_ready(self, proj, path, img, img_path):
        self._set_image(img, from_file=True, path=img_path)
        self._grab_pos = None       # a reloaded file has no known stage position
        self._restore_project(proj, path)

    def _load_failed(self, msg):
        self._set_status("Load failed", T.RED)
        self.bridge.log(f"Load project failed: {msg}", "error")

    def _restore_project(self, proj, path):
        """Rebuild the device set from a loaded project — redraw, never re-route."""
        project = self._mods["project"]
        np = self._mods["np"]
        self._devices = []
        self._result = None
        self._proj_path = path
        if proj.get("scale"):
            self._um_per_px = float(proj["scale"])
            self._upp.set(f"{float(proj['scale']):g}")
            self._upp_prov.configure(text="from project", foreground=T.GREEN)
        if proj.get("params"):
            # A project must come back as it was saved: a shape size the project
            # doesn't carry was blank (auto-fit) when it was saved, so clear it
            # rather than inherit whatever the current session has typed.
            self._prefs_to_fields(proj["params"], clear_missing=True)
        pat = proj.get("pattern")
        if pat:
            for lbl, code in self._patterns:
                if code == pat:
                    self._pattern_label.set(lbl)
                    break
            self._apply_pattern_visibility()
        if proj.get("method"):
            self._method.set(proj["method"])
        self._restore_layers(proj.get("layers") or [])
        # one shared pad list for the frame, exactly as the save side stored it
        pads = [SimpleNamespace(bbox=tuple(float(v) for v in b))
                for b in (proj.get("pads_px") or [])]
        self._pads = pads or None
        for d in proj.get("devices", []):
            g = project.geom_to_numpy(d.get("geom") or {})
            tri = d.get("triangle")
            outline = d.get("outline")
            res = SimpleNamespace(
                ok=True, pads=pads,
                triangle=(np.asarray(tri, float) if tri else None),
                outline=(np.asarray(outline, float) if outline else None),
                polys=[], channel=g["channel"], etch=g["etch"],
                exposure=g["exposure"], contacts=g["contacts"],
                leads=g["leads"], padrects=g["pads"],
                detected=g["detected"], msg="")
            self._rebuild_polys(res)
            dev = {"res": res, "obst": [], "edited": bool(d.get("elec_edited")),
                   "padc": [(float(x) + float(w) / 2.0, float(y) + float(h) / 2.0)
                            for (x, y, w, h) in (g["detected"] or [])],
                   "eparams": d.get("eparams"), "epattern": d.get("epattern"),
                   "forced": bool(d.get("elec_forced")),
                   "drawn": bool(d.get("elec_drawn")),
                   "site": d.get("site")}
            self._rebuild_obst(dev)
            self._devices.append(dev)
            self._result = res
        self._design_polys_px = self._all_design_polys()
        # Restored devices are geometry, not a pick: there is nothing for
        # Generate to re-route until the operator clicks or draws.
        self._last_click = None
        self._last_tri = None
        self._pending = None
        self._route_failed = False
        self._repaint()
        self._reset_runstrip()
        self._update_gate()
        n = len(self._devices)
        edited = sum(1 for d in self._devices if d.get("edited"))
        self._set_status(f"Loaded {n} device(s)" +
                         (f" — {edited} hand-edited" if edited else ""), T.GREEN)
        self.bridge.log(f"Loaded project ({n} device(s)) <- {path}")
        self._run_note.configure(
            text=f"{n} device(s) restored from the project. Load Design to "
                 "expose them.", foreground=T.MUTED)

    # ----------------------------------------------- manual route vertex editing

    def _toggle_edit(self):
        self._edit = bool(self._edit_var.get())
        self._edrag = None
        self._tdrag = None
        if self._edit and self._draw:       # a click cannot mean two things
            self._draw_var.set(False)
            self._draw = False
            self._draw_pts = []
        if self._edit and self._measure:
            self._measure_var.set(False)
            self._measure = False
            self._mdrag = None
        self._repaint()
        self._update_gate()
        self._set_status(
            "Edit routes: drag a lead/contact vertex to adjust" if self._edit
            else "Edit off", T.INK_SECONDARY if self._edit else T.MUTED)

    # ------------------------------------------------- manual triangle drawing
    #
    # Ported from auto_pattern's "Draw △" toolbar mode (recognize.py's
    # `state["mode"] == "draw"` + `_draw_add_point`): three clicks place a
    # triangle by hand when the detector cannot find one. Here the finished
    # triangle goes straight to the router, so it becomes a device exactly like a
    # picked one — it just skips the detector.

    def _toggle_draw(self):
        self._draw = bool(self._draw_var.get())
        self._draw_pts = []
        if self._draw and self._edit:       # a click cannot mean two things
            self._edit_var.set(False)
            self._edit = False
            self._edrag = None
        if self._draw and self._measure:
            self._measure_var.set(False)
            self._measure = False
            self._mdrag = None
        self._repaint()
        self._update_gate()
        self._set_status(
            "Draw: click corner 1 of 3 (Esc cancels)" if self._draw
            else "Draw off", T.AMBER if self._draw else T.MUTED)

    # ------------------------------------------------- scale-measurement mode
    #
    # A draggable line whose pixel length, paired with a typed real length in um,
    # yields the µm/px scale. No modal dialog for the number (a real modal blocks
    # a withdrawn test root forever -- see the headless-Tk note in CLAUDE.md); the
    # length is an ordinary field in the section, read on the button press.

    _MEASURE_HI = "#FFD400"     # the line + its handles; not a layer colour

    def _toggle_measure(self):
        self._measure = bool(self._measure_var.get())
        self._mdrag = None
        if self._measure and self._edit:    # a click cannot mean two things
            self._edit_var.set(False)
            self._edit = False
            self._edrag = None
        if self._measure and self._draw:
            self._draw_var.set(False)
            self._draw = False
            self._draw_pts = []
        self._repaint()
        self._update_gate()
        self._set_status(
            "Measure: drag a line across a feature of known length (Esc cancels)"
            if self._measure else "Measure off",
            T.AMBER if self._measure else T.MUTED)

    def _measure_handle_at(self, ix, iy):
        """The measure line's endpoint under (ix,iy) -> 0 or 1, else None. Same
        ~12 screen-px grab radius as the target corners, so grabbing an endpoint
        to refine feels identical to nudging a triangle vertex."""
        line = self._measure_line
        if line is None:
            return None
        np = self._mods["np"]
        best, bestd = None, self._pick_r(12.0)
        for i, (vx, vy) in enumerate(line):
            d = float(np.hypot(vx - ix, vy - iy))
            if d <= bestd:
                bestd = d
                best = i
        return best

    def _measure_len(self) -> float:
        """Length of the current line in image px (0 if there is none)."""
        line = self._measure_line
        if line is None:
            return 0.0
        np = self._mods["np"]
        (ax, ay), (bx, by) = line
        return float(np.hypot(bx - ax, by - ay))

    def _measure_um_len(self):
        """The current line's length in µm, or None when no scale is set yet. Once a scale
        exists the line stops being only a calibration aid and becomes a RULER -- drag it
        across anything to read its real size."""
        px = self._measure_len()
        upp = self._upp.get_float(self._um_per_px)
        if px > 0 and upp and upp > 0:
            return px * float(upp)
        return None

    def _update_measure_readout(self):
        self._measure_len_px = self._measure_len()
        txt = f"Line: {self._measure_len_px:.1f} px"
        um_len = self._measure_um_len()
        if um_len is not None:                  # a scale exists -> read the line in µm
            txt += f"  =  {um_len:.4g} µm"
        um = self._measure_um.get_float(None)   # a known length typed -> preview the new scale
        if um and um > 0 and self._measure_len_px > 0:
            txt += f"  ->  {um / self._measure_len_px:.4g} µm/px"
        self._measure_px_lbl.configure(text=txt)

    def _apply_measure_scale(self):
        """Turn (line px, typed µm) into the µm/px scale the whole tab reads."""
        px = self._measure_len()
        if px <= 0:
            self._set_status("Drag a line on the view first", T.AMBER)
            return
        um = self._measure_um.get_float(None)
        if um is None or um <= 0:
            self._set_status("Enter the line's real length in µm", T.AMBER)
            return
        upp = um / px
        self._um_per_px = upp
        self._upp.set(f"{upp:g}")
        self._upp_prov.configure(text="measured", foreground=T.GREEN)
        self._set_status(
            f"Scale set: {upp:.4g} µm/px ({1.0 / upp:.3g} px/µm) from a "
            f"{px:.1f} px line", T.GREEN)

    def _cancel_modes(self):
        """Esc: leave whichever click-redefining mode is active. Draw and measure
        are mutually exclusive, so at most one branch fires; a no-op otherwise, so
        the key stays predictable."""
        if self._draw:
            self._cancel_draw()
        elif self._measure:
            self._measure_var.set(False)
            self._toggle_measure()
            self._set_status("Measure cancelled", T.MUTED)

    def _cancel_draw(self):
        """A no-op outside draw mode, so the key stays predictable."""
        if not self._draw:
            return
        self._draw_var.set(False)
        self._toggle_draw()
        self._set_status("Draw cancelled", T.MUTED)

    #: (label, code) for what a drawn polygon becomes. ``route`` is the historical
    #: behaviour; the etch modes make Draw an authoring tool for shaping bare film.
    _DRAW_MODES = [
        ("Route (electrodes)", "route"),
        ("Keep (etch around it)", "keep"),
        ("Remove (etch it away)", "remove"),
    ]

    def _draw_mode(self) -> str:
        lbl = self._draw_mode_label.get()
        for text, code in self._DRAW_MODES:
            if text == lbl:
                return code
        return "route"

    def _draw_add_point(self, ix, iy):
        """Place one corner. The shape closes on Enter, a double-click, or a click back
        on the FIRST corner -- so a polygon can have any number of vertices, not the
        three the triangle-only picker used to demand."""
        pts = self._draw_pts
        if len(pts) >= 3:
            # clicking the first corner again closes the ring (the usual polygon idiom)
            fx, fy = pts[0]
            if abs(fx - ix) <= self._pick_r(10.0) and abs(fy - iy) <= self._pick_r(10.0):
                self._finish_draw()
                return
        pts.append((float(ix), float(iy)))
        self._repaint()
        self._update_gate()
        n = len(pts)
        self._set_status(
            f"Draw: {n} corner{'s' if n != 1 else ''} — click more, Enter closes"
            if n >= 3 else
            f"Draw: {n} of at least 3 corners (Esc cancels)", T.AMBER)

    def _finish_draw(self):
        """Close the drawn polygon and turn it into whatever the mode says."""
        np = self._mods["np"]
        pts = list(self._draw_pts)
        if len(pts) < 3:
            self._set_status("Draw: a shape needs at least 3 corners", T.AMBER)
            return
        v = np.asarray(pts, float)
        if _poly_area(v) < _MIN_DRAW_AREA_PX:
            # Collinear corners are not a shape. Refuse rather than hand the router a
            # proxy with no interior, or the mask an empty region.
            self._draw_pts = []
            self._repaint()
            self._update_gate()
            self._set_status("Those corners are in a line — click corners with some "
                             "area between them", T.AMBER)
            return
        mode = self._draw_mode()
        self._draw_var.set(False)
        self._toggle_draw()                 # leave the mode, clear the preview
        if mode == "route":
            # The router needs a CONVEX proxy (its containment test is per-edge), so a
            # hand-drawn concave outline is hulled for routing. The etch modes below keep
            # the exact polygon -- that is the whole point of drawing one.
            hull = self._mods["hallbar"].convex_proxy(v, max_verts=8) \
                if "hallbar" in self._mods else None
            self._manual_route(np.asarray(hull if hull is not None else v, float))
        else:
            self._add_etch_shape(v, keep=(mode == "keep"))

    def _etch_margin_px(self) -> float:
        """The margin the exposure box holds around a drawn keep shape, in px."""
        um = self._opt_float(self._etch_margin)
        return float((um if um is not None else 12.5) * self._ppu())

    def _add_etch_shape(self, poly, *, keep: bool):
        """Turn a drawn polygon into an ETCH-ONLY device: mask geometry, no electrodes.

        ``keep`` -> the polygon is the material to PRESERVE and the surrounding box is
        exposed, so a large film is cut down to exactly this outline. Otherwise the
        polygon IS the region to etch away. Either way it is a normal device in the list:
        it draws on the etch/exposure layers, exports through ``_device_geom`` with the
        rest, and can be cleared like any other -- there is no second kind of object."""
        np = self._mods["np"]
        poly = np.asarray(poly, float)
        exposure = []
        if keep:
            m = self._etch_margin_px()
            x0, y0 = poly.min(0) - m
            x1, y1 = poly.max(0) + m
            exposure = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)]
        res = SimpleNamespace(
            ok=True, pads=[], triangle=None, outline=poly, polys=[],
            channel=([poly] if keep else []), etch=([] if keep else [poly]),
            exposure=exposure, contacts=[], leads=[], padrects=[], detected=[], msg="")
        self._devices.append({"res": res, "obst": [], "padc": [], "edited": True,
                              "eparams": {}, "forced": False,
                              "epattern": ("etch_keep" if keep else "etch_remove")})
        self._design_polys_px = self._all_design_polys()
        self._repaint()
        self._update_gate()
        self._set_status(
            f"Added a {'keep shape (everything around it etches)' if keep else 'etch region'}"
            f" from {len(poly)} corners", T.GREEN)

    def _manual_route(self, v):
        """Route the operator's own triangle, at its centroid.

        Routes on the spot even under two-step generation, which exists to catch
        a MISRECOGNISED shape: nothing recognised this one — the operator placed
        all three corners themselves, so there is no fit for them to check. The
        target stays live afterwards like any other, so the corners are still
        draggable if they want to nudge one and re-generate."""
        np = self._mods["np"]
        c = np.asarray(v, float).mean(0)
        self._last_click = (float(c[0]), float(c[1]))
        self._last_tri = np.asarray(v, float)
        self._do_route(self._last_click[0], self._last_click[1], force=False,
                       tri=self._last_tri, drawn=True)

    # Draw mode changes what a click DOES, so it is announced on the canvas
    # itself — the thing whose behaviour changed — and not only by the checkbox
    # across the window. Tagged "drawui", not "ov": "ov" means device overlay,
    # and the layer accounting counts it.
    _DRAW_HI = "#00E5FF"

    def _draw_overlay(self):
        t = self._img_to_canvas
        cw, _ch = self._canvas_size()
        self.canvas.create_rectangle(0, 0, cw, 22, fill=self._DRAW_HI,
                                     outline="", tags="drawui")
        _mode_word = {"route": "ROUTE", "keep": "KEEP (etch around)",
                      "remove": "REMOVE (etch away)"}[self._draw_mode()]
        _n = len(self._draw_pts)
        self.canvas.create_text(
            8, 4, anchor="nw", fill="#000000", font=T.font("mono", T.FS_SM),
            text=(f"DRAW -> {_mode_word} — {_n} corner{'s' if _n != 1 else ''}"
                  + ("  · Enter / double-click closes" if _n >= 3
                     else f"  · click {3 - _n} more")
                  + "  · Esc cancels"), tags="drawui")
        for (ix, iy) in self._draw_pts:
            px, py = t(ix, iy)
            self.canvas.create_line(px - 6, py, px + 6, py, fill=self._DRAW_HI,
                                    width=2, tags="drawui")
            self.canvas.create_line(px, py - 6, px, py + 6, fill=self._DRAW_HI,
                                    width=2, tags="drawui")
        if len(self._draw_pts) >= 2:
            pts = []
            for (ix, iy) in self._draw_pts:
                pts += list(t(ix, iy))
            self.canvas.create_line(*pts, fill=self._DRAW_HI, width=1,
                                    tags="drawui")
            if len(self._draw_pts) >= 3:        # show the ring it would close to
                self.canvas.create_line(*(list(t(*self._draw_pts[-1]))
                                          + list(t(*self._draw_pts[0]))),
                                        fill=self._DRAW_HI, width=1, dash=(4, 3),
                                        tags="drawui")

    def _draw_measure(self):
        """The scale line: a banner, the line, a square handle per endpoint, and
        the length beside it. Tagged "measui", like "drawui", so the layer
        accounting (which counts "ov") never sees it."""
        t = self._img_to_canvas
        cw, _ch = self._canvas_size()
        self.canvas.create_rectangle(0, 0, cw, 22, fill=self._MEASURE_HI,
                                     outline="", tags="measui")
        self.canvas.create_text(
            8, 4, anchor="nw", fill="#000000", font=T.font("mono", T.FS_SM),
            text="MEASURE SCALE — drag the line's ends · type the length · "
                 "Set scale · Esc", tags="measui")
        line = self._measure_line
        if line is None or len(line) != 2:
            return
        (ax, ay), (bx, by) = line
        cax, cay = t(float(ax), float(ay))
        cbx, cby = t(float(bx), float(by))
        self.canvas.create_line(cax, cay, cbx, cby, fill=self._MEASURE_HI,
                                width=2, tags="measui")
        for (px, py) in ((cax, cay), (cbx, cby)):
            self.canvas.create_rectangle(px - 4, py - 4, px + 4, py + 4,
                                         outline="#000000",
                                         fill=self._MEASURE_HI, width=1,
                                         tags="measui")
        px_len = self._measure_len()
        if px_len > 0:
            mx, my = (cax + cbx) / 2, (cay + cby) / 2
            label = f"{px_len:.1f} px"
            um_len = self._measure_um_len()
            if um_len is not None:              # scale known -> the line reads in real units
                label += f" = {um_len:.4g} µm"
            self.canvas.create_text(
                mx + 8, my - 8, anchor="w", fill=self._MEASURE_HI,
                font=T.font("mono", T.FS_SM), text=label, tags="measui")

    # ------------------------------------------------ the target's own corners
    #
    # Ported from auto_pattern's `_vertex_at` / `set_vertices`. The ROUTING PROXY
    # is a triangle whatever the flake really looks like, and it is the triangle
    # the generator anchors contacts in — so the triangle is what has to be
    # correctable, and the traced outline is drawn beside it as the evidence of
    # how well the proxy fits the material.
    #
    # These handles are live WITHOUT "Edit routes": that mode redefines the left
    # click for route ribbons, and a target correction is meant to sit inside the
    # click -> drag -> G loop rather than behind a toggle.

    def _target_vertex_at(self, ix, iy):
        """The pending target's corner under (ix,iy) -> vertex index, or None.

        The grab radius is ~12 screen px but CAPPED at 0.35x the target's
        shortest edge. Zoomed out, a flake is a few pixels across and every
        corner is within 12 screen px of the click; the cap is what keeps a click
        on a small target a CLICK (pick / pan) instead of an accidental grab of
        whichever corner happened to be nearest."""
        p = self._pending
        if p is None:
            return None
        np = self._mods["np"]
        v = np.asarray(p["tri"], float)
        n = len(v)
        if n < 3:
            return None
        shortest = min(float(np.hypot(*(v[i] - v[(i + 1) % n]))) for i in range(n))
        best = None
        bestd = min(self._pick_r(12.0), 0.35 * shortest)
        for vi in range(n):
            d = float(np.hypot(v[vi][0] - ix, v[vi][1] - iy))
            if d <= bestd:
                bestd = d
                best = vi
        return best

    def _target_move(self, vi, ix, iy):
        """Move one corner of the pending target (auto_pattern's `set_vertices`).

        Only the target moves. A device already generated from it is left exactly
        as it is until Generate runs again — the shape and the route it produced
        are two different answers, and silently re-routing under the operator
        mid-drag is what the whole two-step flow exists to avoid."""
        np = self._mods["np"]
        p = self._pending
        v = np.array(p["tri"], float)
        v[vi] = (float(ix), float(iy))
        p["tri"] = v
        p["moved"] = True
        self._repaint()

    def _draw_pending(self):
        """The target awaiting Generate: its traced outline (the real material),
        its routing triangle dashed over that, and a square handle on each
        corner. Tagged "pend", not "ov": "ov" means device metal, and the layer
        accounting counts it."""
        p = self._pending
        t = self._img_to_canvas

        def pts_of(poly):
            pts = []
            for vx, vy in poly:
                pts += list(t(float(vx), float(vy)))
            return pts

        out = p.get("outline")
        if out is not None and len(out) >= 3:
            self.canvas.create_polygon(
                pts_of(out), outline=self._layer("outline")["color"], fill="",
                width=2, tags="pend")
        tri = p["tri"]
        self.canvas.create_polygon(pts_of(tri), outline=self._MAGENTA, fill="",
                                   width=2, dash=(5, 3), tags="pend")
        for vx, vy in tri:
            px, py = t(float(vx), float(vy))
            self.canvas.create_rectangle(px - 4, py - 4, px + 4, py + 4,
                                         outline="#FFFFFF", fill=self._MAGENTA,
                                         width=1, tags="pend")

    # ------------------------------------------ route editing: ONE poly model
    #
    # Ported from the auto_pattern bench, where a poly is addressed by
    # ``(triangle id, elec_edit index)`` and redrawn through a matplotlib
    # artist. Here a poly is ``(device, category, index)`` and the canvas is
    # simply repainted; the geometry maths is identical. Categories are the
    # generator's own geometry lists, so an edit lands on the same arrays the
    # design and the GDS are built from.
    #
    # The drag handles and the right-click menu address that geometry through
    # ONE model, because two models over one array is precisely what broke:
    #
    #   * A RIBBON (a lead or a contact) is metal the generator laid down by
    #     OFFSETTING A CENTRELINE — `route.py` and `generate.py` build every one
    #     of them with `offset_polyline(centreline, half_widths)`. Its real
    #     degrees of freedom are that centreline and those half-widths, so a
    #     handle grabs a cross-section and `offset_polyline` REBUILDS the outline
    #     after every edit (which is also what keeps a tapered lead tapered:
    #     half_w is per-vertex). `_elec_recover_centre` is the one place that
    #     knows the 2N outline layout, and it exists to recover the model from a
    #     stored poly — nothing pairs vertices at drag time.
    #   * Anything else (etch / channel / exposure) has no centreline to recover,
    #     so it is a plain polygon and its handles are its own vertices.
    #
    # Until 2026-07-17 these were two systems with incompatible invariants. The
    # drag side inferred the pairing from indices (centre `ci` == the midpoint of
    # vertex `ci` and vertex `m-1-ci`) and skipped any poly whose vertex count
    # was odd; the menu side offered `np.insert` of ONE vertex into that same
    # array. So an insert made the count odd, which made every handle on that
    # ribbon VANISH — and a second insert brought them back, that being what an
    # even count again means — and it destroyed the pairing, so the next drag
    # moved two unrelated vertices together and the ribbon braided through
    # itself. Neither is reachable now: a ribbon has no bare-vertex edit to make,
    # and nothing infers a pairing.

    _EDIT_CATS = ("leads", "contacts", "channel", "etch", "exposure")

    # The categories whose polys are offset ribbons. The rest are plain polygons.
    _RIBBON_CATS = ("leads", "contacts")

    # What ONE poly of each category is called, for the status line. Not
    # `cat[:-1]`, which reads "a etc" for etch and "a channe" for channel.
    _CAT_NOUN = {"leads": "lead", "contacts": "contact", "channel": "channel",
                 "etch": "etch shape", "exposure": "exposure region"}

    def _noun(self, cat) -> str:
        return self._CAT_NOUN.get(cat, cat)

    def _pick_r(self, screen_px: float = 10.0) -> float:
        """A screen-pixel grab radius converted to image units at this zoom, so
        picking feels the same however far in you are."""
        return screen_px * (self._view[2] - self._view[0]) / self._canvas_size()[0]

    def _elec_polys(self):
        """Yield ``(dev, cat, idx, poly)`` for every editable poly. Yields the
        STORED array (not a copy) — callers mutate it in place. Emptied slots
        (a deleted line) and degenerate polys are skipped but keep their index."""
        for dev in self._devices:
            res = dev["res"]
            for cat in self._EDIT_CATS:
                for idx, poly in enumerate(getattr(res, cat, None) or []):
                    if poly is not None and len(poly) >= 3:
                        yield dev, cat, idx, poly

    def _seq_of(self, dev, cat):
        return getattr(dev["res"], cat, None)

    def _elec_vertex_at(self, ix, iy):
        """Nearest PLAIN-polygon vertex to the click -> (dev, cat, idx, vi).

        Ribbons are excluded: they are edited by cross-section, and a bare vertex
        on one has no side to belong to."""
        pick = self._pick_r()
        best = None
        bestd = pick
        for dev, cat, idx, poly in self._elec_plain_polys():
            for vi in range(len(poly)):
                d = math.hypot(float(poly[vi][0]) - ix, float(poly[vi][1]) - iy)
                if d < bestd:
                    bestd = d
                    best = (dev, cat, idx, vi)
        return best

    def _elec_edge_at(self, ix, iy):
        """Nearest PLAIN-polygon EDGE to the click -> (dev, cat, idx, seg_i, px,
        py), the click projected onto edge ``seg_i -> seg_i+1`` (closed: last
        wraps to first). That projected point is where a new vertex goes."""
        pick = self._pick_r()
        best = None
        bestd = pick
        for dev, cat, idx, poly in self._elec_plain_polys():
            n = len(poly)
            for si in range(n):
                ax, ay = float(poly[si][0]), float(poly[si][1])
                bx, by = float(poly[(si + 1) % n][0]), float(poly[(si + 1) % n][1])
                abx, aby = bx - ax, by - ay
                L2 = abx * abx + aby * aby
                if L2 < 1e-9:
                    continue
                t = max(0.0, min(1.0, ((ix - ax) * abx + (iy - ay) * aby) / L2))
                px, py = ax + t * abx, ay + t * aby
                d = math.hypot(ix - px, iy - py)
                if d < bestd:
                    bestd = d
                    best = (dev, cat, idx, si, px, py)
        return best

    def _elec_poly_at(self, ix, iy):
        """The editable poly UNDER the click -> (dev, cat, idx), choosing the
        SMALLEST-area match so a thin lead wins over the big etch channel it
        sits on."""
        best = None
        besta = None
        for dev, cat, idx, poly in self._elec_polys():
            if not _pt_in_poly((ix, iy), poly):
                continue
            a = _poly_area(poly)
            if besta is None or a < besta:
                besta = a
                best = (dev, cat, idx)
        return best

    # ------------------------------------------------------ the ribbon model

    @staticmethod
    def _is_ribbon(poly) -> bool:
        """Whether ``poly`` can be READ BACK as an offset outline: a left side
        and a right side (so an even count), and at least one cross-section at
        each end."""
        return poly is not None and len(poly) >= 4 and len(poly) % 2 == 0

    def _elec_recover_centre(self, poly):
        """Offset-outline poly (2N verts) -> (centres Nx2, half-widths N).

        ``offset_polyline`` emits ``vstack([left, right[::-1]])``, so vertex i
        and vertex 2N-1-i are the two sides of ONE cross-section and this inverts
        it exactly. It is the ONLY reader of that layout, and it runs against a
        STORED poly — the model it returns is what every edit works on."""
        np = self._mods["np"]
        poly = np.asarray(poly, float)
        m = len(poly)
        n = m // 2
        centres = np.array([0.5 * (poly[i] + poly[m - 1 - i]) for i in range(n)])
        half = np.array([0.5 * float(np.hypot(*(poly[i] - poly[m - 1 - i])))
                         for i in range(n)])
        return centres, half

    def _ribbon_of(self, cat, poly):
        """``(centres, half_widths)`` for a ribbon poly, else None.

        None means "edit this one vertex by vertex" — either it is not a ribbon
        category, or its vertex count is odd, which no ``offset_polyline`` output
        ever is. An odd lead can only be a poly some older build damaged, and
        there is no centreline to recover from it; it degrades to plain vertex
        editing rather than being silently mispaired (or, as it was, losing its
        handles altogether)."""
        if cat not in self._RIBBON_CATS or not self._is_ribbon(poly):
            return None
        return self._elec_recover_centre(poly)

    def _elec_ribbons(self):
        """``(dev, cat, idx, poly, centres, half)`` for every ribbon."""
        for dev, cat, idx, poly in self._elec_polys():
            model = self._ribbon_of(cat, poly)
            if model is not None:
                yield dev, cat, idx, poly, model[0], model[1]

    def _elec_plain_polys(self):
        """``(dev, cat, idx, poly)`` for every poly edited vertex-by-vertex."""
        for dev, cat, idx, poly in self._elec_polys():
            if self._ribbon_of(cat, poly) is None:
                yield dev, cat, idx, poly

    # --------------------------------------------- handles (drag) — one model

    def _edit_handles(self):
        """Every draggable handle -> ``(dev, cat, idx, kind, k, x, y)``.

        ``kind`` is "centre" (index ``k`` into a ribbon's centreline) or "vertex"
        (index ``k`` into a plain polygon). Every editable poly yields handles of
        exactly one kind, so a handle can never mean two things."""
        for dev, cat, idx, poly in self._elec_polys():
            model = self._ribbon_of(cat, poly)
            if model is None:
                for k, p in enumerate(poly):
                    yield dev, cat, idx, "vertex", k, float(p[0]), float(p[1])
            else:
                for k, c in enumerate(model[0]):
                    yield dev, cat, idx, "centre", k, float(c[0]), float(c[1])

    def _edit_hit(self, ix, iy):
        """Nearest draggable handle to (ix,iy) within ~14 screen px, or None."""
        best = None
        bestd = self._pick_r(14.0)
        for dev, cat, idx, kind, k, x, y in self._edit_handles():
            d = math.hypot(x - ix, y - iy)
            if d < bestd:
                bestd = d
                best = {"dev": dev, "cat": cat, "idx": idx, "kind": kind, "k": k}
        return best

    def _set_centre(self, dev, cat, idx, k, x, y) -> bool:
        """Move cross-section ``k`` of a ribbon to (x,y) and re-offset the wire.

        False (and the ribbon untouched) if the move degenerates the centreline —
        two cross-sections landing on top of each other, which offset_polyline
        refuses because there is no direction left to offset along."""
        np = self._mods["np"]
        off = self._mods["offset_polyline"]
        seq = self._seq_of(dev, cat)
        model = self._ribbon_of(cat, seq[idx])
        if model is None:
            return False
        centres, half = model
        centres[k] = (float(x), float(y))
        newp = off(centres, half)
        if newp is None:
            return False
        seq[idx] = np.asarray(newp, float)
        return True

    def _edit_move(self, hit, ix, iy):
        """Drag one handle to (ix,iy).

        A ribbon cross-section moves its CENTRE and the outline is rebuilt from
        the centreline, so the wire keeps its width, its sides stay sides, and
        the corner re-mitres. A plain vertex simply moves."""
        dev, cat, idx, k = hit["dev"], hit["cat"], hit["idx"], hit["k"]
        if hit["kind"] == "centre":
            if not self._set_centre(dev, cat, idx, k, ix, iy):
                return
        else:
            poly = self._seq_of(dev, cat)[idx]
            poly[k][0] = float(ix)
            poly[k][1] = float(iy)
        # Rebuild what is derived: _set_centre REPLACES the array, so res.polys
        # and the obstacle set no longer reference it. (This also repaints.)
        self._refresh_device(dev)

    def _draw_edit_handles(self):
        """The handles themselves — a gold dot on a wire's centreline, a smaller
        magenta one on a plain polygon's vertex. The colour is what tells the
        operator which edit the handle under the cursor is."""
        t = self._img_to_canvas
        for _dev, _cat, _idx, kind, _k, x, y in self._edit_handles():
            px, py = t(x, y)
            r = 3.0 if kind == "centre" else 2.5
            self.canvas.create_oval(
                px - r, py - r, px + r, py + r, outline="#FFFFFF",
                fill=(self._GOLD if kind == "centre" else self._MAGENTA),
                width=1, tags="ov")

    # ------------------------------------------------- cross-section pickers

    def _elec_center_at(self, ix, iy):
        """Nearest wire CROSS-SECTION to the click -> (dev, cat, idx, pi)."""
        pick = self._pick_r()
        best = None
        bestd = pick
        for dev, cat, idx, _poly, centres, _half in self._elec_ribbons():
            for pi, c in enumerate(centres):
                d = math.hypot(float(c[0]) - ix, float(c[1]) - iy)
                if d < bestd:
                    bestd = d
                    best = (dev, cat, idx, pi)
        return best

    def _elec_center_seg_at(self, ix, iy):
        """Nearest CENTRELINE segment to the click -> (dev, cat, idx, pi, px,
        py): the click projected between cross-sections ``pi`` and ``pi+1``.

        A click INSIDE the ribbon counts however far its centreline is: the
        operator is pointing at the wire, and on a widened lead the centre is
        further than a grab radius from the edge they clicked. Without that,
        right-clicking a fat lead offered nothing but "Delete this line"."""
        pick = self._pick_r()
        best = None
        bestd = None
        for dev, cat, idx, poly, centres, _half in self._elec_ribbons():
            inside = _pt_in_poly((ix, iy), poly)
            for pi in range(len(centres) - 1):
                ax, ay = float(centres[pi][0]), float(centres[pi][1])
                bx, by = float(centres[pi + 1][0]), float(centres[pi + 1][1])
                abx, aby = bx - ax, by - ay
                L2 = abx * abx + aby * aby
                if L2 < 1e-9:
                    continue
                t = max(0.0, min(1.0, ((ix - ax) * abx + (iy - ay) * aby) / L2))
                px, py = ax + t * abx, ay + t * aby
                d = math.hypot(ix - px, iy - py)
                if d >= pick and not inside:
                    continue
                if bestd is None or d < bestd:
                    bestd = d
                    best = (dev, cat, idx, pi, px, py)
        return best

    # -------------------------------------------------------------- the edits

    def _refuse_bare_vertex(self, cat, poly) -> bool:
        """True (having said so) if ``poly`` is a ribbon, whose vertices are not
        the operator's to edit one at a time.

        The menu already offers the cross-section ops instead, so this is the
        backstop, not the gate: inserting a bare vertex is what used to split an
        offset outline's two sides apart, and no path may do it again."""
        if self._ribbon_of(cat, poly) is None:
            return False
        self._set_status(
            f"A {self._noun(cat)} is shaped by its cross-sections — use "
            "'Add/Remove cross-section'", T.AMBER)
        return True

    def _elec_insert_vertex(self, dev, cat, idx, seg_i, x, y):
        np = self._mods["np"]
        seq = self._seq_of(dev, cat)
        if self._refuse_bare_vertex(cat, seq[idx]):
            return
        seq[idx] = np.insert(np.asarray(seq[idx], float), seg_i + 1, [x, y],
                             axis=0)
        self._refresh_device(dev)
        self._set_status(f"Added a vertex to a {self._noun(cat)}", T.GREEN)

    def _elec_remove_vertex(self, dev, cat, idx, vi):
        np = self._mods["np"]
        seq = self._seq_of(dev, cat)
        if self._refuse_bare_vertex(cat, seq[idx]):
            return
        arr = np.asarray(seq[idx], float)
        if len(arr) <= 3:
            self._set_status("Cannot remove: a poly needs >=3 vertices — use "
                             "Delete this line", T.AMBER)
            return
        seq[idx] = np.delete(arr, vi, axis=0)
        self._refresh_device(dev)
        self._set_status(f"Removed a vertex from a {self._noun(cat)}", T.GREEN)

    def _elec_delete_poly(self, dev, cat, idx):
        """Drop one poly (e.g. a stray etch shape). The slot is EMPTIED rather
        than removed so the remaining indices stay valid; everything downstream
        skips empty polys."""
        np = self._mods["np"]
        seq = self._seq_of(dev, cat)
        seq[idx] = np.empty((0, 2), float)
        self._refresh_device(dev)
        self._set_status(f"Deleted a {self._noun(cat)}", T.GREEN)

    def _elec_insert_center(self, dev, cat, idx, pi, x, y):
        """Add a cross-section at the click, re-offsetting the wire so it keeps
        its (interpolated) width there."""
        np = self._mods["np"]
        off = self._mods["offset_polyline"]
        seq = self._seq_of(dev, cat)
        model = self._ribbon_of(cat, seq[idx])
        if model is None:
            return
        centres, half = model
        a = centres[pi]
        b = centres[pi + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = max(0.0, min(1.0, float((np.array([x, y], float) - a) @ ab) / L2)) \
            if L2 > 1e-9 else 0.5
        centres = np.insert(centres, pi + 1, [x, y], axis=0)
        half = np.insert(half, pi + 1, half[pi] + t * (half[pi + 1] - half[pi]))
        newp = off(centres, half)
        if newp is None:
            self._set_status("Could not rebuild the wire there", T.AMBER)
            return
        seq[idx] = np.asarray(newp, float)
        self._refresh_device(dev)
        self._set_status(f"Added a cross-section to a {self._noun(cat)}", T.GREEN)

    def _elec_remove_center(self, dev, cat, idx, pi):
        np = self._mods["np"]
        off = self._mods["offset_polyline"]
        seq = self._seq_of(dev, cat)
        model = self._ribbon_of(cat, seq[idx])
        if model is None:
            return
        centres, half = model
        if len(centres) <= 2:
            self._set_status("Cannot remove: a wire needs >=2 cross-sections",
                             T.AMBER)
            return
        centres = np.delete(centres, pi, axis=0)
        half = np.delete(half, pi)
        newp = off(centres, half)
        if newp is None:
            self._set_status("Could not rebuild the wire there", T.AMBER)
            return
        seq[idx] = np.asarray(newp, float)
        self._refresh_device(dev)
        self._set_status(f"Removed a cross-section from a {self._noun(cat)}",
                         T.GREEN)

    # ---------------------------------------------------------- context menu

    def _elec_context_actions(self, ix, iy):
        """Right-click actions for whatever is under (ix,iy) -> [(label, fn)].

        WHICH actions appear is how the menu says what kind of poly this is: a
        ribbon offers its cross-sections, a plain polygon its vertices, and the
        two sets never both appear. Offering both on a ribbon — as this menu did
        until 2026-07-17 — is what let an insert tear its outline in half."""
        acts = []
        c = self._elec_center_at(ix, iy)
        if c is not None:
            acts.append(("Remove cross-section",
                         lambda a=c: self._elec_remove_center(*a)))
        s = self._elec_center_seg_at(ix, iy)
        if s is not None:
            acts.append(("Add cross-section here",
                         lambda a=s: self._elec_insert_center(*a)))
        v = self._elec_vertex_at(ix, iy)
        if v is not None:
            acts.append(("Remove this vertex",
                         lambda a=v: self._elec_remove_vertex(*a)))
        e = self._elec_edge_at(ix, iy)
        if e is not None:
            acts.append(("Add vertex here",
                         lambda a=e: self._elec_insert_vertex(*a)))
        p = self._elec_poly_at(ix, iy)
        if p is not None:
            acts.append(("Delete this line",
                         lambda a=p: self._elec_delete_poly(*a)))
        return acts

    def _show_elec_menu(self, event):
        """Pop the route context menu. No-op when the cursor is not on a route,
        so right-click stays free elsewhere."""
        if self._img is None or not self._devices:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        acts = self._elec_context_actions(ix, iy)
        if not acts:
            return
        menu = tk.Menu(self.app.root, tearoff=0)
        for label, fn in acts:
            menu.add_command(label=label, command=fn)
        try:
            menu.tk_popup(int(event.x_root), int(event.y_root))
        finally:
            menu.grab_release()

    def _compute_rich(self, img, ix, iy, pattern, method, P,
                      obstacles=None, device_pads=None, force=False, tri=None,
                      outline=None):
        """Route one of the rich generator patterns (fet2/fetn/fet3/hall/hallbar)
        at the click, avoiding ``obstacles`` (other devices' metal) and not
        sharing >1 pad with any ``device_pads`` device. ``force=True`` ignores
        the routing restrictions (overlap / parallel-share / not-enough-outward)
        and returns a best-effort set for manual correction. ``tri`` is a target
        the operator settled on — drawn, or fitted by step 1 and possibly
        corrected — which REPLACES the detector; ``outline`` is the boundary
        already traced for it, carried through so a two-step device keeps showing
        its real material. Returns an AutodrawResult-shaped namespace (adding
        ``channel``/``etch``/``contacts``/``leads``/``detected``) so overlays, the
        run strip, and cross-set avoidance can consume it. Runs on a compute
        thread."""
        np = self._mods["np"]
        io = self._mods["io"]
        gen = self._mods["gen"]
        img_u8, img_d = io.read_gray(img)
        src = gen._ArraySource(img_u8)
        H, W = img_d.shape[:2]
        # Pads stay FRAME-WIDE by design (detect-once, reuse: generate_electrode_polys
        # filters them to a radius around the flake). But go through
        # detect_pads_in_region, NOT the raw detect_contact_pads: the raw one gates on
        # min_area = min_area_frac * rows * cols, which BALLOONS with the box handed to
        # it -- on a full-res 11377x11377 map that is 0.004 * 129 MP = ~518k px, while a
        # real ~150 um pad is only ~100k px, so EVERY pad was dropped and every route
        # failed with "no contact pads". detect_pads_in_region renormalises the floor to
        # an absolute ~1400px-window reference, so the same physical pad detects at any
        # box size (and it drops pads clipped by the frame edge, which are unroutable).
        #
        # "detect-once, reuse" was only ever true of the legacy path: this one
        # re-detected every click, and on a 129 MP map that is ~5.0 s of the
        # ~5.05 s a click costs -- 99% of it, with the router itself at ~0.00 s.
        # Cache per (frame, pad_thresh): the frame is what the pads are IN, and
        # pad_thresh is what "a pad" MEANS, so either changing invalidates. Keyed
        # by id() + shape rather than hashing 129 MP of pixels, which would cost
        # more than the detection it saves; the frame reset drops the cache
        # outright, so a recycled id() cannot alias a stale frame's pads.
        # Key on `img` (== self._img, stable while the frame is loaded), NOT on
        # img_u8: read_gray builds a fresh array every call, so keying on that
        # would miss every time and the cache would be dead code.
        key = (id(img), getattr(img, "shape", None),
               round(float(P["pad_thresh"]), 6))
        cached = self._pads_cache
        if cached is not None and cached[0] == key:
            pads = cached[1]
        else:
            pads = gen.detect_pads_in_region(src, 0, W, 0, H,
                                             pad_thresh=P["pad_thresh"])
            self._pads_cache = (key, pads)
        v, outline, label, conf = self._fit_target(img_u8, img_d, ix, iy, method,
                                                   tri=tri, outline=outline)
        if v is None:
            return SimpleNamespace(
                ok=False, pads=pads, triangle=None, outline=outline, polys=[], channel=[],
                etch=[], contacts=[], leads=[], detected=[],
                label=label, conf=conf, msg=self._no_target_msg(method))
        d = gen.generate_electrode_polys(
            src, v, pattern=pattern, pads=pads,
            obstacles=obstacles, device_pads=device_pads, force=force,
            pad_thresh=P["pad_thresh"], overhang_px=P["overhang_px"],
            wire_px=P["wire_px"], gap_px=P["gap_px"], wide_mult=P["wide_mult"],
            timeout_s=P["timeout_s"], n_terminals=P["n_terminals"],
            rot_deg=P["rot_deg"], etch_bridges=P["etch_bridges"],
            avoid_particles=P["avoid_particles"], hall_pairs=P["hall_pairs"],
            channel_w=P["channel_w"], hall_spacing=P["hall_spacing"],
            shape_params=P["shape_params"], etch_around=P["etch_around"],
            etch_margin_px=P["etch_margin_px"],
            etch_keep_metal=P["etch_keep_metal"],
            virtual_pads=P["virtual_pads"],
            force_virtual_pads=P["force_virtual_pads"],
            virtual_pad_px=P["virtual_pad_px"],
            virtual_pad_dist_px=P["virtual_pad_dist_px"],
            # The traced material boundary, so an etched shape is REFUSED rather
            # than cut over bare substrate when the proxy triangle overshoots an
            # irregular flake (task A). None on the plain triangle path.
            outline=(np.asarray(outline, float)
                     if outline is not None and len(outline) >= 3 else None))
        # Normalise every ribbon to a float64 array ONCE, here. Everything
        # downstream (res.polys, obstacles) then references these same array
        # objects, so an in-place vertex drag shows up in the design without a
        # rebuild. Empty/short polys are kept in place rather than filtered:
        # the right-click "Delete this line" empties a slot, and the geometry
        # indices have to stay stable for that. `_rebuild_polys` skips them.
        contacts = [np.asarray(p, float) for p in (d.get("contacts") or [])]
        leads = [np.asarray(p, float) for p in (d.get("leads") or [])]
        res = SimpleNamespace(
            ok=bool(leads), pads=pads, triangle=np.asarray(v, float),
            outline=outline, polys=[],
            channel=[np.asarray(p, float) for p in (d.get("channel") or [])],
            etch=[np.asarray(p, float) for p in (d.get("etch") or [])],
            # the region to REMOVE (etched shapes, and etch_around); the mask is
            # exposure MINUS channel
            exposure=[np.asarray(p, float) for p in (d.get("exposure") or [])],
            contacts=contacts, leads=leads,
            # generated pad rects [x,y,w,h]: metal, but not editable ribbons
            padrects=[tuple(float(t) for t in r) for r in (d.get("pads") or [])],
            detected=list(d.get("detected") or []),
            label=label, conf=conf,
            msg=d.get("msg") or ("" if leads else
                                 f"{pattern}: could not route leads"))
        self._rebuild_polys(res)
        return res

    def _hold_target(self, res, dev):
        """Keep this device's triangle as the live target, so its corners stay
        draggable and Generate re-routes THIS device instead of stacking a
        second one on the flake."""
        tri = getattr(res, "triangle", None)
        if tri is None:
            self._pending = None
            return
        np = self._mods["np"]
        click = self._last_click
        if click is None:               # routed without a recorded click (or a
            c = np.asarray(tri, float).mean(0)      # project reload) -> centroid
            click = (float(c[0]), float(c[1]))
        self._pending = {"tri": tri, "outline": getattr(res, "outline", None),
                         "click": click, "label": getattr(res, "label", None),
                         "conf": getattr(res, "conf", 0.0), "dev": dev,
                         "drawn": bool(self._route_meta.get("drawn")),
                         "moved": False}

    def _on_routed(self, res):
        """A route finished: if it succeeded, ADD it to the device set (keeping
        all previous devices); redraw every device."""
        self._result = res
        self._pads = res.pads          # cache pads for subsequent clicks
        if res.ok:
            if getattr(res, "contacts", None) is not None and \
                    (res.contacts or res.leads or getattr(res, "detected", None)):
                padc = [(float(x) + float(w) / 2.0, float(y) + float(h) / 2.0)
                        for (x, y, w, h) in (res.detected or [])]
            else:                           # 3-term T (AutodrawResult)
                padc = []
            # Remember HOW this device was made, so a saved project can be
            # reloaded (and a later outcome judged) with its real settings
            # rather than whatever the panel happens to show at save time.
            dev = {"res": res, "obst": [], "padc": padc, "edited": False,
                   "eparams": dict(self._route_meta.get("eparams") or {}),
                   "epattern": self._route_meta.get("epattern"),
                   "forced": bool(self._route_meta.get("forced")),
                   "drawn": bool(self._route_meta.get("drawn"))}
            self._rebuild_obst(dev)
            self._devices.append(dev)
            self._design_polys_px = self._all_design_polys()
            self._route_failed = False
            # The target stays live, now bound to the device it made: its corners
            # keep their handles, so a shape can be corrected and re-generated
            # (replacing this device) without re-picking the flake.
            self._hold_target(res, dev)
            self._update_gate()
            self._record_feedback(
                "force" if self._route_meta.get("forced") else "accept", dev)
            self._repaint()
            self._reset_runstrip()
            n = len(self._devices)
            self._set_status(f"Routed — {n} device(s)", T.GREEN)
            self._enable_step("load")
            self._run_note.configure(
                text=f"{n} device(s) placed. Click more flakes to add, click a "
                     "placed flake to remove, or Load Design.", foreground=T.MUTED)
            # smart-select also says WHAT it thinks it grabbed — worth showing,
            # since a "particle" or "pad" hit means the click missed the flake.
            lbl = getattr(res, "label", None)
            if lbl:
                self._set_status(
                    f"Routed {lbl} ({getattr(res, 'conf', 0.0):.0%}) — "
                    f"{n} device(s)",
                    T.GREEN if lbl in ("triangle", "flake_other") else T.AMBER)
        else:
            self._repaint()                # keep placed devices; just redraw
            self._set_status(res.msg or "No electrode set", T.AMBER)
            # A failure is what makes Force meaningful, so this is where it
            # becomes available — and the panel note now says so too, next to
            # the button, rather than only here in the run strip.
            self._route_failed = True
            self._update_gate()
            self._run_note.configure(
                text=(res.msg or "Route failed") + "  —  press Force to ignore "
                "restrictions, then Edit routes to drag vertices.",
                foreground=T.AMBER)
        # Route all: hand over to the next queued candidate. Deferred via `after`
        # so this device's repaint lands first, and driven from BOTH branches —
        # one flake that cannot be routed must not strand the rest of the batch.
        if self._route_queue:
            self._set_status(f"Routing found targets — "
                             f"{len(self._route_queue)} left", T.AMBER)
            self.after(10, self._route_next)
        elif self._routing_all:
            self._routing_all = False
            n = len(self._devices)
            failed = self._routed_all_n - n
            self._set_status(
                f"Route all finished — {n} device(s)"
                + (f", {failed} could not be routed" if failed > 0 else ""),
                T.GREEN if failed <= 0 else T.AMBER)

    def _draw_overlays(self, res):
        """Draw one device, layer by layer. Everything on the canvas belongs to
        a layer, so a hidden layer simply isn't drawn and a recoloured one takes
        effect on the next repaint."""
        t = self._img_to_canvas

        def poly_pts(poly):
            pts = []
            for vx, vy in poly:
                cx, cy = t(vx, vy)
                pts += [cx, cy]
            return pts

        def draw_poly(poly, colour, *, fill=False, width=1, dash=None):
            if poly is None or len(poly) < 3:
                return
            self.canvas.create_polygon(
                poly_pts(poly), outline=colour,
                fill=(colour if fill else ""),
                stipple=("gray50" if fill else ""), width=width,
                dash=dash, tags="ov")

        # The legacy 3-term AutodrawResult has no ribbon lists — all of its
        # metal is in `polys`. Draw that under Leads so it is not invisible.
        legacy = getattr(res, "contacts", None) is None

        for lay in self._layers:
            if not lay["visible"]:
                continue
            col = lay["color"]
            for cat in lay["cats"]:
                if cat == "triangle":               # the routing proxy
                    draw_poly(getattr(res, "triangle", None), col, width=2)
                elif cat == "outline":              # the real material boundary
                    draw_poly(getattr(res, "outline", None), col, width=2)
                elif cat == "pads":                 # detected substrate pads
                    for pad in (getattr(res, "pads", None) or []):
                        x, y, w, h = [float(v) for v in pad.bbox]
                        x0, y0 = t(x, y)
                        x1, y1 = t(x + w, y + h)
                        self.canvas.create_rectangle(
                            x0, y0, x1, y1, outline=col, dash=(4, 3),
                            width=1, tags="ov")
                elif cat == "padrects":             # generated pad metal
                    for rect in (getattr(res, "padrects", None) or []):
                        draw_poly(self._pad_rect_poly(rect), col, fill=True)
                elif cat == "channel":              # etch-protect keep region
                    for poly in (getattr(res, "channel", None) or []):
                        draw_poly(poly, col, width=1, dash=(2, 2))
                else:                       # contacts / leads / etch / exposure
                    seq = getattr(res, cat, None)
                    if legacy and cat == "leads":
                        seq = res.polys
                    # etch/exposure are REGIONS, not metal: outline them so the
                    # frame underneath stays readable
                    region = cat in ("etch", "exposure")
                    for poly in (seq or []):
                        draw_poly(poly, col, fill=not region,
                                  dash=((2, 2) if region else None))

    # --------------------------------------------------------- run strip

    def _reset_runstrip(self):
        for key in ("load", "focus", "slice", "expose"):
            self._steps[key].state(["disabled"])
        if self._devices:
            self._enable_step("load")

    def _clear_devices(self):
        if not self._confirm_discard_edits("Clear all"):
            return
        self._devices = []
        self._result = None
        self._design_polys_px = None
        self._pending = None            # its device is gone; so is the target
        self._tdrag = None
        self._repaint()
        self._reset_runstrip()
        self._update_gate()
        self._set_status("Cleared all devices", T.INK_SECONDARY)

    def _enable_step(self, key: str):
        self._steps[key].state(["!disabled"])

    def _do_load(self):
        if not self._design_polys_px:
            return
        upp = self._upp.get_float(self._um_per_px)
        if not upp or upp <= 0:
            self.bridge.log("Set a valid µm/px scale before loading", "warn")
            self._upp_prov.configure(text="required", foreground=T.RED)
            return
        ad = self._mods["ad"]
        np = self._mods["np"]
        polys = self._design_polys_px
        shape = self._img.shape[:2]

        def build():
            import tempfile
            polys_um = ad.pixels_to_microns(polys, shape, float(upp),
                                            origin="center")
            # mirror autodraw.load_design_from_polys: the min corner the
            # loader will subtract to normalise the design to (0,0).
            all_pts = np.vstack([np.asarray(p, dtype=float)
                                 for p in polys_um])
            applied = (float(all_pts[:, 0].min()), float(all_pts[:, 1].min()))
            fd, path = tempfile.mkstemp(suffix=".gds")
            os.close(fd)
            ad.write_gds(polys_um, path)
            return path, applied

        self._set_status("Building GDS…", T.AMBER)
        self.bridge.run_compute(
            build, on_done=self._built,
            on_error=lambda m: self.bridge.log(m, "error"))

    def _built(self, result):
        path, applied = result
        self.bridge.call(
            "load_design", path,
            on_result=lambda info: self._loaded(info, applied),
            on_error=lambda m: self.bridge.log(m, "error"))

    def _loaded(self, info, applied):
        bbox = info.get("bbox", [])
        if bbox:
            self.bridge.log(
                f"Design loaded — bbox {bbox[1] - bbox[0]:.1f} × "
                f"{bbox[3] - bbox[2]:.1f} µm")
        if self._grab_pos is None:
            self.bridge.log(
                "Design NOT pinned to a grabbed field — no grab position "
                "known, exposing at absolute design coordinates", "warn")
            self._enable_step("focus")
            self._run_note.configure(text="Design loaded. Focus next.",
                                     foreground=T.MUTED)
            return
        self._pin_design(applied)

    def _pin_design(self, applied):
        """Translate the just-loaded design onto the stage position where
        the frame was grabbed (replicates autodraw.place_design_at)."""
        self.bridge.call(
            "get_placement_info", log_call=False,
            on_result=lambda info: self._translate_design(applied, info),
            on_error=lambda m: self._translate_design(applied, None))

    def _translate_design(self, applied, placement):
        if placement is None:
            self.bridge.log(
                "get_placement_info not supported by this server — "
                "assuming zero alignOffset/waferDatum", "warn")
            align = (0.0, 0.0)
            datum = (0.0, 0.0)
        else:
            # NaN maps to null over JSON; either poisons the translation.
            align = _finite_pair(placement.get("alignOffset"))
            datum = _finite_pair(placement.get("waferDatum"))
            if align is None or datum is None:
                self.bridge.log(
                    "getPlacementInfo returned a non-finite offset — "
                    "assuming zero alignOffset/waferDatum", "warn")
            align = align or (0.0, 0.0)
            datum = datum or (0.0, 0.0)
        gp = self._grab_pos
        tx = applied[0] + gp["x"] - (align[0] + datum[0])
        ty = applied[1] + gp["y"] - (align[1] + datum[1])
        self.bridge.call("translate_design", tx, ty,
                         on_result=self._design_pinned,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _design_pinned(self, _res):
        self._enable_step("focus")
        self._run_note.configure(
            text="Design loaded and pinned to the imaged field. Focus next.",
            foreground=T.MUTED)

    def _do_focus(self):
        self.bridge.start_op(
            "focus_to", "expose", label="Focusing", context="motion",
            on_done=self._focused,
            on_error=lambda m: self.bridge.log(m, "error"))

    def _focused(self, r):
        if r.get("success"):
            self._enable_step("slice")
            self._run_note.configure(text="Focused. Slice next.",
                                     foreground=T.MUTED)
        else:
            self.bridge.log("Focus did not succeed", "warn")

    def _do_slice(self):
        self.bridge.start_op(
            "slice", label="Slicing design", on_done=self._sliced,
            on_error=lambda m: self.bridge.log(m, "error"))

    def _sliced(self, r):
        # a slice failure comes back as sliced:false, NOT an error — check it
        if not r.get("sliced"):
            self.bridge.log("Slice failed (sliced:false) — check the design",
                            "error")
            self._run_note.configure(text="Slice failed — re-check design.",
                                     foreground=T.RED)
            return
        self._enable_step("expose")
        self._run_note.configure(text="Sliced. Ready to expose.",
                                 foreground=T.MUTED)

    def _do_expose(self):
        # gated + branded confirm with door + dose
        self.bridge.call("get_expose_parameters", log_call=False,
                         on_result=self._confirm_expose,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _confirm_expose(self, params):
        st = self.bridge.last_state or {}
        door = st.get("door", "unknown")
        detail = [f"door        {door}",
                  f"dose        {params.get('dose', '?')}",
                  f"power       {params.get('power', '?')}",
                  f"duration    {params.get('durationMs', '?')} ms"]
        if self._grab_pos is not None:
            msg = ("Expose the routed electrodes onto the imaged field? "
                   "This fires the UV laser.")
        else:
            msg = ("Expose the routed electrodes? Design was NOT pinned to "
                   "a grabbed field - it exposes at its absolute design "
                   "coordinates. This fires the UV laser.")
        if not W.confirm(
                self.app.root, "Expose Routed Design", msg,
                detail_lines=detail, ok_text="Expose", danger=True):
            return
        self.bridge.start_op(
            "expose", label="Exposing", context="emission",
            on_done=lambda r: self.bridge.log(
                "Exposure complete" if r.get("exposed") else
                "Exposure stopped"),
            on_error=lambda m: self.bridge.log(m, "error"))

    # ---- screenshot affordance: grab a sim frame + route at its centre ----
    def screenshot_prime(self):
        if self._mods is None:
            return
        self._grab_camera()

        def try_route(_=None):
            if self._img is not None:
                h, w = self._img.shape[:2]
                self._route(w / 2.0, h / 2.0)
            else:
                self.after(200, try_route)
        self.after(500, try_route)
