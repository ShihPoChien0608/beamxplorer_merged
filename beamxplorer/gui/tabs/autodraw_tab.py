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
        from beamxplorer.electrodes import pipeline, pads
        from beamxplorer.electrodes import generate as gen
        from beamxplorer.electrodes import _imageops as io
        from beamxplorer.electrodes import (detect_contact_pads, pick_triangle,
                                            pick_triangle_by_click_v2)
        from beamxplorer.electrodes import recognizer
    except Exception:
        return None
    mods = {"np": np, "Image": Image, "ad": ad,
            "pipeline": pipeline, "pads": pads, "gen": gen, "io": io,
            "detect_contact_pads": detect_contact_pads,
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


# Canvas fits the frame into this width; taller frames scale to fit height too.
_VIEW_W = 520
_VIEW_H = 380


class AutoDrawTab(Tab):
    # Electrode patterns offered in the workbench: label -> engine code. The
    # first five are the rich generator (generate_electrode_polys); "3term" is
    # the classic 2-parallel + 1-perpendicular T via pipeline.autodraw_electrodes.
    _PATTERNS = [
        ("2-term FET", "fet2"),
        ("N-term FET", "fetn"),
        ("3-term FET", "fet3"),
        ("Hall bar", "hall"),
        ("Hall bar + etch", "hallbar"),
        ("3-term T (classic)", "3term"),
    ]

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
        self._edrag = None          # active vertex-drag {poly, ci, m}
        self._route_forced = False  # was the in-flight route a Force route?
        self._pads = None
        self._last_click = None
        self._result = None         # the most-recently routed device (for status)
        self._devices = []          # ALL routed devices: {res, obst, padc}
        self._design_polys_px = None
        self._um_per_px = None
        self._mosaic = None         # MosaicMap from the last scan (px<->stage)

        left = ttk.Frame(self, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(self, style="TFrame")
        right.pack(side="left", fill="y", padx=(T.PAD_L, 0))

        self._build_canvas(left)
        self._build_source(left)
        self._build_scan(left)
        self._build_params(right)
        self._build_runstrip(right)

        # Seed the param fields from this operator's saved defaults
        # (BUILTIN <- shared admin defaults <- this user's prefs).
        try:
            self._prefs_to_fields(prefs.effective_params())
        except Exception:
            pass

    def _build_canvas(self, parent):
        sec = W.Section(parent, "Workbench",
                        "Click a flake to route · drag to pan · wheel to zoom")
        sec.pack(fill="both", expand=True)
        self._status_chip = sec.add_chip("status", "No image", T.MUTED)
        wrap = tk.Frame(sec.body, bg=T.GRAPHITE, width=_VIEW_W, height=_VIEW_H)
        wrap.pack(fill="both", expand=True)   # grow the viewer with the window
        wrap.pack_propagate(False)
        self.canvas = tk.Canvas(wrap, bg=T.GRAPHITE, highlightthickness=0,
                                bd=0, width=_VIEW_W, height=_VIEW_H)
        self.canvas.pack(fill="both", expand=True)
        self._hint = self.canvas.create_text(
            10, 10, anchor="nw", fill=T.ON_DARK_MUTED,
            font=T.font("mono", T.FS_SM),
            text="Grab from camera or open an image, then click a flake.\n"
                 "Drag / WASD / arrows to pan · wheel to zoom · F to fit.")
        c = self.canvas
        # left button = click-to-route OR drag-pan (disambiguated by movement);
        # middle button = always pan; wheel = zoom on cursor; WASD/arrows = pan.
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_motion)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<ButtonPress-2>", self._on_press_mid)
        c.bind("<B2-Motion>", self._on_motion)
        c.bind("<ButtonRelease-2>", self._on_release)
        c.bind("<MouseWheel>", self._on_wheel)
        c.configure(takefocus=True)
        c.bind("<Enter>", lambda e: c.focus_set())
        for seq, (a, b) in {"a": (-0.2, 0), "Left": (-0.2, 0),
                            "d": (0.2, 0), "Right": (0.2, 0),
                            "w": (0, -0.2), "Up": (0, -0.2),
                            "s": (0, 0.2), "Down": (0, 0.2)}.items():
            key = f"<Key-{seq}>" if len(seq) == 1 else f"<{seq}>"
            c.bind(key, lambda e, x=a, y=b: self._pan_key(x, y))
        c.bind("<Key-f>", lambda e: (self._fit_view(), self._repaint()))
        c.bind("<Configure>", lambda e: self._img is not None and self._repaint())

    def _build_source(self, parent):
        sec = W.Section(parent, "Frame Source")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        row = ttk.Frame(sec.body, style="Card.TFrame")
        row.pack(fill="x")
        self._grab_btn = ttk.Button(row, text="Grab From Camera",
                                    style="Accent.TButton",
                                    command=self._grab_camera)
        self._grab_btn.pack(side="left")
        self._open_btn = ttk.Button(row, text="Open Image…", style="TButton",
                                    command=self._open_image)
        self._open_btn.pack(side="left", padx=(T.PAD, 0))
        scalewrap = ttk.Frame(sec.body, style="Card.TFrame")
        scalewrap.pack(fill="x", pady=(T.PAD, 0))
        self._upp = W.LabeledField(scalewrap, "Scale", unit="µm/px", width=10,
                                   initial="0.5076")
        self._upp.pack(side="left")
        self._upp_prov = ttk.Label(scalewrap, text="default (1.97 px/µm)",
                                   style="Muted.TLabel")
        self._upp_prov.pack(side="left", padx=(T.PAD, 0))

    def _build_scan(self, parent):
        sec = W.Section(parent, "Scan & Stitch",
                        "Move the stage over a grid, stitch a mosaic to route on")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._grid = W.LabeledField(sec.body, "Grid (cols×rows)", unit="",
                                    width=8, initial="2x2")
        self._grid.pack(fill="x")
        self._overlap = W.LabeledField(sec.body, "Overlap", unit="%",
                                       width=8, initial="30")
        self._overlap.pack(fill="x")
        brow = ttk.Frame(sec.body, style="Card.TFrame")
        brow.pack(fill="x", pady=(T.PAD_S, 0))
        self._scan_btn = ttk.Button(brow, text="Scan Chip", style="Accent.TButton",
                                    command=self._do_scan)
        self._scan_btn.pack(side="left")
        self._scan_note = ttk.Label(
            sec.body, text="Connect to the rig, then scan. Moves the stage only "
            "— no laser.", style="Muted.TLabel", wraplength=240, justify="left")
        self._scan_note.pack(anchor="w", pady=(T.PAD_S, 0))

    # ----------------------------------------------------------- scan / stitch

    def _do_scan(self):
        ar = self._mods.get("autorun")
        if ar is None:
            self.bridge.log("Scan needs beamxplorer.autorun (autodraw extras)",
                            "warn")
            return
        if not self.bridge.connected or self.bridge.bx is None:
            self._scan_note.configure(
                text="Not connected — connect to the rig (or --sim) first.",
                foreground=T.AMBER)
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
            self._scan_note.configure(text="Bad grid/overlap.", foreground=T.RED)
            return
        upp = self._upp.get_float(self._um_per_px)
        if not upp or upp <= 0:
            self._scan_note.configure(text="Set a valid µm/px scale first.",
                                      foreground=T.AMBER)
            return
        np = self._mods["np"]
        bx = self.bridge.bx
        # Camera-pixel → stage-micron map. Without a full calibration we use a
        # rotation-free diagonal from the µm/px scale (stage y up, image y down).
        M = np.array([[upp, 0.0, 0.0], [0.0, -upp, 0.0]], float)

        self._scan_btn.state(["disabled"])
        self._grab_btn.state(["disabled"])
        self._open_btn.state(["disabled"])
        self._set_status(f"Scanning {nx}×{ny}…", T.AMBER)
        self._scan_note.configure(
            text=f"Scanning {nx}×{ny} (overlap {overlap:.0%})…", foreground=T.MUTED)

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
            upp = float(abs(mosaic.M_lin[0, 0])) or float(mosaic.um_per_px)
            self._um_per_px = upp
            self._upp.set(f"{upp:g}")
            self._upp_prov.configure(text="from scan", foreground=T.GREEN)
        except Exception as e:             # pragma: no cover - defensive
            self._grab_pos = None
            self.bridge.log(f"scan pin unavailable ({e}) — design not pinned",
                            "warn")
        self._set_status(f"Mosaic {w}×{h} — click a flake", T.GREEN)
        self._scan_note.configure(
            text=f"Stitched {w}×{h} mosaic. Click flakes to route (in-situ pinned).",
            foreground=T.MUTED)
        self._scan_done_ui()

    def _scan_failed(self, msg):
        self._set_status("Scan failed", T.RED)
        self._scan_note.configure(text=f"Scan failed: {msg}", foreground=T.RED)
        self.bridge.log(f"Scan failed: {msg}", "error")
        self._scan_done_ui()

    def _scan_done_ui(self):
        self._scan_btn.state(["!disabled"])
        self._grab_btn.state(["!disabled"])
        self._open_btn.state(["!disabled"])

    # Which patterns each parameter applies to (others are hidden). Codes:
    # fet2 / fetn / fet3 / hall / hallbar / 3term.
    _RICH = ("fet2", "fetn", "fet3", "hall", "hallbar")
    _ALL = _RICH + ("3term",)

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
        self._pattern_label = tk.StringVar(value=self._PATTERNS[0][0])
        combo = ttk.Combobox(prow, textvariable=self._pattern_label, width=17,
                             state="readonly",
                             values=[lbl for lbl, _ in self._PATTERNS])
        combo.grid(row=0, column=1, sticky="w")
        combo.bind("<<ComboboxSelected>>", self._on_pattern_change)

        # Every parameter field (created unpacked); visibility is per-pattern.
        RICH, ALL = self._RICH, self._ALL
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
        # (field, patterns it applies to) — packed in this order when visible.
        self._param_rows = [
            (self._wire, ALL), (self._gap, ALL),
            (self._overhang, RICH), (self._widen, RICH),
            (self._nterm, ("fetn",)),
            (self._hallpairs, ("hallbar",)),
            (self._chanw, ("fet2", "fetn")),
            (self._hallspace, ("hallbar",)),
            (self._rot, ("fet2", "fetn")),
            (self._padthresh, RICH), (self._timeout, RICH),
            (self._etch, ("fet2", "fetn")),
            (self._avoid, RICH),
        ]

        # Method + Generate live at the bottom; params pack in front of them.
        self._method_row = ttk.Frame(body, style="Card.TFrame")
        self._method_row.pack(fill="x", pady=(T.PAD_S, 0))
        self._method_row.columnconfigure(0, minsize=110)
        ttk.Label(self._method_row, text="Method", style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        # v2 = robust classical (default); v1 = simple classical; opencv = the
        # cv2.grabCut mask segmenter (best for irregular flakes; needs the [dl]
        # extra's opencv-python, else it falls back to v2).
        self._method = tk.StringVar(value="v2")
        ttk.Combobox(self._method_row, textvariable=self._method, width=8,
                     state="readonly", values=("v2", "v1", "opencv")
                     ).grid(row=0, column=1, sticky="w")
        brow = ttk.Frame(body, style="Card.TFrame")
        brow.pack(anchor="w", pady=(T.PAD, 0))
        ttk.Button(brow, text="Generate", style="Accent.TButton",
                   command=self._reroute).pack(side="left")
        ttk.Button(brow, text="Force", style="Ghost.TButton",
                   command=self._force_route).pack(side="left", padx=(T.PAD, 0))
        ttk.Button(brow, text="Clear all", style="Ghost.TButton",
                   command=self._clear_devices).pack(side="left", padx=(T.PAD, 0))
        brow2 = ttk.Frame(body, style="Card.TFrame")
        brow2.pack(anchor="w", pady=(T.PAD_S, 0))
        self._edit_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(brow2, text="Edit routes (drag vertices)",
                        variable=self._edit_var, style="TCheckbutton",
                        command=self._toggle_edit).pack(side="left")
        brow3 = ttk.Frame(body, style="Card.TFrame")
        brow3.pack(anchor="w", pady=(T.PAD_S, 0))
        ttk.Button(brow3, text="Save my defaults", style="Ghost.TButton",
                   command=self._save_my_defaults).pack(side="left")
        ttk.Button(brow3, text="Apply learned", style="Ghost.TButton",
                   command=self._apply_learned).pack(side="left", padx=(T.PAD, 0))

        self._apply_pattern_visibility()

    def _on_pattern_change(self, event=None):
        self._apply_pattern_visibility()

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

    def _pattern_code(self) -> str:
        lbl = self._pattern_label.get()
        for l, code in self._PATTERNS:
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

    # --------------------------------------------------------- frame source

    def _grab_camera(self):
        if not self.bridge.connected:
            self.bridge.log("Connect first to grab a frame", "warn")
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
            load, on_done=lambda img: self._set_image(img, from_file=True),
            on_error=lambda m: self._set_status(m, T.RED))

    def _set_image(self, img, from_file: bool = False):
        self._img = img
        self._pads = None
        self._result = None
        self._devices = []          # a new frame clears all routed devices
        self._design_polys_px = None
        self._pan = None
        h, w = img.shape[:2]
        self._fit_view()
        self._repaint()
        self._reset_runstrip()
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
        if self._edit:                      # draggable route-vertex handles
            self._draw_edit_handles()

    def _set_status(self, text: str, color=T.MUTED):
        self._status_chip.set(text=text, color=color)

    # ------------------------------------------------------ pan / zoom / click

    def _on_press(self, event):
        if self._img is None:
            return
        self.canvas.focus_set()
        if self._edit:              # edit mode: try to grab a route vertex first
            hit = self._edit_hit(*self._canvas_to_img(event.x, event.y))
            if hit is not None:
                self._edrag = hit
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
        if self._edrag is not None:         # finished dragging a route vertex
            dev = self._edrag.get("dev")
            if dev is not None:
                dev["edited"] = True
            self._edrag = None
            self._design_polys_px = self._all_design_polys()
            self._record_feedback("adjust")
            self._set_status("Route edited — drag more, or Load Design", T.GREEN)
            return
        pan = self._pan
        self._pan = None
        if pan is None:
            return
        if self._edit:                      # in edit mode a plain click never routes
            return
        if not pan["moved"] and not pan["mid"]:     # a click, not a drag -> route
            ix, iy = self._canvas_to_img(event.x, event.y)
            self._last_click = (ix, iy)
            self._route(ix, iy)

    def _on_wheel(self, event):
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
        if self._last_click is None:
            self.bridge.log("Click a flake first", "warn")
            return
        self._route(*self._last_click)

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
        }

    # ------------------------------------------- per-user prefs / feedback loop

    # generator param field <-> prefs key (the µm / counts we persist per user)
    _PREF_FIELDS = [("wire_um", "_wire"), ("gap_um", "_gap"),
                    ("overhang_um", "_overhang"), ("wide_mult", "_widen"),
                    ("n_terminals", "_nterm"), ("hall_pairs", "_hallpairs"),
                    ("chan_w_um", "_chanw"), ("hall_spacing_um", "_hallspace"),
                    ("elec_rot_deg", "_rot"), ("pad_thresh", "_padthresh"),
                    ("timeout_s", "_timeout")]

    def _fields_to_prefs(self):
        out = {}
        for key, attr in self._PREF_FIELDS:
            try:
                out[key] = float(getattr(self, attr).get())
            except Exception:
                pass
        return out

    def _prefs_to_fields(self, params):
        for key, attr in self._PREF_FIELDS:
            if key in params and hasattr(self, attr):
                v = params[key]
                getattr(self, attr).set(f"{v:g}" if isinstance(v, float)
                                        else str(v))

    def _save_my_defaults(self):
        try:
            prefs.save_user_params(self._fields_to_prefs())
            self._set_status("Saved as your defaults", T.GREEN)
        except Exception as e:
            self.bridge.log(f"Could not save prefs: {e}", "warn")

    def _apply_learned(self):
        sug = {}
        try:
            sug = prefs.suggest_from_feedback()
        except Exception:
            pass
        if not sug:
            self._set_status("Not enough feedback yet to learn defaults", T.AMBER)
            return
        self._prefs_to_fields(sug)
        self._set_status("Applied learned defaults (from your kept devices)",
                         T.GREEN)

    def _record_feedback(self, kind):
        try:
            prefs.record_feedback(kind, self._pattern_code(),
                                  self._fields_to_prefs())
        except Exception:
            pass

    def _route(self, ix, iy):
        # Click inside an already-routed flake -> remove that device (toggle off).
        for i, dev in enumerate(self._devices):
            if _pt_in_tri((ix, iy), getattr(dev["res"], "triangle", None)):
                del self._devices[i]
                self._result = self._devices[-1]["res"] if self._devices else None
                self._design_polys_px = self._all_design_polys()
                self._repaint(); self._reset_runstrip()
                self._set_status(
                    f"Removed device — {len(self._devices)} left", T.INK_SECONDARY)
                return
        self._do_route(ix, iy, force=False)

    def _force_route(self):
        """Re-route the last click IGNORING restrictions (lead overlap / parallel
        pad-share / not-enough-outward). The generator returns a set even if it
        breaks a rule; the user then hand-corrects it by dragging vertices."""
        if self._last_click is None:
            self.bridge.log("Click a flake first", "warn")
            return
        self._do_route(self._last_click[0], self._last_click[1], force=True)

    def _do_route(self, ix, iy, force=False):
        self._route_forced = force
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
        # Cross-set avoidance: other devices' metal are obstacles; their used pad
        # centres forbid a 2nd shared pad (an accidental parallel connection).
        obstacles, device_pads = self._cross_set()

        if pattern == "3term":
            wire_px, gap_px = P["wire_px"], P["gap_px"]
            # the legacy 3-term-T detector only does v1/v2 — map opencv -> v2
            m3 = "v2" if method == "opencv" else method

            def compute():
                return pipeline.autodraw_electrodes(
                    img, (ix, iy), wire_width_px=wire_px, spacing_px=gap_px,
                    method=m3, pads=cached_pads)
        else:
            def compute():
                return self._compute_rich(img, ix, iy, pattern, method, P,
                                          obstacles, device_pads, force)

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

    # ----------------------------------------------- manual route vertex editing

    def _toggle_edit(self):
        self._edit = bool(self._edit_var.get())
        self._edrag = None
        self._repaint()
        self._set_status(
            "Edit routes: drag a lead/contact vertex to adjust" if self._edit
            else "Edit off", T.INK_SECONDARY if self._edit else T.MUTED)

    @staticmethod
    def _edit_ribbons(res):
        """Editable route ribbons of a device: leads + contacts (each an offset
        outline with an even vertex count)."""
        for cat in ("leads", "contacts"):
            for poly in (getattr(res, cat, None) or []):
                if poly is not None and len(poly) >= 4 and len(poly) % 2 == 0:
                    yield poly

    def _edit_hit(self, ix, iy):
        """Nearest draggable route CENTRE point to (ix,iy) within ~14 screen px.
        A route ribbon has 2N offset-outline vertices; centre-point ci is the
        midpoint of vertex ci and vertex (m-1-ci)."""
        np = self._mods["np"]
        rad = 14.0 * (self._view[2] - self._view[0]) / self._canvas_size()[0]
        best = None
        bestd = rad
        for dev in self._devices:
            for poly in self._edit_ribbons(dev["res"]):
                m = len(poly)
                for ci in range(m // 2):
                    cx = 0.5 * (poly[ci][0] + poly[m - 1 - ci][0])
                    cy = 0.5 * (poly[ci][1] + poly[m - 1 - ci][1])
                    dd = float(np.hypot(cx - ix, cy - iy))
                    if dd < bestd:
                        bestd = dd
                        best = {"poly": poly, "ci": ci, "m": m, "dev": dev}
        return best

    def _edit_move(self, hit, ix, iy):
        """Move a route centre-point to (ix,iy), shifting BOTH offset-outline
        vertices by the same delta so the wire keeps its width. Mutates the poly
        in place — the same array object lives in ``res.polys``, so the design
        updates automatically."""
        poly = hit["poly"]; ci = hit["ci"]; m = hit["m"]
        cx = 0.5 * (poly[ci][0] + poly[m - 1 - ci][0])
        cy = 0.5 * (poly[ci][1] + poly[m - 1 - ci][1])
        dx = ix - cx; dy = iy - cy
        poly[ci][0] += dx; poly[ci][1] += dy
        poly[m - 1 - ci][0] += dx; poly[m - 1 - ci][1] += dy
        self._repaint()

    def _draw_edit_handles(self):
        t = self._img_to_canvas
        for dev in self._devices:
            for poly in self._edit_ribbons(dev["res"]):
                m = len(poly)
                for ci in range(m // 2):
                    cx = 0.5 * (poly[ci][0] + poly[m - 1 - ci][0])
                    cy = 0.5 * (poly[ci][1] + poly[m - 1 - ci][1])
                    px, py = t(cx, cy)
                    self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3,
                                            outline="#FFFFFF", fill=self._GOLD,
                                            width=1, tags="ov")

    def _compute_rich(self, img, ix, iy, pattern, method, P,
                      obstacles=None, device_pads=None, force=False):
        """Route one of the rich generator patterns (fet2/fetn/fet3/hall/hallbar)
        at the click, avoiding ``obstacles`` (other devices' metal) and not
        sharing >1 pad with any ``device_pads`` device. ``force=True`` ignores
        the routing restrictions (overlap / parallel-share / not-enough-outward)
        and returns a best-effort set for manual correction. Returns an
        AutodrawResult-shaped namespace (adding ``channel``/``etch``/``contacts``/
        ``leads``/``detected``) so overlays, the run strip, and cross-set
        avoidance can consume it. Runs on a compute thread."""
        np = self._mods["np"]
        io = self._mods["io"]
        gen = self._mods["gen"]
        img_u8, img_d = io.read_gray(img)
        pads = self._mods["detect_contact_pads"](img_d, P["pad_thresh"])
        outline = None
        if method == "opencv":
            v, outline = self._dl_triangle(img_u8, ix, iy)   # grabCut mask -> triangle + outline
        elif method == "v2":
            v = self._mods["pick_triangle_by_click_v2"](img_d, (ix, iy))
        else:
            v = self._mods["pick_triangle"](img_d, (ix, iy))
        if v is None:
            return SimpleNamespace(
                ok=False, pads=pads, triangle=None, outline=outline, polys=[], channel=[],
                etch=[], contacts=[], leads=[], detected=[],
                msg="No triangle found at that click — try again")
        d = gen.generate_electrode_polys(
            gen._ArraySource(img_u8), v, pattern=pattern, pads=pads,
            obstacles=obstacles, device_pads=device_pads, force=force,
            pad_thresh=P["pad_thresh"], overhang_px=P["overhang_px"],
            wire_px=P["wire_px"], gap_px=P["gap_px"], wide_mult=P["wide_mult"],
            timeout_s=P["timeout_s"], n_terminals=P["n_terminals"],
            rot_deg=P["rot_deg"], etch_bridges=P["etch_bridges"],
            avoid_particles=P["avoid_particles"], hall_pairs=P["hall_pairs"],
            channel_w=P["channel_w"], hall_spacing=P["hall_spacing"])
        contacts = list(d.get("contacts") or [])
        leads = list(d.get("leads") or [])
        polys = [np.asarray(p, float) for p in (contacts + leads)
                 if p is not None and len(p) >= 3]
        for rect in (d.get("pads") or []):        # generated pads are [x,y,w,h]
            x, y, w, h = [float(t) for t in rect]
            polys.append(np.array([[x, y], [x + w, y],
                                   [x + w, y + h], [x, y + h]], float))
        ok = bool(leads)
        msg = d.get("msg") or ("" if ok else f"{pattern}: could not route leads")
        return SimpleNamespace(ok=ok, pads=pads, triangle=np.asarray(v, float),
                               outline=outline, polys=polys,
                               channel=list(d.get("channel") or []),
                               etch=list(d.get("etch") or []), contacts=contacts,
                               leads=leads, detected=list(d.get("detected") or []),
                               msg=msg)

    def _on_routed(self, res):
        """A route finished: if it succeeded, ADD it to the device set (keeping
        all previous devices); redraw every device."""
        np = self._mods["np"]
        self._result = res
        self._pads = res.pads          # cache pads for subsequent clicks
        if res.ok:
            if getattr(res, "contacts", None) is not None and \
                    (res.contacts or res.leads or getattr(res, "detected", None)):
                obst = [np.asarray(p, float) for p in
                        (list(res.contacts) + list(res.leads))
                        if p is not None and len(p) >= 3]
                padc = [(float(x) + float(w) / 2.0, float(y) + float(h) / 2.0)
                        for (x, y, w, h) in (res.detected or [])]
            else:                           # 3-term T (AutodrawResult)
                obst = [np.asarray(p, float) for p in res.polys
                        if p is not None and len(p) >= 3]
                padc = []
            self._devices.append({"res": res, "obst": obst, "padc": padc})
            self._design_polys_px = self._all_design_polys()
            self._record_feedback("force" if self._route_forced else "accept")
            self._repaint()
            self._reset_runstrip()
            n = len(self._devices)
            self._set_status(f"Routed — {n} device(s)", T.GREEN)
            self._enable_step("load")
            self._run_note.configure(
                text=f"{n} device(s) placed. Click more flakes to add, click a "
                     "placed flake to remove, or Load Design.", foreground=T.MUTED)
        else:
            self._repaint()                # keep placed devices; just redraw
            self._set_status(res.msg or "No electrode set", T.AMBER)
            self._run_note.configure(
                text=(res.msg or "Route failed") + "  —  press Force to ignore "
                "restrictions, then Edit routes to drag vertices.",
                foreground=T.AMBER)

    def _draw_overlays(self, res):
        t = self._img_to_canvas

        def poly_pts(poly):
            pts = []
            for vx, vy in poly:
                cx, cy = t(vx, vy)
                pts += [cx, cy]
            return pts

        # pads: dashed cyan rectangles
        for pad in res.pads:
            x, y, w, h = [float(v) for v in pad.bbox]
            x0, y0 = t(x, y); x1, y1 = t(x + w, y + h)
            self.canvas.create_rectangle(
                x0, y0, x1, y1, outline=self._CYAN, dash=(4, 3),
                width=1, tags="ov")
        # triangle: magenta outline (the routing proxy)
        if res.triangle is not None:
            self.canvas.create_polygon(poly_pts(res.triangle),
                                       outline=self._MAGENTA, fill="",
                                       width=2, tags="ov")
        # OUTLINE (#3): the real material boundary from the grabCut trace, in green -- shows the
        # actual flake shape for irregular / polycrystal / broken flakes; electrodes still route to
        # the magenta triangle proxy above. Only the opencv/grabCut method produces it.
        _outline = getattr(res, "outline", None)
        if _outline is not None and len(_outline) >= 3:
            self.canvas.create_polygon(poly_pts(_outline), outline="#00ff9d",
                                       fill="", width=2, tags="ov")
        # Hall-bar etch-protect channel: white dashed outline
        for poly in getattr(res, "channel", None) or []:
            if poly is None or len(poly) < 3:
                continue
            self.canvas.create_polygon(poly_pts(poly), outline="#FFFFFF",
                                       fill="", width=1, dash=(2, 2), tags="ov")
        # electrodes: gold, semi-transparent via stipple + solid outline
        for poly in res.polys:
            if poly is None or len(poly) < 3:
                continue
            self.canvas.create_polygon(poly_pts(poly), outline=self._GOLD,
                                       fill=self._GOLD, stipple="gray50",
                                       width=1, tags="ov")

    # --------------------------------------------------------- run strip

    def _reset_runstrip(self):
        for key in ("load", "focus", "slice", "expose"):
            self._steps[key].state(["disabled"])
        if self._devices:
            self._enable_step("load")

    def _clear_devices(self):
        self._devices = []
        self._result = None
        self._design_polys_px = None
        self._repaint()
        self._reset_runstrip()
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
