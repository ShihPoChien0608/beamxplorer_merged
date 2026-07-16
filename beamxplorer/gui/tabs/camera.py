"""Camera tab: frame viewer + exposure/gain + capture + focus offset.

The viewer decodes frames with ``tk.PhotoImage(data=<base64 PNG>)`` — Tk
8.6's native PNG reader, so NO Pillow in the cockpit. The live-poll re-arms
only AFTER each frame returns (no overlap), so a slow grab never stacks a
backlog. Integer zoom uses PhotoImage.zoom/subsample; server-side downsample
uses grabFrame's own arg.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog

from .. import theme as T
from .. import widgets as W
from ._base import Tab


class CameraTab(Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._img = None            # keep a ref so Tk doesn't GC the frame
        self._live = False
        self._poll_pending = False
        self._zoom = 1
        self._downsample = 2

        left = ttk.Frame(self, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(self, style="TFrame")
        right.pack(side="left", fill="y", padx=(T.PAD_L, 0))

        self._build_viewer(left)
        self._build_capture(right)
        self._build_exposure(right)
        self._build_focus(right)

        self.listen("state", self._on_state)
        self.listen("connection", self._on_connection)

    # --------------------------------------------------------------- build

    def _build_viewer(self, parent):
        sec = W.Section(parent, "Live View")
        sec.pack(fill="both", expand=True)
        self._fps_chip = sec.add_chip("fps", "0.0 fps", T.MUTED)

        wrap = tk.Frame(sec.body, bg=T.GRAPHITE, height=460)
        wrap.pack(fill="both", expand=True)
        wrap.pack_propagate(False)
        self.canvas = tk.Canvas(wrap, bg=T.GRAPHITE, highlightthickness=0,
                                bd=0)
        self.canvas.pack(fill="both", expand=True)
        self._placeholder = self.canvas.create_text(
            10, 10, anchor="nw", fill=T.ON_DARK_MUTED,
            font=T.font("mono", T.FS_SM),
            text="No frame yet — Start Live, then Grab.")

        ctl = ttk.Frame(sec.body, style="Card.TFrame")
        ctl.pack(fill="x", pady=(T.PAD, 0))
        self._live_btn = ttk.Button(ctl, text="Start Live",
                                    style="Accent.TButton",
                                    command=self._toggle_live)
        self._live_btn.pack(side="left")
        ttk.Button(ctl, text="Grab", style="TButton",
                   command=self._grab_once).pack(side="left", padx=(T.PAD, 0))
        self._poll_btn = ttk.Button(ctl, text="Auto-refresh",
                                    style="Ghost.TButton",
                                    command=self._toggle_poll)
        self._poll_btn.pack(side="left", padx=(T.PAD, 0))

        # zoom + downsample selectors
        opts = ttk.Frame(sec.body, style="Card.TFrame")
        opts.pack(fill="x", pady=(T.PAD_S, 0))
        ttk.Label(opts, text="Zoom", style="Muted.TLabel").pack(side="left")
        self._zoom_var = tk.IntVar(value=1)
        for z in (1, 2, 3):
            ttk.Radiobutton(opts, text=f"{z}×", value=z,
                            variable=self._zoom_var, style="Toolbutton",
                            command=self._apply_zoom).pack(side="left",
                                                           padx=(T.PAD_S, 0))
        ttk.Label(opts, text="Downsample", style="Muted.TLabel"
                  ).pack(side="left", padx=(T.PAD_L, 0))
        self._ds_var = tk.IntVar(value=2)
        for d in (1, 2, 4):
            ttk.Radiobutton(opts, text=f"{d}", value=d, variable=self._ds_var,
                            style="Toolbutton",
                            command=self._apply_downsample).pack(
                                side="left", padx=(T.PAD_S, 0))

        # Stage navigation: WASD / arrow keys jog the stage by "Stage step".
        nav = ttk.Frame(sec.body, style="Card.TFrame")
        nav.pack(fill="x", pady=(T.PAD_S, 0))
        self._step = W.LabeledField(nav, "Stage step", unit="µm", width=6,
                                    initial="50")
        self._step.pack(side="left")
        ttk.Label(nav, text="WASD / arrow keys move the stage (click the view "
                  "first)", style="Muted.TLabel").pack(side="left",
                                                       padx=(T.PAD, 0))
        c = self.canvas
        c.configure(takefocus=True)
        c.bind("<Enter>", lambda e: c.focus_set())
        c.bind("<Button-1>", lambda e: c.focus_set())
        for seq, (axis, sgn) in {"w": ("y", 1), "Up": ("y", 1),
                                 "s": ("y", -1), "Down": ("y", -1),
                                 "a": ("x", -1), "Left": ("x", -1),
                                 "d": ("x", 1), "Right": ("x", 1)}.items():
            key = f"<Key-{seq}>" if len(seq) == 1 else f"<{seq}>"
            c.bind(key, lambda e, ax=axis, s=sgn: self._jog_stage(ax, s))

    def _build_capture(self, parent):
        sec = W.Section(parent, "Capture")
        sec.pack(fill="x")
        ttk.Button(sec.body, text="Save Capture…", style="TButton",
                   command=self._capture).pack(fill="x")
        ttk.Label(sec.body,
                  text="Saves the processed capture image (crop, upscale, "
                       "sharpen).", style="Muted.TLabel", wraplength=200,
                  justify="left").pack(anchor="w", pady=(T.PAD_S, 0))

    def _build_exposure(self, parent):
        sec = W.Section(parent, "Exposure")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._exp = W.BrandSlider(sec.body, "Exposure", 1, 30000, 2000,
                                  unit="µs", integer=True, reset=2000,
                                  on_change=self._set_exposure)
        self._exp.pack(fill="x")
        self._gain = W.BrandSlider(sec.body, "Gain", 0, 500, 120,
                                   integer=True, reset=120,
                                   on_change=self._set_gain)
        self._gain.pack(fill="x", pady=(T.PAD, 0))
        ttk.Button(sec.body, text="Auto Exposure", style="Ghost.TButton",
                   command=self._auto_exposure).pack(anchor="w",
                                                     pady=(T.PAD, 0))

    def _build_focus(self, parent):
        sec = W.Section(parent, "Focus")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._focus_val = W.MonoValue(sec.body, "offset to focus", "--", "µm")
        self._focus_val.pack(anchor="w")
        ttk.Button(sec.body, text="Measure Offset", style="Ghost.TButton",
                   command=self._measure_focus).pack(anchor="w",
                                                     pady=(T.PAD, 0))

    # -------------------------------------------------------------- live

    def _toggle_live(self):
        if not self._live:
            self.bridge.call("start_live",
                             on_result=lambda r: self._set_live(True),
                             on_error=lambda m: self.bridge.log(m, "error"))
        else:
            self.bridge.call("stop_live",
                             on_result=lambda r: self._set_live(False))

    def _set_live(self, live: bool):
        self._live = live
        self._live_btn.configure(text="Stop Live" if live else "Start Live")
        if live:
            self._grab_once()

    def _toggle_poll(self):
        if self._poll_pending:
            self._poll_pending = False
            self._poll_btn.configure(text="Auto-refresh")
        else:
            self._poll_pending = True
            self._poll_btn.configure(text="Stop refresh")
            self._grab_once()

    def _grab_once(self):
        if not self.bridge.connected:
            return
        self.bridge.call("grab_frame", format="png",
                         downsample=self._downsample, log_call=False,
                         on_result=self._show_frame,
                         on_error=self._grab_error)

    def _grab_error(self, msg: str):
        self.bridge.log(f"Grab failed: {msg}", "warn")
        # stop auto-refresh on error rather than hammering
        if self._poll_pending:
            self._poll_pending = False
            self._poll_btn.configure(text="Auto-refresh")

    def _show_frame(self, resp: dict):
        data = resp.get("dataBase64")
        if not data:
            return
        try:
            img = tk.PhotoImage(data=data)   # Tk 8.6 native PNG from base64
        except tk.TclError as e:
            self.bridge.log(f"Frame decode failed: {e}", "warn")
            return
        if self._zoom > 1:
            img = img.zoom(self._zoom, self._zoom)
        self._img = img
        self.canvas.delete("frame")
        self.canvas.create_image(0, 0, anchor="nw", image=img, tags="frame")
        self.canvas.configure(scrollregion=(0, 0, img.width(), img.height()))
        self.canvas.delete(self._placeholder)
        # re-arm the poll AFTER the frame renders (no overlap)
        if self._poll_pending and self._live:
            self.after(600, self._grab_once)

    def _apply_zoom(self):
        self._zoom = int(self._zoom_var.get())
        if self.bridge.connected and self._live:
            self._grab_once()

    def _apply_downsample(self):
        self._downsample = int(self._ds_var.get())
        if self.bridge.connected and self._live:
            self._grab_once()

    # ------------------------------------------------------- stage navigation

    def _jog_stage(self, axis: str, sign: int):
        """Move the stage one step on ``axis`` ('x'/'y'). Grabs a fresh frame
        afterwards for immediate feedback. Direction convention: W/Up=+Y,
        S/Down=-Y, D/Right=+X, A/Left=-X (flip a sign here if inverted on the
        rig)."""
        if not self.bridge.connected:
            return
        try:
            step = float(self._step.get() or 50)
        except ValueError:
            step = 50.0
        self.bridge.call("jog", axis, sign * step, log_call=False,
                         on_result=lambda r: (self._grab_once()
                                              if self._live else None),
                         on_error=lambda m: self.bridge.log(m, "error"))

    # ------------------------------------------------------------ controls

    def _set_exposure(self, us: float):
        self.bridge.call("set_exposure", float(us), log_call=False,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _set_gain(self, gain: float):
        self.bridge.call("set_gain", float(gain), log_call=False,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _auto_exposure(self):
        self.bridge.call("auto_exposure",
                         on_result=lambda r: self.bridge.log(
                             f"Auto exposure armed (target {r.get('brightness')})"),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _capture(self):
        path = filedialog.asksaveasfilename(
            title="Save Capture", defaultextension=".png",
            filetypes=[("PNG image", "*.png")])
        if not path:
            return
        self.bridge.call("capture_image", path,
                         on_result=lambda r: self.bridge.log(
                             f"Saved {r.get('file')}"),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _measure_focus(self):
        self.bridge.call("get_focus_offset",
                         on_result=self._show_focus,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _show_focus(self, r: dict):
        if r.get("valid") and r.get("offsetUm") is not None:
            self._focus_val.set(f"{r['offsetUm']:+.2f}")
        else:
            self._focus_val.set("invalid", color=T.MUTED)

    # --------------------------------------------------------------- events

    def _on_state(self, st: dict):
        fps = st.get("fps", 0)
        self._fps_chip.set(text=f"{fps:.1f} fps",
                           color=T.GREEN if fps and fps > 0 else T.MUTED)

    def _on_connection(self, ev: dict):
        if ev.get("connected"):
            # Default ON: start live + auto-refresh so the view is live as soon
            # as we connect (no need to click Start Live / Auto-refresh).
            if not self._live:
                self.bridge.call(
                    "start_live", on_result=lambda r: self._autostart_live(),
                    on_error=lambda m: self.bridge.log(m, "error"))
        else:
            self._live = False
            self._poll_pending = False
            self._live_btn.configure(text="Start Live")
            self._poll_btn.configure(text="Auto-refresh")

    def _autostart_live(self):
        self._live = True
        self._live_btn.configure(text="Stop Live")
        self._poll_pending = True
        self._poll_btn.configure(text="Stop refresh")
        self._grab_once()

    # ---- screenshot affordance: start live + grab one frame for a shot ----
    def screenshot_prime(self):
        self.bridge.call("start_live",
                         on_result=lambda r: (self._set_live(True),
                                              self._grab_once()))
