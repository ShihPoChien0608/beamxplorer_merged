"""NANYTE brand widget kit for the cockpit (tkinter/ttk).

Reusable, brand-consistent building blocks so the tabs stay declarative:

* :class:`Section`    — white card with a 4 px orange left border, an
  UPPERCASE title, an optional right-aligned chip strip, and a `.body`
  frame to pack content into.
* :class:`Chip`       — small status pill (coloured dot + label).
* :class:`MonoValue`  — a captioned IBM-Plex-Mono value (positions, dose).
* :class:`LabeledField`— label · input · unit grid row with a fixed label
  column so fields line up across sections.
* :class:`BrandSlider`— canvas slider with a grey reset detent,
  double-click-to-reset, and an editable value box (LoadBMP conventions).
* :class:`JogPad`     — X/Y/Z jog cluster with a step selector.
* :func:`confirm`     — branded modal yes/no with the app icon.
* :func:`build_masthead` — graphite masthead with the NANYTE·BEAM lockup.

Everything imports tkinter — so this module is only imported when the GUI
actually launches (never at `import beamxplorer`).
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Optional, Sequence

from . import theme as T


# ------------------------------------------------------------ asset paths

def asset_path(*parts: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "assets", *parts)


_icon_cache = {}


def app_icon(size: int = 0):
    """The NANYTE orange-N PhotoImage (cached), or None if unavailable.
    `size` optionally subsamples down to roughly that many px.

    The cache is keyed by the current Tk root: a PhotoImage belongs to the
    root that created it, so a fresh root (only ever happens in the test
    harness, which builds several) must get its own image — a stale one
    raises 'image doesn't exist'."""
    root = getattr(tk, "_default_root", None)
    key = (id(root), size)
    if key in _icon_cache:
        return _icon_cache[key]
    path = asset_path("nanyte_n.png")
    img = None
    try:
        img = tk.PhotoImage(file=path)
        if size and img.width() > size:
            factor = max(1, img.width() // size)
            img = img.subsample(factor, factor)
    except Exception:
        img = None
    _icon_cache[key] = img
    return img


def set_window_icon(win) -> None:
    icon = app_icon()
    if icon is not None:
        try:
            win.iconphoto(False, icon)
        except Exception:
            pass


# ==================================================================== Chip

_DOT = "●"      # ●


class Chip(ttk.Frame):
    """A small status pill: coloured dot + text, on a card background."""

    def __init__(self, master, text: str = "", color: str = T.MUTED,
                 bg: str = T.CARD, **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        self._dot = tk.Label(self, text=_DOT, fg=color, bg=bg,
                             font=T.font("body", T.FS_XS))
        self._dot.pack(side="left")
        self._label = tk.Label(self, text=text, fg=T.INK_SECONDARY, bg=bg,
                               font=T.font("semibold", T.FS_SM))
        self._label.pack(side="left", padx=(T.PAD_S, 0))
        self._bg = bg

    def set(self, text: Optional[str] = None, color: Optional[str] = None,
            text_color: Optional[str] = None) -> None:
        if text is not None:
            self._label.configure(text=text)
        if color is not None:
            self._dot.configure(fg=color)
        if text_color is not None:
            self._label.configure(fg=text_color)


# ================================================================= Section

class Section(ttk.Frame):
    """White card: 4 px orange left border + UPPERCASE title + body frame.

    Pack content into `section.body`. `chips=` mounts a right-aligned strip
    of Chip widgets in the header (returned via `section.chip(name)`)."""

    def __init__(self, master, title: str, subtitle: str = "", **kw):
        super().__init__(master, style="TFrame", **kw)
        # orange accent bar
        accent = ttk.Frame(self, style="Accent.TFrame", width=T.ACCENT_BAR)
        accent.pack(side="left", fill="y")
        # card body
        card = ttk.Frame(self, style="Card.TFrame")
        card.pack(side="left", fill="both", expand=True)
        self._card = card

        header = ttk.Frame(card, style="Card.TFrame")
        header.pack(fill="x", padx=T.PAD_L, pady=(T.PAD_L, T.PAD))
        titles = ttk.Frame(header, style="Card.TFrame")
        titles.pack(side="left")
        ttk.Label(titles, text=title.upper(), style="SectionTitle.TLabel"
                  ).pack(anchor="w")
        if subtitle:
            ttk.Label(titles, text=subtitle, style="Muted.TLabel"
                      ).pack(anchor="w", pady=(2, 0))
        self._chipstrip = ttk.Frame(header, style="Card.TFrame")
        self._chipstrip.pack(side="right")
        self.header_right = self._chipstrip   # mount extra header controls here
        self._chips: dict = {}

        self.body = ttk.Frame(card, style="Card.TFrame")
        self.body.pack(fill="both", expand=True,
                       padx=T.PAD_L, pady=(0, T.PAD_L))

    def add_chip(self, name: str, text: str = "", color: str = T.MUTED) -> Chip:
        chip = Chip(self._chipstrip, text=text, color=color)
        chip.pack(side="left", padx=(T.PAD_L, 0))
        self._chips[name] = chip
        return chip

    def chip(self, name: str) -> Optional[Chip]:
        return self._chips.get(name)


# =============================================================== MonoValue

class MonoValue(ttk.Frame):
    """Caption over a big IBM-Plex-Mono value with an optional unit suffix."""

    def __init__(self, master, caption: str, value: str = "--",
                 unit: str = "", big: bool = False, **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        ttk.Label(self, text=caption.upper(), style="Muted.TLabel"
                  ).pack(anchor="w")
        row = ttk.Frame(self, style="Card.TFrame")
        row.pack(anchor="w")
        self._value = ttk.Label(
            row, text=value, style="BigMono.TLabel" if big else "Mono.TLabel")
        self._value.pack(side="left")
        self._unit = ttk.Label(row, text=(" " + unit) if unit else "",
                               style="Muted.TLabel")
        self._unit.pack(side="left", anchor="s", pady=(0, 3))

    def set(self, value: str, color: Optional[str] = None) -> None:
        self._value.configure(text=value)
        if color is not None:
            self._value.configure(foreground=color)


# ============================================================= LabeledField

# Fixed label column width (px) so fields align across every section.
_LABEL_MIN = 110


class LabeledField(ttk.Frame):
    """One grid row: [label][entry/widget][unit]. The label column is a
    fixed min-width so rows line up across the whole cockpit."""

    def __init__(self, master, label: str, unit: str = "", width: int = 10,
                 mono: bool = True, initial: str = "", **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        self.columnconfigure(0, minsize=_LABEL_MIN)
        ttk.Label(self, text=label, style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w", pady=T.PAD_S)
        self.var = tk.StringVar(value=initial)
        self.entry = ttk.Entry(
            self, textvariable=self.var, width=width,
            style="Mono.TEntry" if mono else "TEntry",
            font=T.font("mono", T.FS_MD) if mono else T.font("body", T.FS_MD))
        self.entry.grid(row=0, column=1, sticky="w", pady=T.PAD_S,
                        padx=(0, T.PAD_S))
        if unit:
            ttk.Label(self, text=unit, style="Muted.TLabel"
                      ).grid(row=0, column=2, sticky="w")

    def get(self) -> str:
        return self.var.get().strip()

    def get_float(self, default=None):
        s = self.get()
        if not s:
            return default
        try:
            return float(s)
        except ValueError:
            return default

    def set(self, value: str) -> None:
        self.var.set(value)


# ============================================================== BrandSlider

class BrandSlider(ttk.Frame):
    """Canvas slider with LoadBMP conventions: a grey reset detent tick,
    double-click-to-reset, and an editable numeric box.

    on_change(value) fires on drag/commit. Values are floats in [min, max].
    """

    _TRACK_H = 24
    _KNOB_R = 7

    def __init__(self, master, label: str, lo: float, hi: float,
                 value: float, *, unit: str = "", integer: bool = False,
                 reset: Optional[float] = None, width: int = 220,
                 on_change: Optional[Callable[[float], None]] = None, **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        self.lo, self.hi = float(lo), float(hi)
        self.integer = integer
        self.reset_value = value if reset is None else float(reset)
        self._value = float(value)
        self._on_change = on_change
        self._width = width         # NB: never name this _w (Tk's widget path)

        head = ttk.Frame(self, style="Card.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text=label.upper(), style="Muted.TLabel"
                  ).pack(side="left")
        self._echo = tk.StringVar(value=self._fmt(self._value))
        self.box = ttk.Entry(head, textvariable=self._echo, width=8,
                             style="Mono.TEntry", justify="right",
                             font=T.font("mono", T.FS_SM))
        self.box.pack(side="right")
        self.box.bind("<Return>", self._commit_box)
        self.box.bind("<FocusOut>", self._commit_box)
        if unit:
            ttk.Label(head, text=unit, style="Muted.TLabel"
                      ).pack(side="right", padx=(0, T.PAD_S))

        self.canvas = tk.Canvas(self, height=self._TRACK_H, width=width,
                                bg=T.CARD, highlightthickness=0, bd=0)
        self.canvas.pack(fill="x", pady=(T.PAD_S, 0))
        self.canvas.bind("<Configure>", lambda e: self._redraw())
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<Double-Button-1>", self._on_double)
        self._redraw()

    # -------------------------------------------------------------- helpers

    def _fmt(self, v: float) -> str:
        return f"{int(round(v))}" if self.integer else f"{v:g}"

    def _px_for(self, v: float) -> float:
        w = max(self._width, self.canvas.winfo_width())
        m = self._KNOB_R + 2
        frac = 0.0 if self.hi == self.lo else (v - self.lo) / (self.hi - self.lo)
        return m + frac * (w - 2 * m)

    def _val_for(self, px: float) -> float:
        w = max(self._width, self.canvas.winfo_width())
        m = self._KNOB_R + 2
        frac = (px - m) / max(1.0, (w - 2 * m))
        frac = min(1.0, max(0.0, frac))
        v = self.lo + frac * (self.hi - self.lo)
        return round(v) if self.integer else v

    def _redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        w = max(self._width, c.winfo_width())
        cy = self._TRACK_H // 2
        m = self._KNOB_R + 2
        # track
        c.create_line(m, cy, w - m, cy, fill=T.BORDER, width=3,
                      capstyle="round")
        # reset detent tick (grey)
        rx = self._px_for(self.reset_value)
        c.create_line(rx, cy - 7, rx, cy + 7, fill=T.MUTED, width=1)
        # filled portion
        kx = self._px_for(self._value)
        c.create_line(m, cy, kx, cy, fill=T.ORANGE, width=3, capstyle="round")
        # knob
        r = self._KNOB_R
        c.create_oval(kx - r, cy - r, kx + r, cy + r, fill=T.ORANGE,
                      outline=T.CARD, width=2)

    # --------------------------------------------------------------- events

    def _on_press(self, event) -> None:
        self._set_from_px(event.x)

    def _on_drag(self, event) -> None:
        self._set_from_px(event.x)

    def _on_double(self, event) -> None:
        self.set(self.reset_value, notify=True)

    def _set_from_px(self, px: float) -> None:
        self.set(self._val_for(px), notify=True)

    def _commit_box(self, event=None) -> None:
        try:
            v = float(self._echo.get())
        except ValueError:
            self._echo.set(self._fmt(self._value))
            return
        self.set(v, notify=True)

    # ----------------------------------------------------------------- API

    def set(self, value: float, notify: bool = False) -> None:
        v = min(self.hi, max(self.lo, float(value)))
        if self.integer:
            v = round(v)
        changed = v != self._value
        self._value = v
        self._echo.set(self._fmt(v))
        self._redraw()
        if notify and changed and self._on_change:
            self._on_change(v)

    def get(self) -> float:
        return self._value


# ================================================================= JogPad

class JogPad(ttk.Frame):
    """X/Y/Z jog cluster + step selector. on_jog(axis, delta) per press."""

    _STEPS = (0.1, 1.0, 10.0, 100.0, 1000.0)

    def __init__(self, master, on_jog: Callable[[str, float], None],
                 default_step: float = 10.0, **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        self._on_jog = on_jog
        self._step = tk.DoubleVar(value=default_step)

        # step selector
        steprow = ttk.Frame(self, style="Card.TFrame")
        steprow.pack(fill="x", pady=(0, T.PAD))
        ttk.Label(steprow, text="STEP", style="Muted.TLabel").pack(side="left")
        for s in self._STEPS:
            b = ttk.Radiobutton(
                steprow, text=(f"{s:g}"), value=s, variable=self._step,
                style="Toolbutton")
            b.pack(side="left", padx=(T.PAD_S, 0))
        ttk.Label(steprow, text="µm", style="Muted.TLabel"
                  ).pack(side="left", padx=(T.PAD_S, 0))

        # directional grid: Y+/Y- vertical, X-/X+ horizontal, Z+/Z- at side
        grid = ttk.Frame(self, style="Card.TFrame")
        grid.pack()
        self._btn(grid, "Y +", 0, 1, "y", +1)
        self._btn(grid, "X -", 1, 0, "x", -1)
        self._btn(grid, "X +", 1, 2, "x", +1)
        self._btn(grid, "Y -", 2, 1, "y", -1)
        zcol = ttk.Frame(grid, style="Card.TFrame")
        zcol.grid(row=0, column=3, rowspan=3, padx=(T.PAD_L, 0))
        ttk.Label(zcol, text="Z", style="Muted.TLabel").pack()
        self._zbtn(zcol, "Z +", "z", +1)
        self._zbtn(zcol, "Z -", "z", -1)

    def _btn(self, parent, text, r, c, axis, sign):
        b = ttk.Button(parent, text=text, width=6, style="Ghost.TButton",
                       command=lambda: self._fire(axis, sign))
        b.grid(row=r, column=c, padx=2, pady=2, sticky="nsew")

    def _zbtn(self, parent, text, axis, sign):
        b = ttk.Button(parent, text=text, width=6, style="Ghost.TButton",
                       command=lambda: self._fire(axis, sign))
        b.pack(pady=2)

    def _fire(self, axis: str, sign: int) -> None:
        self._on_jog(axis, sign * float(self._step.get()))

    def step(self) -> float:
        return float(self._step.get())


# ================================================================= confirm

def confirm(parent, title: str, message: str, *,
            detail_lines: Optional[Sequence[str]] = None,
            ok_text: str = "Confirm", cancel_text: str = "Cancel",
            danger: bool = False) -> bool:
    """A branded modal yes/no. Returns True only if the user confirms.

    `detail_lines` renders as a mono key/value block (e.g. door state,
    current dose) below the message — the emission-gate confirm surface.
    """
    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=T.CARD)
    win.transient(parent.winfo_toplevel())
    win.resizable(False, False)
    set_window_icon(win)

    accent = tk.Frame(win, bg=T.ORANGE if not danger else T.RED_BANNER,
                      height=T.MASTHEAD_TOP)
    accent.pack(fill="x")

    body = tk.Frame(win, bg=T.CARD)
    body.pack(fill="both", expand=True, padx=T.PAD_XL, pady=T.PAD_L)

    tk.Label(body, text=title.upper(), bg=T.CARD, fg=T.INK,
             font=T.font("bold", T.FS_TITLE)).pack(anchor="w")
    tk.Label(body, text=message, bg=T.CARD, fg=T.INK_SECONDARY,
             font=T.font("body", T.FS_MD), justify="left",
             wraplength=340).pack(anchor="w", pady=(T.PAD, 0))

    if detail_lines:
        panel = tk.Frame(body, bg=T.CARD_ALT)
        panel.pack(fill="x", pady=(T.PAD, 0))
        for line in detail_lines:
            tk.Label(panel, text=line, bg=T.CARD_ALT, fg=T.INK,
                     font=T.font("mono", T.FS_SM), justify="left",
                     anchor="w").pack(fill="x", padx=T.PAD, pady=1)

    result = {"ok": False}

    def do_ok():
        result["ok"] = True
        win.destroy()

    def do_cancel():
        result["ok"] = False
        win.destroy()

    btns = tk.Frame(body, bg=T.CARD)
    btns.pack(fill="x", pady=(T.PAD_L, 0))
    ttk.Button(btns, text=cancel_text, style="TButton",
               command=do_cancel).pack(side="right")
    ttk.Button(btns, text=ok_text,
               style="Danger.TButton" if danger else "Accent.TButton",
               command=do_ok).pack(side="right", padx=(0, T.PAD))

    win.bind("<Escape>", lambda e: do_cancel())
    win.protocol("WM_DELETE_WINDOW", do_cancel)
    win.update_idletasks()
    _center_on_parent(win, parent)
    win.grab_set()
    win.wait_window()
    return result["ok"]


def _center_on_parent(win, parent) -> None:
    try:
        top = parent.winfo_toplevel()
        px, py = top.winfo_rootx(), top.winfo_rooty()
        pw, ph = top.winfo_width(), top.winfo_height()
        w, h = win.winfo_width(), win.winfo_height()
        win.geometry(f"+{px + (pw - w) // 2}+{py + (ph - h) // 3}")
    except Exception:
        pass


# =============================================================== masthead

def build_masthead(parent, on_toggle_connect: Callable[[], None]):
    """Graphite masthead: 3 px orange top border, NANYTE·BEAM lockup, a
    connection chip and a host:port·transport mono readout. Returns a dict
    of handles the shell updates ({conn_chip, endpoint, connect_btn})."""
    outer = ttk.Frame(parent, style="Masthead.TFrame")
    top = ttk.Frame(outer, style="Accent.TFrame", height=T.MASTHEAD_TOP)
    top.pack(fill="x")

    bar = ttk.Frame(outer, style="Masthead.TFrame")
    bar.pack(fill="x", padx=T.PAD_XL, pady=T.PAD_L)

    # lockup: optional N glyph + NANYTE (white) BEAM (orange)
    lock = ttk.Frame(bar, style="Masthead.TFrame")
    lock.pack(side="left")
    icon = app_icon(size=28)
    if icon is not None:
        tk.Label(lock, image=icon, bg=T.GRAPHITE).pack(side="left",
                                                       padx=(0, T.PAD))
        lock._icon_ref = icon      # keep a reference alive
    tk.Label(lock, text="NANYTE", bg=T.GRAPHITE, fg=T.ON_DARK,
             font=T.font("display", T.FS_DISPLAY)).pack(side="left")
    tk.Label(lock, text="BEAM", bg=T.GRAPHITE, fg=T.ORANGE,
             font=T.font("display", T.FS_DISPLAY)).pack(side="left",
                                                        padx=(T.PAD_S, 0))
    tk.Label(lock, text="COCKPIT", bg=T.GRAPHITE, fg=T.ON_DARK_MUTED,
             font=T.font("mono", T.FS_SM)).pack(side="left",
                                                anchor="s", pady=(0, 4),
                                                padx=(T.PAD, 0))

    right = ttk.Frame(bar, style="Masthead.TFrame")
    right.pack(side="right")
    connect_btn = ttk.Button(right, text="Connect", style="Accent.TButton",
                             command=on_toggle_connect)
    connect_btn.pack(side="right", padx=(T.PAD_L, 0))

    status = ttk.Frame(right, style="Masthead.TFrame")
    status.pack(side="right")
    conn_dot = tk.Label(status, text=_DOT, bg=T.GRAPHITE, fg=T.MUTED,
                        font=T.font("body", T.FS_SM))
    conn_dot.pack(side="left")
    conn_text = tk.Label(status, text="Offline", bg=T.GRAPHITE,
                        fg=T.ON_DARK, font=T.font("semibold", T.FS_SM))
    conn_text.pack(side="left", padx=(T.PAD_S, T.PAD_L))
    endpoint = tk.Label(status, text="", bg=T.GRAPHITE, fg=T.ON_DARK_MUTED,
                       font=T.font("mono", T.FS_SM))
    endpoint.pack(side="left")

    return outer, {
        "conn_dot": conn_dot, "conn_text": conn_text,
        "endpoint": endpoint, "connect_btn": connect_btn,
    }
