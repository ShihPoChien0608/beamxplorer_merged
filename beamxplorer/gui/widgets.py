"""NANYTE brand widget kit for the cockpit (tkinter/ttk).

Reusable, brand-consistent building blocks so the tabs stay declarative:

* :class:`Section`    — white card with a 4 px orange left border, an
  UPPERCASE title, an optional right-aligned chip strip, and a `.body`
  frame to pack content into.
* :class:`ScrollFrame`— a viewport that scrolls its content instead of
  letting it clip off the bottom of a small window.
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
    of Chip widgets in the header (returned via `section.chip(name)`).

    `compact` halves the card's padding. It is for the Control tab's rails,
    where a card is ~240 px wide and 32 px of horizontal padding is an eighth
    of the rail; everywhere else the roomy default stands.
    """

    def __init__(self, master, title: str, subtitle: str = "",
                 compact: bool = False, **kw):
        super().__init__(master, style="TFrame", **kw)
        pad = T.PAD if compact else T.PAD_L
        # orange accent bar
        accent = ttk.Frame(self, style="Accent.TFrame", width=T.ACCENT_BAR)
        accent.pack(side="left", fill="y")
        # card body
        card = ttk.Frame(self, style="Card.TFrame")
        card.pack(side="left", fill="both", expand=True)
        self._card = card

        header = ttk.Frame(card, style="Card.TFrame")
        header.pack(fill="x", padx=pad, pady=(pad, T.PAD))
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
        self.body.pack(fill="both", expand=True, padx=pad, pady=(0, pad))

    def add_chip(self, name: str, text: str = "", color: str = T.MUTED) -> Chip:
        chip = Chip(self._chipstrip, text=text, color=color)
        chip.pack(side="left", padx=(T.PAD_L, 0))
        self._chips[name] = chip
        return chip

    def chip(self, name: str) -> Optional[Chip]:
        return self._chips.get(name)


# ============================================================== ScrollFrame

class ScrollFrame(ttk.Frame):
    """A vertically scrolling viewport. Pack content into `.body`.

    The point is the requested HEIGHT: the viewport asks for `height` and NOT
    for whatever its content needs, so a tall rail of sections scrolls instead
    of forcing the whole window taller than the screen (or, worse, clipping
    silently off the bottom — which is what a plain frame does).

    Width is the opposite: the viewport requests `max(width, content)`, because
    it does NOT scroll sideways. Were width capped, content wider than the rail
    would be clipped with no scrollbar to reach it — an invisible failure. By
    requesting its content's width the rail can only ever be too wide for the
    window, which a layout test can see (tests/test_gui_layout.py).

    When there IS room, `body` is stretched to fill the viewport, so a rail
    that fits renders exactly as it would unscrolled: no scrollbar, no
    letterboxing. The scrollbar only appears when content actually overflows.

    The wheel is bound per-widget across the subtree, NEVER with ``bind_all``.
    A global binding fires for whichever widget holds the pointer, and this
    app has canvases that bind the wheel themselves (the AutoDraw workbench
    zooms with it) — so a global handler would scroll the rail *and* zoom the
    workbench off the same notch. Call :meth:`bind_wheel` after the content is
    built; widgets added later need another call.
    """

    def __init__(self, master, width: int = 240, height: int = 120, **kw):
        super().__init__(master, style="TFrame", **kw)
        self._min_w = width
        self._req_w = width
        self.canvas = tk.Canvas(self, bg=T.BG, highlightthickness=0, bd=0,
                                width=width, height=height)
        self._bar = ttk.Scrollbar(self, orient="vertical",
                                  style="Brand.Vertical.TScrollbar",
                                  command=self.canvas.yview)
        self._bar_shown = False
        self.canvas.configure(yscrollcommand=self._on_yscroll)
        self.canvas.pack(side="left", fill="both", expand=True)

        self.body = ttk.Frame(self.canvas, style="TFrame")
        self._win = self.canvas.create_window((0, 0), window=self.body,
                                              anchor="nw")
        self._win_w = 0
        self._win_h = 0
        self.body.bind("<Configure>", lambda e: self._sync())
        self.canvas.bind("<Configure>", lambda e: self._sync())

    # ------------------------------------------------------------- geometry

    def _sync(self) -> None:
        """Size the scrolled window to fill the viewport, or to the content —
        whichever is larger. Guarded against re-entry: itemconfigure triggers
        the <Configure> that called us, so writing an unchanged value would
        loop forever.

        `body.winfo_reqwidth()` is content-driven and does not depend on the
        width we hand back, so this converges rather than oscillating."""
        need_w = max(self._min_w, self.body.winfo_reqwidth())
        if need_w != self._req_w:
            self._req_w = need_w
            self.canvas.configure(width=need_w)
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        w = max(cw, self.body.winfo_reqwidth())
        h = max(ch, self.body.winfo_reqheight())
        if (w, h) != (self._win_w, self._win_h):
            self._win_w, self._win_h = w, h
            self.canvas.itemconfigure(self._win, width=w, height=h)
            self.canvas.configure(scrollregion=(0, 0, w, h))

    def _on_yscroll(self, first: str, last: str) -> None:
        # Show the scrollbar only while there is something to scroll to.
        overflow = not (float(first) <= 0.0 and float(last) >= 1.0)
        if overflow and not self._bar_shown:
            self._bar.pack(side="right", fill="y")
            self._bar_shown = True
        elif not overflow and self._bar_shown:
            self._bar.pack_forget()
            self._bar_shown = False
        self._bar.set(first, last)

    def overflowing(self) -> bool:
        """True when the content is taller than the viewport (i.e. the user
        must scroll to reach all of it). The layout test asserts on this."""
        return self._bar_shown

    # ---------------------------------------------------------------- wheel

    def bind_wheel(self, widget=None) -> None:
        """Bind the wheel on `widget` (default `.body`) and every descendant."""
        w = self.body if widget is None else widget
        self._bind_one(w)
        for child in w.winfo_children():
            self.bind_wheel(child)
        if widget is None:
            self._bind_one(self.canvas)

    def _bind_one(self, w) -> None:
        # add="+" so a widget with its own wheel behaviour keeps it.
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            try:
                w.bind(seq, self._on_wheel, add="+")
            except tk.TclError:
                pass

    def _on_wheel(self, event):
        if not self._bar_shown:
            return None                  # nothing to scroll; leave the event
        num = getattr(event, "num", None)
        if num == 4:
            delta = -1
        elif num == 5:
            delta = 1
        else:
            delta = -1 if getattr(event, "delta", 0) > 0 else 1
        self.canvas.yview_scroll(delta, "units")
        return "break"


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
    fixed min-width so rows line up across the whole cockpit.

    `label_width` overrides that min-width for a field that sits inline in a
    control strip rather than in a column of stacked fields — there is nothing
    to line up with there, and the default column just wastes 110 px.
    """

    def __init__(self, master, label: str, unit: str = "", width: int = 10,
                 mono: bool = True, initial: str = "",
                 label_width: Optional[int] = None, **kw):
        super().__init__(master, style="Card.TFrame", **kw)
        self.columnconfigure(
            0, minsize=_LABEL_MIN if label_width is None else label_width)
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


# ============================================================== Tooltip

class Tooltip:
    """A hover-description popup, like the OS tooltip: after a short delay over the
    target, a small card appears just below it with a one- or two-line description,
    and hides on leave or click. ``text`` may be a string or a zero-argument callable
    -- use the callable for a value that changes, e.g. the current combobox selection.

    Binds ONLY to the target widget and its descendants (so hovering the label, entry
    or unit of a :class:`LabeledField` all count as hovering the field). It never uses
    ``bind_all`` -- in this cockpit a global bind would let a hover over one tab pop a
    tip sourced from another -- and every bind is additive (``add="+"``), so it does
    not disturb the wheel / combobox binds already on those widgets.
    """

    _DELAY_MS = 450
    _WRAP_PX = 300

    def __init__(self, widget, text, *, delay: Optional[int] = None):
        self.widget = widget
        self._text = text
        self._delay = self._DELAY_MS if delay is None else delay
        self._after = None
        self._tip = None
        for w in self._targets(widget):
            w.bind("<Enter>", self._schedule, add="+")
            w.bind("<Leave>", self._hide, add="+")
            w.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    @staticmethod
    def _targets(widget):
        """The widget plus every descendant -- entering a child fires Leave on the
        parent, so a field's label/entry/unit must each keep the tip alive."""
        out = [widget]
        try:
            for child in widget.winfo_children():
                out.extend(Tooltip._targets(child))
        except Exception:
            pass
        return out

    def set_text(self, text) -> None:
        """Replace the description (string or callable). Used to make a combobox tip
        track its current selection."""
        self._text = text

    def _resolve(self) -> str:
        t = self._text
        try:
            return str(t() if callable(t) else t)
        except Exception:
            return ""

    def _schedule(self, _e=None):
        self._cancel()
        try:
            self._after = self.widget.after(self._delay, self._show)
        except Exception:
            self._after = None

    def _cancel(self):
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except Exception:
                pass
            self._after = None

    def _show(self):
        self._after = None
        if self._tip is not None:
            return
        text = self._resolve()
        if not text.strip():
            return
        try:
            x = self.widget.winfo_rootx()
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            tip = tk.Toplevel(self.widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry("+%d+%d" % (x, y))
            tk.Label(tip, text=text, justify="left", background=T.BG,
                     foreground=T.INK, relief="solid", borderwidth=1,
                     wraplength=self._WRAP_PX, font=T.font("body", T.FS_SM),
                     padx=8, pady=5).pack()
            self._tip = tip
        except Exception:
            self._tip = None

    def _hide(self, _e=None):
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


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
    """X/Y/Z jog cluster + step selector. on_jog(axis, delta) per press.

    `_BTN_W` is sized so the whole pad fits a Control-tab rail: the labels are
    3 characters ("X +"), so a wider button buys nothing and the pad is the
    widest thing in the rail — see tabs/control.py `_RAIL_W`.
    """

    _STEPS = (0.1, 1.0, 10.0, 100.0, 1000.0)
    _BTN_W = 4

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
        zcol.grid(row=0, column=3, rowspan=3, padx=(T.PAD, 0))
        ttk.Label(zcol, text="Z", style="Muted.TLabel").pack()
        self._zbtn(zcol, "Z +", "z", +1)
        self._zbtn(zcol, "Z -", "z", -1)

    def _btn(self, parent, text, r, c, axis, sign):
        b = ttk.Button(parent, text=text, width=self._BTN_W,
                       style="Ghost.TButton",
                       command=lambda: self._fire(axis, sign))
        b.grid(row=r, column=c, padx=2, pady=2, sticky="nsew")

    def _zbtn(self, parent, text, axis, sign):
        b = ttk.Button(parent, text=text, width=self._BTN_W,
                       style="Ghost.TButton",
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
