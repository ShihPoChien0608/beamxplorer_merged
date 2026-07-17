"""Motion panel: live position, goto form, jog pad, home, speed, and STOP.

Mounted by :mod:`beamxplorer.gui.tabs.control`. STOP is built separately from
the rest (:meth:`MotionPanel.build_stop`) because the Control tab pins it in a
strip that never scrolls, while go-to/jog/speed/home live in a rail that does
— a stop you have to scroll to find is not a stop.

STOP is a danger button that is NEVER disabled — it routes through the bridge
quick lane so it can't queue behind a running move. Jog stays available in
safe mode (recovery), per API.md.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme as T
from .. import widgets as W
from ._base import Panel


class MotionPanel(Panel):
    def __init__(self, host):
        super().__init__(host)
        self.listen("state", self._on_state)

    # --------------------------------------------------------------- build

    def build_stop(self, parent):
        """The always-visible stops. `parent` must NOT be a scrolling rail."""
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(side="left")
        self._stop_btn = ttk.Button(row, text="STOP", style="Danger.TButton",
                                    command=self.bridge.stop_stage)
        self._stop_btn.pack(side="left")
        self._abort_btn = ttk.Button(row, text="Abort Exposure",
                                     style="TButton",
                                     command=self.bridge.abort_expose)
        self._abort_btn.pack(side="left", padx=(T.PAD, 0))
        return row

    def build_position(self, parent):
        """X/Y/Z readout for the pinned strip — no Section card, because the
        strip is already one. Three big mono values side by side are wider
        than a rail; full-width across the top they cost nothing, and stay
        visible however far the rails are scrolled."""
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(side="left", padx=(T.PAD_XL, 0))
        self._pos = {}
        for axis in ("x", "y", "z"):
            mv = W.MonoValue(row, axis, "--", "µm", big=True)
            mv.pack(side="left", padx=(0, T.PAD_L))
            self._pos[axis] = mv
        return row

    def build_goto(self, parent):
        sec = W.Section(parent, "Go To", "Absolute move — blank axis holds",
                        compact=True)
        sec.pack(fill="x")
        self._goto = {}
        for axis in ("x", "y", "z"):
            f = W.LabeledField(sec.body, f"{axis.upper()} target", unit="µm",
                               width=9, label_width=70)
            f.pack(fill="x")
            self._goto[axis] = f
        btns = ttk.Frame(sec.body, style="Card.TFrame")
        btns.pack(fill="x", pady=(T.PAD, 0))
        self._goto_btn = ttk.Button(btns, text="Move", style="Accent.TButton",
                                    command=self._do_goto)
        self._goto_btn.pack(side="left")
        return sec

    def build_jog(self, parent):
        sec = W.Section(parent, "Jog", "Relative — available in safe mode",
                        compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._jogpad = W.JogPad(sec.body, self._do_jog)
        self._jogpad.pack(anchor="w")
        return sec

    def build_speed(self, parent):
        sec = W.Section(parent, "Speed", compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._speed = tk.IntVar(value=3)
        row = ttk.Frame(sec.body, style="Card.TFrame")
        row.pack(anchor="w")
        for s in (1, 2, 3, 4):
            ttk.Radiobutton(row, text=str(s), value=s, variable=self._speed,
                            style="Toolbutton",
                            command=self._apply_speed).pack(side="left",
                                                            padx=(0, T.PAD_S))
        ttk.Label(sec.body,
                  text="Internal moves (go-to, exposure, focus) reset speed "
                       "to 3.", style="Muted.TLabel", wraplength=200,
                  justify="left").pack(anchor="w", pady=(T.PAD_S, 0))
        return sec

    def build_home(self, parent):
        sec = W.Section(parent, "Home", compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._home_btn = ttk.Button(sec.body, text="Home Stage",
                                    style="TButton", command=self._do_home)
        self._home_btn.pack(fill="x")
        return sec

    # -------------------------------------------------------------- actions

    def _do_goto(self):
        kw = {}
        for axis, field in self._goto.items():
            v = field.get_float(None)
            if v is not None:
                kw[axis] = v
        if not kw:
            self.bridge.log("Go To: enter at least one axis", "warn")
            return
        self.bridge.start_op("goto_wait", label="Moving stage",
                             context="motion",
                             on_done=lambda r: self.bridge.log(
                                 "Arrived" if r.get("arrived") else
                                 "Move stopped"),
                             on_error=lambda m: self.bridge.log(m, "error"),
                             **kw)

    def _do_jog(self, axis: str, delta: float):
        self.bridge.call("jog", axis, delta, context="motion",
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _apply_speed(self):
        self.bridge.call("stepper_speed", int(self._speed.get()),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _do_home(self):
        self.bridge.start_op("home", label="Homing stage", context="motion",
                             on_done=lambda r: self.bridge.log(
                                 "Homed" if r.get("homed") else "Home failed"),
                             on_error=lambda m: self.bridge.log(m, "error"))

    # --------------------------------------------------------------- events

    def _on_state(self, st: dict):
        pos = st.get("pos", {})
        for axis in ("x", "y", "z"):
            self._pos[axis].set(fmt_um(pos.get(axis)))


def fmt_um(v):
    """Signed micron reading, or '--' for missing/NaN/non-numeric."""
    if v is None:
        return "--"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "--"
    if f != f:            # NaN
        return "--"
    return f"{f:+.1f}"
