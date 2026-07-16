"""Motion tab: live position, goto form, jog pad, home, speed, and STOP.

STOP is a double-height danger button that is NEVER disabled — it routes
through the bridge quick lane so it can't queue behind a running move. Jog
stays available in safe mode (recovery), per API.md.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme as T
from .. import widgets as W
from ._base import Tab


class MotionTab(Tab):
    def __init__(self, master, app):
        super().__init__(master, app)

        left = ttk.Frame(self, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(self, style="TFrame")
        right.pack(side="left", fill="y", padx=(T.PAD_L, 0))

        self._build_position(left)
        self._build_goto(left)
        self._build_jog(left)
        self._build_stop(right)
        self._build_speed(right)
        self._build_home(right)

        self.listen("state", self._on_state)

    # --------------------------------------------------------------- build

    def _build_position(self, parent):
        sec = W.Section(parent, "Position")
        sec.pack(fill="x")
        row = ttk.Frame(sec.body, style="Card.TFrame")
        row.pack(fill="x")
        self._pos = {}
        for axis in ("x", "y", "z"):
            mv = W.MonoValue(row, axis, "--", "µm", big=True)
            mv.pack(side="left", padx=(0, T.PAD_XL))
            self._pos[axis] = mv

    def _build_goto(self, parent):
        sec = W.Section(parent, "Go To",
                        "Absolute move — blank axis holds position")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._goto = {}
        for axis in ("x", "y", "z"):
            f = W.LabeledField(sec.body, f"{axis.upper()} target", unit="µm",
                               width=12)
            f.pack(fill="x")
            self._goto[axis] = f
        btns = ttk.Frame(sec.body, style="Card.TFrame")
        btns.pack(fill="x", pady=(T.PAD, 0))
        self._goto_btn = ttk.Button(btns, text="Move", style="Accent.TButton",
                                    command=self._do_goto)
        self._goto_btn.pack(side="left")

    def _build_jog(self, parent):
        sec = W.Section(parent, "Jog",
                        "Relative moves — available in safe mode for recovery")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._jogpad = W.JogPad(sec.body, self._do_jog)
        self._jogpad.pack(anchor="w")

    def _build_stop(self, parent):
        sec = W.Section(parent, "Stop")
        sec.pack(fill="x")
        btn = ttk.Button(sec.body, text="STOP", style="Danger.TButton",
                         command=self.bridge.stop_stage)
        btn.pack(fill="x", ipady=T.PAD)
        ttk.Label(sec.body, text="Halts X and Y immediately. Always enabled.",
                  style="Muted.TLabel", wraplength=200, justify="left"
                  ).pack(anchor="w", pady=(T.PAD_S, 0))

    def _build_speed(self, parent):
        sec = W.Section(parent, "Speed")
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

    def _build_home(self, parent):
        sec = W.Section(parent, "Home")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._home_btn = ttk.Button(sec.body, text="Home Stage",
                                    style="TButton", command=self._do_home)
        self._home_btn.pack(fill="x")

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
            v = pos.get(axis)
            self._pos[axis].set(_fmt_um(v))


def _fmt_um(v):
    try:
        f = float(v)
        if f != f:
            return "--"
        return f"{f:+.1f}"
    except (TypeError, ValueError):
        return "--"
