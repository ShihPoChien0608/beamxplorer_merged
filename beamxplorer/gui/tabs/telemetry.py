"""Telemetry panel: machine status chips, capabilities/license, safety, and
the connection form.

Mounted by :mod:`beamxplorer.gui.tabs.control`. Reads the bridge's coalesced
5 Hz `state` events plus one-shot capability / license reads. No SDK calls
happen here directly — everything routes through the bridge's worker lanes.

The position and fps readouts this panel used to carry are gone, not lost:
they were a second rendering of what the motion panel's Position and the
camera's fps chip already show, and the merge left one of each.
"""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from .. import theme as T
from .. import widgets as W
from ._base import Panel


class TelemetryPanel(Panel):
    def __init__(self, host):
        super().__init__(host)
        self._last_state_ts = 0.0

        self.listen("state", self._on_state)
        self.listen("connection", self._on_connection)
        self.listen("estop", lambda ev: self._flash_safe(True))

    def start_watchdog(self):
        """Stale watchdog: no state event within 3 s -> grey the chips.
        Started by the tab once the chips exist."""
        self._watchdog()

    # --------------------------------------------------------------- build

    def build_status(self, parent):
        sec = W.Section(parent, "Machine Status", compact=True)
        sec.pack(fill="x")
        grid = ttk.Frame(sec.body, style="Card.TFrame")
        grid.pack(fill="x")
        self._chips = {}
        specs = [("connected", "CONNECTED"), ("homed", "HOMED"),
                 ("door", "DOOR —"), ("exposing", "IDLE"),
                 ("wavelength", "λ —"), ("wf", "WF —")]
        for i, (key, label) in enumerate(specs):
            chip = W.Chip(grid, text=label, color=T.MUTED)
            chip.grid(row=i // 2, column=i % 2, sticky="w",
                      padx=(0, T.PAD_L), pady=T.PAD_S)
            self._chips[key] = chip
        return sec

    def build_connection(self, parent):
        sec = W.Section(parent, "Connection", compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._host = W.LabeledField(sec.body, "Host", initial=self.app.host,
                                    width=13, mono=True, label_width=70)
        self._host.pack(fill="x")
        default_port = self.app.port or (
            5761 if self.app.transport == "ws" else 5760)
        self._port = W.LabeledField(sec.body, "Port",
                                    initial=str(default_port), width=8,
                                    label_width=70)
        self._port.pack(fill="x")

        trow = ttk.Frame(sec.body, style="Card.TFrame")
        trow.pack(fill="x", pady=(T.PAD_S, 0))
        trow.columnconfigure(0, minsize=70)
        ttk.Label(trow, text="Transport", style="Secondary.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        self._transport = tk.StringVar(value=self.app.transport)
        tcombo = ttk.Combobox(trow, textvariable=self._transport, width=8,
                              state="readonly", values=("tcp", "ws"))
        tcombo.grid(row=0, column=1, sticky="w")
        tcombo.bind("<<ComboboxSelected>>", self._on_transport_change)

        btns = ttk.Frame(sec.body, style="Card.TFrame")
        btns.pack(fill="x", pady=(T.PAD, 0))
        self._connect_btn = ttk.Button(btns, text="Connect",
                                       style="Accent.TButton",
                                       command=self._toggle)
        self._connect_btn.pack(side="left")
        return sec

    def build_machine(self, parent):
        sec = W.Section(parent, "Machine", compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._machine_lines = {}
        for key, label in [("hwRev", "Revision"), ("license", "License"),
                           ("wf", "Write field"), ("wfLimit", "WF limit"),
                           ("expose", "Emission")]:
            row = ttk.Frame(sec.body, style="Card.TFrame")
            row.pack(fill="x", pady=1)
            row.columnconfigure(0, minsize=75)
            ttk.Label(row, text=label, style="Secondary.TLabel"
                      ).grid(row=0, column=0, sticky="w")
            val = ttk.Label(row, text="—", style="Mono.TLabel")
            val.grid(row=0, column=1, sticky="w")
            self._machine_lines[key] = val
        # Writefield validity: the ACTUAL writeFieldx/writeField (get_mag_settings)
        # vs the maxWriteField cap (capabilities). Mirrors the app's slicer gate
        # (DataHandle.maxWriteField) — over the cap => the slicer refuses and
        # NOTHING can slice or expose, which is otherwise invisible here.
        self._wf_cur = None
        self._wf_max = None
        return sec

    def build_safety(self, parent):
        sec = W.Section(parent, "Safety", compact=True)
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._safe_chip = sec.add_chip("safe", "SAFE MODE OFF", T.GREEN)
        note = ttk.Label(
            sec.body,
            text="STOP is always available above the view. The hardware "
                 "door interlock is the primary laser safety.",
            style="Muted.TLabel", wraplength=200, justify="left")
        note.pack(anchor="w")
        return sec

    # -------------------------------------------------------------- events

    def _on_state(self, st: dict):
        self._last_state_ts = time.time()
        self._set_chip("connected", st.get("connected"),
                       on="CONNECTED", off="OFFLINE")
        self._set_chip("homed", st.get("homed"), on="HOMED", off="NOT HOMED")
        door = st.get("door", "unknown")
        self._chips["door"].set(text=f"DOOR {door.upper()}",
                                color=T.GREEN if door == "closed" else T.AMBER)
        exposing = st.get("exposing", False)
        cur, tot = st.get("currentWF", -1), st.get("totalWF", -1)
        self._chips["exposing"].set(
            text="EXPOSING" if exposing else "IDLE",
            color=T.ORANGE if exposing else T.MUTED)
        if exposing and tot and tot > 0:
            self._chips["wf"].set(text=f"WF {cur}/{tot}", color=T.ORANGE)
        else:
            self._chips["wf"].set(text="WF —", color=T.MUTED)
        wl = st.get("wavelength", "—")
        self._chips["wavelength"].set(text=f"λ {wl} nm", color=T.INK_SECONDARY)

        self._flash_safe(st.get("safeMode", False))

    def _on_connection(self, ev: dict):
        ok = ev.get("connected", False)
        self._connect_btn.configure(text="Disconnect" if ok else "Connect")
        caps = ev.get("capabilities")
        if caps:
            self._machine_lines["hwRev"].configure(text=caps.get("hwRev", "—"))
            wf = caps.get("maxWriteField")
            if wf:
                self._wf_max = (wf[0], wf[1])
                self._machine_lines["wfLimit"].configure(
                    text=f"{wf[0]:g} × {wf[1]:g} µm", foreground=T.MUTED)
                self._apply_wf()
            self._machine_lines["expose"].configure(
                text="enabled" if caps.get("allowExpose") else "disabled",
                foreground=T.GREEN if caps.get("allowExpose") else T.RED)
            self.bridge.call("get_license", log_call=False,
                             on_result=self._show_license)
            self.bridge.call("get_mag_settings", log_call=False,
                             on_result=self._show_writefield)
        if not ok:
            self._wf_cur = None
            self._wf_max = None
            for v in self._machine_lines.values():
                v.configure(text="—", foreground=T.INK)

    def _show_license(self, lic: dict):
        name = lic.get("name", "—")
        code = lic.get("code", "")
        self._machine_lines["license"].configure(text=f"{name} ({code})")

    def _show_writefield(self, ms: dict):
        f = (ms or {}).get("fields", {}) or {}
        cx, cy = f.get("writeFieldx"), f.get("writeField")
        if not isinstance(cx, (int, float)) or not isinstance(cy, (int, float)):
            return
        self._wf_cur = (float(cx), float(cy))
        self._apply_wf()

    def _apply_wf(self):
        # Show the configured writefield; flag red when either axis exceeds the
        # maxWriteField cap (the slicer would refuse — same rule as the app).
        if self._wf_cur is None:
            return
        cx, cy = self._wf_cur
        over_axes, note = [], ""
        if self._wf_max is not None:
            mx, my = self._wf_max
            if cx > mx:
                over_axes.append("X")
            if cy > my:
                over_axes.append("Y")
            if over_axes:
                note = "  · " + "/".join(over_axes) + " over"
        self._machine_lines["wf"].configure(
            text=f"{cx:g} × {cy:g} µm{note}",
            foreground=T.RED if over_axes else T.INK)

    def _flash_safe(self, safe: bool):
        if safe:
            self._safe_chip.set(text="SAFE MODE ON", color=T.RED,
                                text_color=T.RED)
        else:
            self._safe_chip.set(text="SAFE MODE OFF", color=T.GREEN,
                                text_color=T.INK_SECONDARY)

    def _set_chip(self, key: str, value, on: str, off: str):
        self._chips[key].set(text=on if value else off,
                             color=T.GREEN if value else T.MUTED)

    # ----------------------------------------------------------- controls

    def _toggle(self):
        # push the form values into the bridge before (re)connecting
        if not self.bridge.connected:
            self.bridge.host = self._host.get() or "127.0.0.1"
            try:
                self.bridge.port = int(self._port.get())
            except ValueError:
                self.bridge.port = None
            self.bridge.transport = self._transport.get()
            self.app.host = self.bridge.host
            self.app.port = self.bridge.port
            self.app.transport = self.bridge.transport
            self.app._update_endpoint()
        self.app.toggle_connect()

    def _on_transport_change(self, _e=None):
        # swap the default port placeholder when transport flips
        cur = self._port.get()
        if cur in ("5760", "5761", ""):
            self._port.set("5761" if self._transport.get() == "ws" else "5760")

    def _watchdog(self):
        if self.bridge.connected and self._last_state_ts:
            if time.time() - self._last_state_ts > 3.0:
                for key in ("connected", "homed", "door", "exposing"):
                    self._chips[key].set(color=T.MUTED)
        self.after_alive(1000, self._watchdog)
