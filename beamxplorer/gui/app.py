"""The cockpit root window: masthead, e-stop banner, notebook, status bar.

`CockpitApp` owns the Tk root and the :class:`~beamxplorer.gui.bridge.Bridge`
(the only thing allowed to touch the SDK). Tabs are thin views that read the
bridge and render; all cross-thread marshalling is the bridge's job.

Construction order matters: DPI awareness and the ttk theme are set by the
caller (__main__) BEFORE this builds any widget.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional

from . import theme as T
from . import widgets as W
from .bridge import Bridge
from .tabs import control, jobqueue, autodraw_tab, console


_TABS = [
    ("CONTROL", control.ControlTab),
    ("QUEUE", jobqueue.QueueTab),
    ("AUTODRAW", autodraw_tab.AutoDrawTab),
    ("CONSOLE", console.ConsoleTab),
]


class CockpitApp:
    def __init__(self, root: tk.Tk, host: str = "127.0.0.1",
                 port: Optional[int] = None, transport: str = "tcp",
                 autoconnect: bool = False):
        self.root = root
        self.bridge = Bridge(host=host, port=port, transport=transport)
        self.host = host
        self.port = port
        self.transport = transport
        self._estop_active = False

        # Persist failures before anything can fail. Chiefly this hooks Tk's
        # report_callback_exception: without it, an exception in ANY widget
        # callback is swallowed by Tk and printed to a stderr that a windowed
        # app launched from run.bat does not have.
        try:
            from .. import errorlog
            self.error_log_path = errorlog.install(root)
        except Exception:
            self.error_log_path = None

        root.title("NANYTE BEAM — Cockpit")
        root.configure(bg=T.BG)
        root.minsize(980, 680)
        # Open sized to the screen resolution (≈90%, centred, capped), so the
        # workbench/canvas gets real estate on big monitors and still fits small.
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            w = max(980, min(int(sw * 0.9), 2200))
            h = max(680, min(int(sh * 0.9), 1300))
            root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        except Exception:
            pass
        W.set_window_icon(root)

        self._build_masthead()
        self._build_banner()
        self._build_notebook()
        self._build_statusbar()

        # Bridge listeners → shell chrome.
        self.bridge.on("connection", self._on_connection)
        self.bridge.on("state", self._on_state)
        self.bridge.on("estop", self._on_estop)
        self.bridge.on("op", self._on_op)
        self.bridge.on("log", lambda ev: None)   # console tab handles logs

        # Start the Tk-side pump that drains the reader-thread queue.
        self.bridge.start_pump(root)

        root.protocol("WM_DELETE_WINDOW", self.shutdown)
        if autoconnect:
            root.after(150, self.toggle_connect)

    # ----------------------------------------------------------- shell UI

    def _build_masthead(self) -> None:
        bar, handles = W.build_masthead(self.root, self.toggle_connect)
        bar.pack(fill="x")
        self._masthead_bar = bar
        self._mh = handles
        self._update_endpoint()

    def _build_banner(self) -> None:
        self.banner = tk.Frame(self.root, bg=T.RED_BANNER)
        inner = tk.Frame(self.banner, bg=T.RED_BANNER)
        inner.pack(fill="x", padx=T.PAD_XL, pady=T.PAD)
        tk.Label(inner, text="E-STOP ACTIVE — MOTION AND EMISSION LOCKED",
                 bg=T.RED_BANNER, fg=T.ON_DARK,
                 font=T.font("bold", T.FS_MD)).pack(side="left")
        self._ack_btn = ttk.Button(inner, text="Acknowledge",
                                    style="TButton", command=self._acknowledge)
        self._ack_btn.pack(side="right")
        # not packed until an e-stop fires

    def _build_notebook(self) -> None:
        container = ttk.Frame(self.root, style="TFrame")
        container.pack(fill="both", expand=True, padx=T.PAD_L,
                       pady=(T.PAD_L, T.PAD))
        self.nb = ttk.Notebook(container)
        self.nb.pack(fill="both", expand=True)
        self.tabs = {}
        for name, cls in _TABS:
            # PAD, not PAD_L: `container` already insets the notebook by PAD_L,
            # and 32 px of chrome per side is real estate a tab needs back at
            # the 980 px minimum width (tests/test_gui_layout.py).
            frame = ttk.Frame(self.nb, style="TFrame", padding=T.PAD)
            self.nb.add(frame, text=name)
            try:
                view = cls(frame, self)
                view.pack(fill="both", expand=True)
            except Exception as e:      # a tab must never kill the shell
                view = None
                ttk.Label(frame, text=f"{name} failed to build: {e}",
                          style="Muted.TLabel").pack(anchor="w")
            self.tabs[name] = view

    def _build_statusbar(self) -> None:
        bar = tk.Frame(self.root, bg=T.SLATE)
        bar.pack(fill="x", side="bottom")
        inner = tk.Frame(bar, bg=T.SLATE)
        inner.pack(fill="x", padx=T.PAD_L, pady=T.PAD_S)

        self._op_label = tk.Label(inner, text="Idle", bg=T.SLATE,
                                  fg=T.ON_DARK, font=T.font("mono", T.FS_SM))
        self._op_label.pack(side="left")
        self._progress = ttk.Progressbar(
            inner, style="Brand.Horizontal.TProgressbar",
            mode="determinate", length=180, maximum=100)
        self._cancel_btn = ttk.Button(inner, text="Cancel",
                                      style="Ghost.TButton",
                                      command=self.bridge.cancel_active)

        # right side: mode chips
        self._safe_chip = tk.Label(inner, text="● SAFE MODE OFF", bg=T.SLATE,
                                   fg=T.ON_DARK_MUTED,
                                   font=T.font("mono", T.FS_SM))
        self._safe_chip.pack(side="right")
        self._emit_chip = tk.Label(inner, text="● EXPOSE READY", bg=T.SLATE,
                                   fg=T.ON_DARK_MUTED,
                                   font=T.font("mono", T.FS_SM))
        self._emit_chip.pack(side="right", padx=(0, T.PAD_L))

    # -------------------------------------------------------- connection

    def toggle_connect(self) -> None:
        if self.bridge.connected:
            self.bridge.disconnect()
        else:
            self.bridge.connect()

    def _update_endpoint(self) -> None:
        port = self.port if self.port is not None else (
            5761 if self.transport == "ws" else 5760)
        self._mh["endpoint"].configure(
            text=f"{self.host}:{port} · {self.transport}")

    def _on_connection(self, ev: dict) -> None:
        ok = ev.get("connected", False)
        self._mh["conn_dot"].configure(fg=T.GREEN if ok else T.MUTED)
        self._mh["conn_text"].configure(text="Connected" if ok else "Offline")
        self._mh["connect_btn"].configure(
            text="Disconnect" if ok else "Connect")
        if not ok and ev.get("error"):
            self._op_label.configure(text=f"Connect failed: {ev['error']}")

    def _on_state(self, st: dict) -> None:
        safe = st.get("safeMode", self._estop_active)
        self._safe_chip.configure(
            text="● SAFE MODE ON" if safe else "● SAFE MODE OFF",
            fg=T.RED if safe else T.ON_DARK_MUTED)
        exposing = st.get("exposing", False)
        self._emit_chip.configure(
            text="● EXPOSING" if exposing else "● EXPOSE READY",
            fg=T.ORANGE if exposing else T.ON_DARK_MUTED)

    def _on_estop(self, ev: dict) -> None:
        self.set_estop_banner(True)

    def set_estop_banner(self, active: bool) -> None:
        self._estop_active = active
        if active:
            self.banner.pack(fill="x", after=self._masthead_bar)
            self._safe_chip.configure(text="● SAFE MODE ON", fg=T.RED)
        else:
            self.banner.pack_forget()
            self._safe_chip.configure(text="● SAFE MODE OFF",
                                      fg=T.ON_DARK_MUTED)

    def _acknowledge(self) -> None:
        st = self.bridge.last_state or {}
        door = st.get("door", "unknown")
        if not W.confirm(
                self.root, "Acknowledge E-Stop",
                "Clear safe mode and re-arm motion? The hardware interlock "
                "still gates the laser independently.",
                detail_lines=[f"door         {door}",
                              f"controller   {'connected' if st.get('connected') else 'disconnected'}"],
                ok_text="Acknowledge", danger=True):
            return
        self.bridge.acknowledge_estop(self._on_ack_result)

    def _on_ack_result(self, ok: bool, err: Optional[str]) -> None:
        if ok:
            self.set_estop_banner(False)
        elif err:
            self._op_label.configure(text=f"Acknowledge refused: {err}")

    # -------------------------------------------------------------- ops

    def _on_op(self, ev: dict) -> None:
        """Active long-op state → status bar progress + Cancel."""
        active = ev.get("active", False)
        if active:
            self._op_label.configure(text=ev.get("label", "Working…"))
            pct = ev.get("percent")
            if pct is None:
                self._progress.configure(mode="indeterminate")
                self._progress.pack(side="left", padx=(T.PAD_L, T.PAD))
                try:
                    self._progress.start(12)
                except tk.TclError:
                    pass
            else:
                self._progress.configure(mode="determinate", value=pct)
                self._progress.pack(side="left", padx=(T.PAD_L, T.PAD))
            self._cancel_btn.pack(side="left")
        else:
            try:
                self._progress.stop()
            except tk.TclError:
                pass
            self._progress.pack_forget()
            self._cancel_btn.pack_forget()
            self._op_label.configure(text=ev.get("label", "Idle"))

    # ---------------------------------------------------------- lifecycle

    def shutdown(self) -> None:
        try:
            self.bridge.shutdown()
        finally:
            self.root.destroy()
