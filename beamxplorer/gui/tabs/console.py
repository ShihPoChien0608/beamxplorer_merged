"""Console tab: the API-exploration surface.

A read-only IBM-Plex-Mono log of sent commands, responses, errors, log
lines and progress (state events off by default — they'd drown the log),
plus a raw command box that sends any command + JSON args straight through
`bridge.raw_call`. This is also where the sim's `simEstop` / `simDoor`
injectors are driven (they aren't in listCommands, but raw_call reaches
them).
"""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk

from .. import theme as T
from .. import widgets as W
from ._base import Tab

_MAX_LINES = 5000

_TAG_STYLE = {
    "call": (T.ORANGE, "→ "),
    "resp": (T.INK_SECONDARY, "← "),
    "error": (T.RED, "✗ "),
    "log": (T.INK_SECONDARY, "  "),
    "warn": (T.AMBER, "! "),
    "info": (T.MUTED, "  "),
    "progress": (T.MUTED, "· "),
    "system": (T.SLATE, "# "),
}


class ConsoleTab(Tab):
    def __init__(self, master, app):
        super().__init__(master, app)

        sec = W.Section(self, "Console",
                        "Command log and raw API calls")
        sec.pack(fill="both", expand=True)
        self._show_state = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec.header_right, text="Show state events",
                        variable=self._show_state, style="TCheckbutton"
                        ).pack(side="left")

        # ---- log view -----------------------------------------------------
        logwrap = ttk.Frame(sec.body, style="Card.TFrame")
        logwrap.pack(fill="both", expand=True)
        self.text = tk.Text(
            logwrap, height=18, wrap="none", bd=0, relief="flat",
            bg=T.GRAPHITE, fg=T.ON_DARK, insertbackground=T.ON_DARK,
            font=T.font("mono", T.FS_SM), padx=T.PAD, pady=T.PAD_S,
            state="disabled")
        scroll = ttk.Scrollbar(logwrap, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        for tag, (color, _prefix) in _TAG_STYLE.items():
            self.text.tag_configure(tag, foreground=color)

        # ---- raw command box ---------------------------------------------
        entry = ttk.Frame(sec.body, style="Card.TFrame")
        entry.pack(fill="x", pady=(T.PAD, 0))
        ttk.Label(entry, text="Command", style="Secondary.TLabel"
                  ).pack(side="left")
        self._cmd = ttk.Entry(entry, width=16, style="Mono.TEntry",
                              font=T.font("mono", T.FS_MD))
        self._cmd.pack(side="left", padx=(T.PAD_S, T.PAD))
        ttk.Label(entry, text="Args (JSON)", style="Secondary.TLabel"
                  ).pack(side="left")
        self._args = ttk.Entry(entry, style="Mono.TEntry",
                               font=T.font("mono", T.FS_MD))
        self._args.pack(side="left", fill="x", expand=True,
                        padx=(T.PAD_S, T.PAD))
        self._args.insert(0, "{}")
        send = ttk.Button(entry, text="Send", style="Accent.TButton",
                          command=self._send)
        send.pack(side="left")
        self._cmd.bind("<Return>", lambda e: self._send())
        self._args.bind("<Return>", lambda e: self._send())

        # quick sim injectors (handy offline; harmless on a real rig where
        # they simply return UNKNOWN_CMD)
        quick = ttk.Frame(sec.body, style="Card.TFrame")
        quick.pack(fill="x", pady=(T.PAD_S, 0))
        ttk.Label(quick, text="Sim inject:", style="Muted.TLabel"
                  ).pack(side="left")
        for label, cmd, args in [
                ("E-stop on", "simEstop", {"active": True}),
                ("E-stop off", "simEstop", {"active": False}),
                ("Door open", "simDoor", {"open": True}),
                ("Door close", "simDoor", {"open": False})]:
            ttk.Button(quick, text=label, style="Ghost.TButton",
                       command=lambda c=cmd, a=args: self.bridge.raw_call(c, a)
                       ).pack(side="left", padx=(T.PAD_S, 0))

        self.listen("log", self._on_log)
        self.listen("state", self._on_state)
        self._append("system", "Console ready. Type a command or use the "
                     "raw box; state events are hidden by default.")

    # ------------------------------------------------------------- logging

    def _on_log(self, ev: dict):
        level = ev.get("level", "info")
        self._append(level if level in _TAG_STYLE else "info",
                     ev.get("message", ""))

    def _on_state(self, st: dict):
        if not self._show_state.get():
            return
        pos = st.get("pos", {})
        self._append("progress",
                     f"state x={pos.get('x', 0):.1f} y={pos.get('y', 0):.1f} "
                     f"z={pos.get('z', 0):.1f} door={st.get('door')} "
                     f"exposing={st.get('exposing')}")

    def _append(self, tag: str, message: str):
        prefix = _TAG_STYLE.get(tag, (T.MUTED, "  "))[1]
        self.text.configure(state="normal")
        for line in str(message).splitlines() or [""]:
            self.text.insert("end", prefix + line + "\n", tag)
        # cap the buffer
        line_count = int(self.text.index("end-1c").split(".")[0])
        if line_count > _MAX_LINES:
            self.text.delete("1.0", f"{line_count - _MAX_LINES}.0")
        self.text.see("end")
        self.text.configure(state="disabled")

    # -------------------------------------------------------------- raw send

    def _send(self):
        cmd = self._cmd.get().strip()
        if not cmd:
            return
        raw = self._args.get().strip() or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("args must be a JSON object")
        except (json.JSONDecodeError, ValueError) as e:
            self._append("error", f"bad args JSON: {e}")
            return
        self.bridge.raw_call(cmd, args)
