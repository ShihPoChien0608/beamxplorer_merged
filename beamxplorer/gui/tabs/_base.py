"""Shared base for cockpit tabs."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme as T
from .. import widgets as W


class Tab(ttk.Frame):
    """Common base: holds the app + bridge and a scrollable-free column."""

    def __init__(self, master, app):
        super().__init__(master, style="TFrame")
        self.app = app
        self.bridge = app.bridge

    # convenience: subscribe to a bridge topic for this tab's lifetime
    def listen(self, topic: str, cb) -> None:
        self.bridge.on(topic, cb)


class Placeholder(Tab):
    """A 'coming soon' card for tabs not yet implemented in this batch."""

    def __init__(self, master, app, title: str, note: str = ""):
        super().__init__(master, app)
        sec = W.Section(self, title, subtitle=note or "Not yet wired")
        sec.pack(fill="both", expand=True)
        ttk.Label(sec.body, text="This panel is under construction.",
                  style="Muted.TLabel").pack(anchor="w")
