"""Shared base for cockpit tabs and the panels they compose."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import widgets as W


class Tab(ttk.Frame):
    """Common base: holds the app + bridge, and subscribes to bridge topics
    for this tab's lifetime — and no longer.

    ``listen`` matters more than it looks. ``Bridge.on`` has no unsubscribe:
    a callback registered by a tab outlives the widgets it renders into, and
    the bridge swallows the exceptions raised when a dead widget is poked, so
    a leaked listener fails SILENTLY rather than loudly. The guard here drops
    delivery once the tab is destroyed, which is what makes a tab safe to
    tear down and rebuild.
    """

    def __init__(self, master, app):
        super().__init__(master, style="TFrame")
        self.app = app
        self.bridge = app.bridge
        self._alive = True
        self.bind("<Destroy>", self._on_destroy)

    def _on_destroy(self, event) -> None:
        # Fires for this frame only (Tk delivers <Destroy> per widget), but
        # the identity check costs nothing and documents the intent.
        if event.widget is self:
            self._alive = False

    def listen(self, topic: str, cb) -> None:
        """Subscribe to a bridge topic until this tab is destroyed."""
        def guarded(payload, _cb=cb):
            if self._alive:
                _cb(payload)
        self.bridge.on(topic, guarded)

    def after_alive(self, ms: int, fn) -> None:
        """``after`` that stops rescheduling once the tab is gone (a polling
        loop on a destroyed widget raises TclError out of the Tk callback)."""
        if not self._alive:
            return
        try:
            self.after(ms, fn)
        except tk.TclError:
            pass


class Panel:
    """A group of related sections, mounted into whatever container the tab
    hands it.

    Deliberately NOT a widget. The merged Control tab puts one panel's
    sections in different columns — the camera's viewer goes in the centre
    while its exposure/focus controls go in a side rail — which a single
    frame per panel cannot express. Panels therefore build INTO a parent and
    borrow the host tab's guarded ``listen``.
    """

    def __init__(self, host: Tab):
        self.host = host
        self.app = host.app
        self.bridge = host.bridge

    def listen(self, topic: str, cb) -> None:
        self.host.listen(topic, cb)

    def after_alive(self, ms: int, fn) -> None:
        self.host.after_alive(ms, fn)


class Placeholder(Tab):
    """A 'coming soon' card for tabs not yet implemented in this batch."""

    def __init__(self, master, app, title: str, note: str = ""):
        super().__init__(master, app)
        sec = W.Section(self, title, subtitle=note or "Not yet wired")
        sec.pack(fill="both", expand=True)
        ttk.Label(sec.body, text="This panel is under construction.",
                  style="Muted.TLabel").pack(anchor="w")
