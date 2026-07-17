"""Control tab: the camera view, with motion and telemetry around it.

One tab replacing the old DASHBOARD / MOTION / CAMERA three. It is
camera-centric because that is what the operator actually watches while
driving the rig: the live view is the big central panel and everything else
is a compact rail beside it, so jogging the stage no longer means tabbing
away from the picture of where the stage is going.

Layout::

    +-----------------------------------------------------------+
    | [STOP] [Abort]   X --   Y --   Z --                        |  pinned
    +------------------+---------------------+------------------+
    |  Go To           |                     |  Machine Status  |
    |  Jog             |     LIVE VIEW       |  Exposure        |
    |  Speed           |     (fills)         |  Focus           |
    |  Home            |                     |  Capture         |
    |                  |                     |  Machine         |
    |                  |                     |  Connection      |
    |  motion rail     |                     |  Safety          |
    |  (scrolls)       |                     |  (scrolls)       |
    +------------------+---------------------+------------------+

The strip is pinned OUTSIDE both rails and spans the full width. The rails
scroll; the strip cannot, which is the whole reason it is a separate row
rather than the top of the motion rail. STOP and Abort stay on screen at
980x680 — the window's minimum — with the rails scrolled to their bottom.
The connection state is the masthead's, above the notebook and visible on
every tab; the strip does not repeat it.

Position sits in the strip for two reasons: three big mono values side by side
are wider than a rail but free across the top, and it is the one reading you
want while jogging — i.e. while the rail under your cursor is scrolling.

A rail's HEIGHT is capped at :data:`_RAIL_MIN_H` and scrolls; its WIDTH grows
to fit its content from a :data:`_RAIL_W` floor, because it does not scroll
sideways and would otherwise hide content unreachably. See
:class:`~beamxplorer.gui.widgets.ScrollFrame`. The practical consequence is
that a rail can only ever be too WIDE for the window, never silently narrow —
and the tab's width budget at 980x680 is tight (~908 of 928 px), so a wider
rail section is taken out of the camera and fails tests/test_gui_layout.py.
"""

from __future__ import annotations

from tkinter import ttk

from .. import theme as T
from .. import widgets as W
from ._base import Tab
from .camera import CameraPanel
from .telemetry import TelemetryPanel
from .motion import MotionPanel

_RAIL_W = 240          # rail viewport width FLOOR. A rail grows to fit its
                       # content rather than clipping it, so widening a rail
                       # section steals from the camera — keep them narrow
                       # (label_width=70) or test_gui_layout fails at 980px.
_RAIL_MIN_H = 120      # rail viewport height floor — it expands to fill.


class ControlTab(Tab):
    def __init__(self, master, app):
        super().__init__(master, app)

        self.camera = CameraPanel(self)
        self.motion = MotionPanel(self)
        self.telemetry = TelemetryPanel(self)

        self._build_safety_strip()

        body = ttk.Frame(self, style="TFrame")
        body.pack(fill="both", expand=True, pady=(T.PAD, 0))

        self.left_rail = W.ScrollFrame(body, width=_RAIL_W,
                                       height=_RAIL_MIN_H)
        self.left_rail.pack(side="left", fill="y")

        centre = ttk.Frame(body, style="TFrame")
        centre.pack(side="left", fill="both", expand=True, padx=T.PAD_S)

        self.right_rail = W.ScrollFrame(body, width=_RAIL_W,
                                        height=_RAIL_MIN_H)
        self.right_rail.pack(side="left", fill="y")

        # centre: the reason for the layout
        self.camera.build_viewer(centre)

        # left rail: drive the stage
        self.motion.build_goto(self.left_rail.body)
        self.motion.build_jog(self.left_rail.body)
        self.motion.build_speed(self.left_rail.body)
        self.motion.build_home(self.left_rail.body)

        # right rail: what the camera and the machine are doing
        self.telemetry.build_status(self.right_rail.body)
        self.camera.build_exposure(self.right_rail.body)
        self.camera.build_focus(self.right_rail.body)
        self.camera.build_capture(self.right_rail.body)
        self.telemetry.build_machine(self.right_rail.body)
        self.telemetry.build_connection(self.right_rail.body)
        self.telemetry.build_safety(self.right_rail.body)

        # Wheel bindings are per-widget, so they go on after the content.
        self.left_rail.bind_wheel()
        self.right_rail.bind_wheel()

        self.telemetry.start_watchdog()

    # --------------------------------------------------------------- build

    def _build_safety_strip(self):
        """STOP / Abort / position. Pinned: never inside a rail.

        No connection chip here. The masthead already carries the connection
        state and the Connect button, it sits ABOVE the notebook so it is
        visible on every tab and can never scroll, and a second identical
        "(c) Connected  host:port . tcp" 130 px below it reads as a bug.
        """
        strip = ttk.Frame(self, style="Card.TFrame", padding=T.PAD)
        strip.pack(fill="x")
        self.safety_strip = strip

        self.motion.build_stop(strip)
        self.motion.build_position(strip)

    # ---- screenshot affordance: delegate to the panel that owns the view --
    def screenshot_prime(self):
        self.camera.screenshot_prime()
