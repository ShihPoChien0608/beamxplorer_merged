"""The merged Control tab: safety stays reachable, and the merge lost nothing.

DASHBOARD + MOTION + CAMERA became one camera-centric tab. A re-layout is
exactly the kind of change that silently drops behaviour — the wiring is
invisible in a screenshot, so a panel can look perfect and be dead. These
tests pin the parts that a re-layout breaks without telling you:

**Safety controls cannot be scrolled away.** The rails scroll; STOP, Abort and
the connection state must not be in them. This is structural rather than
cosmetic: a stop you have to find is not a stop, and at the 980x680 minimum
the rails DO overflow, so "it fits on my monitor" proves nothing.

**The recently-added camera behaviour survived.** Auto start-live + auto-
refresh on connect, and WASD/arrow stage jogging, were added just before the
merge and are the likeliest casualties.

**Listeners die with the tab.** `Bridge.on` has no unsubscribe and swallows
callback exceptions, so a leaked listener poking a destroyed widget fails
SILENTLY — the worst way to fail.
"""
from __future__ import annotations

import time

import pytest


def _tk_root(tk):
    """A Tk root, retrying a transient Tcl start-up failure (see
    test_autodraw_tab for the full story: Tk re-reads its theme scripts per
    root and that read intermittently fails under IO load)."""
    last = None
    for _ in range(4):
        try:
            return tk.Tk()
        except Exception as e:                      # noqa: BLE001 — re-raised
            last = e
            if "display" in str(e).lower():         # headless; nothing to retry
                pytest.skip(f"no Tk display: {e}")
            time.sleep(0.4)
    raise last


@pytest.fixture(scope="module")
def cockpit():
    """One withdrawn cockpit for the module (no mainloop; `root.update()`
    pumps it). No rig connection — these drive the tab's methods directly."""
    tk = pytest.importorskip("tkinter")
    root = _tk_root(tk)
    root.withdraw()
    from beamxplorer.gui import theme
    from beamxplorer.gui.app import CockpitApp
    theme.apply_ttk_style(root)
    app = CockpitApp(root, host="127.0.0.1", port=5760, transport="tcp",
                     autoconnect=False)
    root.update()
    yield app
    try:
        app.shutdown()
    except Exception:
        pass


@pytest.fixture
def tab(cockpit):
    return cockpit.tabs["CONTROL"]


def _is_descendant(widget, ancestor) -> bool:
    """True if `widget` sits anywhere under `ancestor` in the widget tree.
    Compares Tk widget paths, so it holds for any nesting depth."""
    w, a = str(widget), str(ancestor)
    return w == a or w.startswith(a + ".")


# ------------------------------------------------- the three tabs are one

def test_the_three_tabs_became_one(cockpit):
    names = list(cockpit.tabs)
    assert "CONTROL" in names
    for gone in ("DASHBOARD", "MOTION", "CAMERA"):
        assert gone not in names, f"{gone} should have merged into CONTROL"
    # the tabs that were NOT part of the merge are untouched
    for kept in ("QUEUE", "AUTODRAW", "CONSOLE"):
        assert kept in names
    assert cockpit.tabs["CONTROL"] is not None, "CONTROL failed to build"


def test_control_tab_is_camera_centric(tab):
    """The live view is the central panel, not a rail passenger."""
    assert not _is_descendant(tab.camera.canvas, tab.left_rail)
    assert not _is_descendant(tab.camera.canvas, tab.right_rail)


# --------------------------------------------------------------- safety

@pytest.mark.parametrize("name", ["_stop_btn", "_abort_btn"])
def test_stop_controls_are_not_inside_a_scrolling_rail(tab, name):
    btn = getattr(tab.motion, name)
    assert not _is_descendant(btn, tab.left_rail), f"{name} can be scrolled away"
    assert not _is_descendant(btn, tab.right_rail), f"{name} can be scrolled away"
    assert _is_descendant(btn, tab.safety_strip)


def test_connection_state_is_always_visible(cockpit):
    """It lives in the masthead, ABOVE the notebook — so it is on screen for
    every tab and cannot be scrolled, and the Control tab does not repeat it.

    Asserting "outside the notebook" rather than "in the masthead" is the
    point: anything inside `nb` is one tab-switch from invisible."""
    for key in ("conn_dot", "conn_text", "endpoint", "connect_btn"):
        w = cockpit._mh[key]
        assert not _is_descendant(w, cockpit.nb), (
            f"masthead {key} moved inside the notebook; connection state is "
            f"no longer visible from every tab")
        assert _is_descendant(w, cockpit._masthead_bar)


def _all_text(widget):
    """Every `text` option in a widget subtree, at any depth."""
    out = []
    try:
        if "text" in widget.keys():
            out.append(str(widget.cget("text")))
    except Exception:
        pass
    for child in widget.winfo_children():
        out.extend(_all_text(child))
    return out


def test_control_tab_does_not_duplicate_the_masthead_connection_state(tab):
    """Two identical '(c) Connected  host:port . tcp' readouts 130 px apart
    read as a bug. The masthead is the one."""
    texts = _all_text(tab.safety_strip)
    assert texts, "strip has no labelled widgets at all — did it get emptied?"
    for t in texts:
        assert "Connected" not in t and "Offline" not in t, (
            f"strip repeats the masthead's connection state: {t!r}")


def test_position_readout_is_pinned_too(tab):
    """Position rides in the strip: it is what you watch while jogging, i.e.
    while the rail under the cursor is scrolling."""
    for axis in ("x", "y", "z"):
        assert _is_descendant(tab.motion._pos[axis], tab.safety_strip)


def test_stop_routes_through_the_bridge_quick_lane(tab, monkeypatch):
    """STOP/Abort must never queue behind a long op — that is the whole point
    of the quick lane, and a re-layout that rebinds them to `start_op` would
    look identical."""
    calls = []
    monkeypatch.setattr(tab.bridge, "call",
                        lambda method, *a, **k: calls.append(method))
    monkeypatch.setattr(tab.bridge, "start_op",
                        lambda *a, **k: pytest.fail("STOP used the long lane"))
    tab.motion._stop_btn.invoke()
    tab.motion._abort_btn.invoke()
    assert calls == ["stop_stage", "abort_expose"]


def test_estop_banner_still_wired_to_the_app(cockpit):
    """The banner is app-level chrome, above the notebook — the merge must not
    have moved it into the tab.

    NB `winfo_ismapped()` is 0 for everything under a withdrawn toplevel, so
    it cannot answer this; `winfo_manager()` reports the geometry manager and
    is empty exactly when the widget is not packed."""
    cockpit._on_estop({"event": "estop"})
    cockpit.root.update_idletasks()
    assert cockpit.banner.winfo_manager() == "pack"
    cockpit.set_estop_banner(False)
    cockpit.root.update_idletasks()
    assert cockpit.banner.winfo_manager() == ""


# ------------------------------------------- capabilities kept by the merge

def test_camera_autostarts_live_and_refresh_on_connect(tab):
    """Added just before the merge, and easy to lose: connecting must start
    live AND auto-refresh with no clicks."""
    tab.camera._live = False
    tab.camera._poll_pending = False
    tab.camera._autostart_live()
    assert tab.camera._live
    assert tab.camera._poll_pending
    assert tab.camera._live_btn.cget("text") == "Stop Live"
    assert tab.camera._poll_btn.cget("text") == "Stop refresh"


def test_wasd_and_arrows_are_bound_on_the_camera_canvas(tab):
    """Bound on the CANVAS, never bind_all: these letters drive the rig, and
    the AutoDraw workbench binds the same ones to pan its view.

    Tk normalises the sequences it was given (`<Key-w>` -> `w`, `<Up>` ->
    `<Key-Up>`), so match on the normalised forms.
    """
    bound = set(tab.camera.canvas.bind())
    for seq in ("w", "a", "s", "d",
                "<Key-Up>", "<Key-Down>", "<Key-Left>", "<Key-Right>"):
        assert seq in bound, f"{seq} lost its stage-jog binding"


def test_wasd_jog_uses_the_stage_step_field(tab, monkeypatch):
    calls = []
    monkeypatch.setattr(tab.bridge, "connected", True, raising=False)
    monkeypatch.setattr(tab.bridge, "call",
                        lambda m, *a, **k: calls.append((m, a)))
    tab.camera._step.set("250")
    tab.camera._jog_stage("x", +1)
    assert calls == [("jog", ("x", 250.0))]


def test_wasd_jog_falls_back_when_the_step_field_is_junk(tab, monkeypatch):
    calls = []
    monkeypatch.setattr(tab.bridge, "connected", True, raising=False)
    monkeypatch.setattr(tab.bridge, "call",
                        lambda m, *a, **k: calls.append((m, a)))
    tab.camera._step.set("banana")
    tab.camera._jog_stage("y", -1)
    assert calls == [("jog", ("y", -50.0))]


def test_long_ops_still_gate_through_start_op(tab, monkeypatch):
    """Go To and Home are single-slot async ops; the merge must not have
    demoted them to plain calls (which would bypass the busy mirror)."""
    ops = []
    monkeypatch.setattr(tab.bridge, "start_op",
                        lambda method, *a, **k: ops.append(method))
    tab.motion._goto["x"].set("10")
    tab.motion._do_goto()
    tab.motion._do_home()
    assert ops == ["goto_wait", "home"]


def test_screenshot_prime_survives_on_the_merged_tab(tab, monkeypatch):
    seen = []
    monkeypatch.setattr(tab.bridge, "call",
                        lambda m, *a, **k: seen.append(m))
    tab.screenshot_prime()
    assert seen == ["start_live"]


def test_every_capability_of_the_three_old_tabs_is_present(tab):
    """A checklist, deliberately dumb: the merge is a re-layout, not a cut.
    Each entry is a control that existed on DASHBOARD, MOTION or CAMERA."""
    for owner, attr in [
        # motion
        (tab.motion, "_goto"), (tab.motion, "_jogpad"), (tab.motion, "_speed"),
        (tab.motion, "_home_btn"), (tab.motion, "_stop_btn"),
        (tab.motion, "_pos"),
        # camera
        (tab.camera, "canvas"), (tab.camera, "_live_btn"),
        (tab.camera, "_poll_btn"), (tab.camera, "_zoom_var"),
        (tab.camera, "_ds_var"), (tab.camera, "_step"), (tab.camera, "_exp"),
        (tab.camera, "_gain"), (tab.camera, "_focus_val"),
        (tab.camera, "_fps_chip"),
        # dashboard/telemetry
        (tab.telemetry, "_chips"), (tab.telemetry, "_machine_lines"),
        (tab.telemetry, "_safe_chip"), (tab.telemetry, "_host"),
        (tab.telemetry, "_port"), (tab.telemetry, "_transport"),
        (tab.telemetry, "_connect_btn"),
    ]:
        assert hasattr(owner, attr), f"{type(owner).__name__}.{attr} lost"


def test_telemetry_chips_and_position_react_to_one_state_event(tab):
    """One `state` event must feed both panels — they used to be separate
    tabs with separate listeners."""
    tab.telemetry._on_state({"connected": True, "homed": True,
                             "door": "closed", "exposing": False,
                             "wavelength": 405, "safeMode": False})
    tab.motion._on_state({"pos": {"x": 12.0, "y": -3.5, "z": 0.0}})
    assert tab.telemetry._chips["connected"]._label.cget("text") == "CONNECTED"
    assert tab.telemetry._chips["door"]._label.cget("text") == "DOOR CLOSED"
    assert tab.motion._pos["x"]._value.cget("text") == "+12.0"
    assert tab.motion._pos["y"]._value.cget("text") == "-3.5"


@pytest.mark.parametrize("value,shown", [
    (None, "--"), ("nope", "--"), (float("nan"), "--"), (1.25, "+1.2"),
])
def test_position_formatting_handles_missing_and_nan(value, shown):
    from beamxplorer.gui.tabs.motion import fmt_um
    assert fmt_um(value) == shown


# ------------------------------------------------------ listener teardown

def test_listeners_stop_firing_once_the_tab_is_destroyed(cockpit):
    """`Bridge.on` has no unsubscribe and swallows exceptions, so a leaked
    listener does not crash — it silently pokes dead widgets forever. The
    Tab guard is what makes teardown clean."""
    tk = pytest.importorskip("tkinter")
    from beamxplorer.gui.tabs._base import Tab

    holder = tk.Frame(cockpit.root)
    seen = []

    class _Probe(Tab):
        def __init__(self, master, app):
            super().__init__(master, app)
            self.listen("state", lambda st: seen.append(st))

    probe = _Probe(holder, cockpit)
    cockpit.bridge._emit_local("state", {"n": 1})
    assert seen == [{"n": 1}], "listener never fired while alive"

    probe.destroy()
    cockpit.root.update_idletasks()
    cockpit.bridge._emit_local("state", {"n": 2})
    assert seen == [{"n": 1}], "listener still firing after destroy"
    holder.destroy()
