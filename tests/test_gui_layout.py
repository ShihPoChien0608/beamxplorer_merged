"""The cockpit fits the screens it claims to: 1920x1080 and the 980x680 floor.

`app.py` opens at ~90% of the screen and sets `minsize(980, 680)`. The WINDOW
honouring a size proves nothing about the CONTENT: Tk hands a frame the space
that is left and simply cuts off whatever does not fit, with no scrollbar and
no error. A tab can be a third off the bottom of the screen and look, in a
screenshot of the top two thirds, completely fine.

So the measurement here is `winfo_reqwidth/reqheight` (what the tab needs)
against `winfo_width/height` (what it got). req > got IS the clip.

Two things this file has to do that look odd:

* **The window is mapped** (`deiconify`). A withdrawn toplevel never receives
  a ConfigureNotify, so `geometry()` does not propagate and every unselected
  notebook page reports 1x1 — measure that and you measure nothing. This is
  the one place the suite needs a real window; it is not a `mainloop` and it
  does not block.
* **Sizes are skipped, not failed, when the window manager refuses them.** On
  a display smaller than the requested size the WM clamps, and the test would
  then be asserting about a size the machine cannot show.

The AUTODRAW tab is owned by another workstream and does not fit yet; its
shortfall is pinned as xfail below rather than papered over.
"""
from __future__ import annotations

import time

import pytest

# (width, height): a 1080p panel; the size app.py actually opens at on one
# (90% of 1920x1080); and the minsize floor.
_SIZES = [(1920, 1080), (1728, 972), (980, 680)]

_TAB_NAMES = ["CONTROL", "QUEUE", "AUTODRAW", "CONSOLE"]

# The debt register: (tab, size) combinations that are known NOT to fit, each
# with its owner and measured shortfall. Deliberately per-SIZE — QUEUE is fine
# at 1080p and only clips at the floor, and blanket-marking it would hide a
# future 1080p regression.
#
# xfail is non-strict on purpose: these numbers are font- and DPI-dependent, so
# a box with narrower metrics could legitimately fit and a strict mark would
# then fail for nobody's mistake. An XPASS here is the signal to delete the
# entry, not a build break for whoever fixed it.
_KNOWN_OVERFLOW = {
    ("AUTODRAW", 1920, 1080): "AutoDraw workstream: tab needs ~1227 px of "
                              "height, gets ~908. Must scroll or reflow.",
    ("AUTODRAW", 1728, 972): "AutoDraw workstream: tab needs ~1227 px of "
                             "height, gets ~800. Must scroll or reflow.",
    ("AUTODRAW", 980, 680): "AutoDraw workstream: tab needs ~937x1227, gets "
                            "~928x524.",
    ("QUEUE", 980, 680): "Queue's right column (Run/Add/Array) needs ~715 px "
                         "of height, gets ~524. Fits at 1080p.",
}


def _cases():
    out = []
    for name in _TAB_NAMES:
        for (w, h) in _SIZES:
            reason = _KNOWN_OVERFLOW.get((name, w, h))
            marks = [pytest.mark.xfail(reason=reason, strict=False)] \
                if reason else []
            out.append(pytest.param(name, w, h, marks=marks,
                                    id=f"{name}-{w}x{h}"))
    return out


def _tk_root(tk):
    last = None
    for _ in range(4):
        try:
            return tk.Tk()
        except Exception as e:                      # noqa: BLE001 — re-raised
            last = e
            if "display" in str(e).lower():
                pytest.skip(f"no Tk display: {e}")
            time.sleep(0.4)
    raise last


@pytest.fixture(scope="module")
def cockpit():
    tk = pytest.importorskip("tkinter")
    root = _tk_root(tk)
    from beamxplorer.gui import theme
    from beamxplorer.gui.app import CockpitApp
    theme.apply_ttk_style(root)
    app = CockpitApp(root, host="127.0.0.1", port=5760, transport="tcp",
                     autoconnect=False)
    root.deiconify()            # see module docstring: measuring needs a map
    root.update()
    yield app
    try:
        app.shutdown()
    except Exception:
        pass


def _resize(app, w, h):
    """Ask for a window size; skip if the WM will not grant it."""
    app.root.geometry(f"{w}x{h}+0+0")
    app.root.update()
    got_w, got_h = app.root.winfo_width(), app.root.winfo_height()
    if abs(got_w - w) > 8 or abs(got_h - h) > 8:
        pytest.skip(f"window manager gave {got_w}x{got_h}, not {w}x{h} "
                    f"(display too small?)")


def _show(app, name):
    """Select a tab and return (reqw, reqh, gotw, goth) for its view."""
    app.nb.select(list(app.tabs).index(name))
    app.root.update()
    view = app.tabs[name]
    return (view.winfo_reqwidth(), view.winfo_reqheight(),
            view.winfo_width(), view.winfo_height())


# --------------------------------------------------- the tab we own fits

@pytest.mark.parametrize("w,h", _SIZES)
def test_control_tab_fits(cockpit, w, h):
    _resize(cockpit, w, h)
    rw, rh, gw, gh = _show(cockpit, "CONTROL")
    assert rw <= gw, (f"CONTROL needs {rw} px of width but got {gw} at "
                      f"{w}x{h}: {rw - gw} px is cut off the right")
    assert rh <= gh, (f"CONTROL needs {rh} px of height but got {gh} at "
                      f"{w}x{h}: {rh - gh} px is cut off the bottom")


@pytest.mark.parametrize("name,w,h", _cases())
def test_every_tab_fits(cockpit, name, w, h):
    """The whole cockpit, not just the merged tab. xfail marks debt owned
    elsewhere — when that tab is fixed this XPASSes and the entry comes out of
    _KNOWN_OVERFLOW."""
    _resize(cockpit, w, h)
    rw, rh, gw, gh = _show(cockpit, name)
    assert rw <= gw, f"{name} width {rw} > {gw} at {w}x{h}"
    assert rh <= gh, f"{name} height {rh} > {gh} at {w}x{h}"


# ------------------------------------------- the rails scroll, not clip

def test_rails_actually_overflow_at_the_minimum_size(cockpit):
    """The premise of every 'safety is pinned' claim: at 980x680 the rails
    really are too tall, so the pinning is load-bearing rather than moot."""
    _resize(cockpit, 980, 680)
    _show(cockpit, "CONTROL")
    tab = cockpit.tabs["CONTROL"]
    assert tab.left_rail.overflowing() or tab.right_rail.overflowing(), (
        "no rail overflows at the minimum window — this test, and the pinned "
        "safety strip it justifies, are no longer testing anything")


def test_a_rail_scrolls_to_reach_its_last_section(cockpit):
    """Overflow must be reachable. A scrollregion taller than the viewport
    with a canvas that cannot move is just a clip with extra steps."""
    _resize(cockpit, 980, 680)
    _show(cockpit, "CONTROL")
    rail = cockpit.tabs["CONTROL"].right_rail
    if not rail.overflowing():
        pytest.skip("right rail fits; nothing to scroll")
    rail.canvas.yview_moveto(0.0)
    cockpit.root.update()
    assert rail.canvas.yview()[0] == pytest.approx(0.0, abs=0.01)
    rail.canvas.yview_moveto(1.0)
    cockpit.root.update()
    assert rail.canvas.yview()[1] == pytest.approx(1.0, abs=0.01), (
        "scrolling to the bottom does not reach the end of the rail")


def test_safety_strip_does_not_move_when_the_rails_scroll(cockpit):
    """The point of the whole layout, measured rather than asserted from the
    widget tree: scroll both rails to their bottom and STOP has not moved."""
    _resize(cockpit, 980, 680)
    _show(cockpit, "CONTROL")
    tab = cockpit.tabs["CONTROL"]
    stop = tab.motion._stop_btn
    before = (stop.winfo_rootx(), stop.winfo_rooty())
    for rail in (tab.left_rail, tab.right_rail):
        rail.canvas.yview_moveto(1.0)
    cockpit.root.update()
    assert (stop.winfo_rootx(), stop.winfo_rooty()) == before
    # and it is still inside the window, not scrolled under the status bar
    top = cockpit.root
    assert stop.winfo_rooty() + stop.winfo_height() <= \
        top.winfo_rooty() + top.winfo_height()


def test_a_rail_never_hides_content_sideways(cockpit):
    """ScrollFrame scrolls vertically only, so content wider than the rail
    would be lost with no way to reach it. The rail must therefore request
    its content's width."""
    _resize(cockpit, 980, 680)
    _show(cockpit, "CONTROL")
    tab = cockpit.tabs["CONTROL"]
    for name, rail in (("left", tab.left_rail), ("right", tab.right_rail)):
        assert rail.body.winfo_reqwidth() <= rail.canvas.winfo_width(), (
            f"{name} rail content is wider than its viewport and cannot be "
            f"scrolled to")


# --------------------------------------------------------------- high DPI

def test_the_layout_does_not_depend_on_tk_scaling(cockpit):
    """The high-DPI sanity check.

    `gui/__main__.py` sets PROCESS_PER_MONITOR_DPI_AWARE before Tk starts, so
    Windows hands Tk physical pixels and Tk raises its scaling factor. That
    only rescales fonts sized in POINTS. theme.py sizes every font in pixels
    (negative sizes), so the layout is scaling-invariant: at 150% DPI the
    cockpit renders physically smaller, but it cannot overflow a window that
    fit at 100%. If a font is ever respecified in points, this test fails and
    the fit numbers above stop meaning anything.
    """
    _resize(cockpit, 1280, 800)
    before = _show(cockpit, "CONTROL")[:2]
    old = cockpit.root.tk.call("tk", "scaling")
    try:
        cockpit.root.tk.call("tk", "scaling", 2.0)
        cockpit.root.update()
        after = _show(cockpit, "CONTROL")[:2]
    finally:
        cockpit.root.tk.call("tk", "scaling", old)
        cockpit.root.update()
    assert before == after, (
        f"CONTROL req went {before} -> {after} when tk scaling doubled; a "
        f"font or padding is specified in points, so high DPI will clip")


def test_theme_fonts_are_all_specified_in_pixels():
    """The property the test above depends on, checked at the source."""
    from beamxplorer.gui import theme as T
    for role in T.FONT_FAMILY:
        for size in (T.FS_XS, T.FS_SM, T.FS_MD, T.FS_LG, T.FS_DISPLAY):
            spec = T.font(role, size)
            assert spec[1] < 0, (f"theme.font({role!r}, {size}) -> {spec}; a "
                                 f"positive size is POINTS and will rescale "
                                 f"with DPI")
