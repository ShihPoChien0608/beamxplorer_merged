"""The AutoDraw tab: reloading a project, protecting hand edits, and layers.

Three claims are worth a permanent guard:

**Load redraws the saved geometry; it never re-routes.** Manual vertex edits are
the operator correcting the generator. Re-routing on load would regenerate the
machine's answer and silently discard them — and it would look fine, because
what comes back IS a valid electrode set, just not the one that was saved. The
test asserts the generator is never called during a load.

**Nothing destroys a hand edit without asking.** Same reasoning, different
direction: re-generate, remove, clear and load all wipe geometry the generator
cannot reproduce.

**Hiding a layer never drops metal from the mask.** Layer visibility is a
viewing aid. On a lithography tool, a decluttering click that quietly removed
metal from the export would be discovered on the wafer.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from beamxplorer.electrodes import generate as gen
from beamxplorer.electrodes import gdsexport as gx
from beamxplorer.electrodes import pipeline


def _tk_root(tk):
    """A Tk root, retrying a transient Tcl start-up failure.

    Tk re-reads its theme scripts (``ttk/altTheme.tcl`` and friends) from disk
    for every new root, and under IO load that read intermittently fails with
    "no such file or directory" for a file that is plainly there — measured at
    ~2 runs in 10 on this box with another suite running alongside. A retry
    clears it.

    Only a genuinely absent display is allowed to skip. Turning every failure
    into a skip is how this whole module quietly stopped running: pytest still
    reports success, and the guards below protect nothing.
    """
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
    """One withdrawn cockpit for the module (no mainloop; `root.update()` pumps
    it). Module-scoped for the same reason as test_scan_calib's: repeated Tk
    roots in one process are flaky. No rig connection is needed — these tests
    drive the tab's methods directly.
    """
    tk = pytest.importorskip("tkinter")
    pytest.importorskip("numpy")
    root = _tk_root(tk)
    root.withdraw()
    from beamxplorer.gui.app import CockpitApp
    app = CockpitApp(root, host="127.0.0.1", port=5760, transport="tcp",
                     autoconnect=False)
    yield app, root
    try:
        app.bridge.close()
    except Exception:
        pass
    root.destroy()


def _find_tab(w):
    from beamxplorer.gui.tabs.autodraw_tab import AutoDrawTab
    if isinstance(w, AutoDrawTab):
        return w
    for c in w.winfo_children():
        got = _find_tab(c)
        if got is not None:
            return got
    return None


@pytest.fixture
def tab(cockpit):
    app, root = cockpit
    t = _find_tab(root)
    assert t is not None, "AutoDraw tab is not in the cockpit's widget tree"
    if t._mods is None:
        # Only a real missing dependency may skip; anything else here means the
        # tab silently fell back to its degraded UI, which is a bug to see.
        pytest.importorskip("numpy")
        pytest.importorskip("skimage")
        pytest.fail("AutoDraw tab degraded despite its extras being installed")
    # A clean slate per test: the cockpit is module-scoped, so colours, GDS
    # assignments and field values all leak between tests unless reset here.
    t._devices = []
    t._result = None
    t._design_polys_px = None
    t._proj_path = None
    t._img = np.zeros((200, 200), np.uint8)
    t._img_path = None
    t._view = [0.0, 0.0, 200.0, 200.0]
    t._pads = None
    # the pick, the modes and the gate leak between tests too
    t._last_click = None
    t._last_tri = None
    t._route_failed = False
    t._route_meta = {}
    t._draw = False
    t._draw_pts = []
    t._draw_var.set(False)
    t._edit = False
    t._edit_var.set(False)
    t._update_gate()
    t._restore_layers([{k: lay[k] for k in ("key", "color", "visible",
                                            "gds_num")}
                       for lay in t._default_layers()])
    for field in (t._shape_len, t._shape_aspect, t._neck_w, t._neck_len,
                  t._r_out, t._r_in, t._slot_deg, t._vpad_size, t._vpad_dist):
        field.set("")
    for field in (t._vpads, t._vpads_force, t._etch_around, t._etch_keep_metal):
        field.set("0")
    t._pattern_label.set(t._patterns[0][0])
    t._apply_pattern_visibility()
    t._upp.set("0.5")                                   # ppu = 2 px/µm
    return t


def _pump(root, pred, timeout=30.0, what=""):
    deadline = time.time() + timeout
    while time.time() < deadline:
        root.update()
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _sq(x, y, s=8.0):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)


def _device(tab, edited=True):
    """A placed device with geometry in every category."""
    res = SimpleNamespace(
        ok=True, pads=[SimpleNamespace(bbox=(2.0, 2.0, 6.0, 6.0))],
        triangle=np.array([[60.0, 60.0], [90.0, 60.0], [75.0, 90.0]]),
        outline=np.array([[59.0, 59.0], [91.0, 59.0], [75.0, 91.0]]),
        polys=[], channel=[_sq(30, 30)], etch=[_sq(40, 40)], exposure=[],
        contacts=[_sq(10, 10)], leads=[_sq(20, 20)],
        padrects=[(50.0, 50.0, 5.0, 5.0)], detected=[], msg="")
    tab._rebuild_polys(res)
    dev = {"res": res, "obst": [], "padc": [], "edited": edited,
           "eparams": {"wire_um": 1.5}, "epattern": "fet2", "forced": True}
    tab._rebuild_obst(dev)
    return dev


def _place(tab, edited=True):
    dev = _device(tab, edited)
    tab._devices = [dev]
    tab._pads = dev["res"].pads
    tab._design_polys_px = tab._all_design_polys()
    return dev


def _no_dialogs(tab, monkeypatch, path, confirm=True):
    """Silence every modal: an unpatched one blocks the test run forever."""
    from beamxplorer.gui.tabs import autodraw_tab as ADT
    monkeypatch.setattr(ADT.filedialog, "asksaveasfilename", lambda **k: str(path))
    monkeypatch.setattr(ADT.filedialog, "askopenfilename", lambda **k: str(path))
    asked = []
    monkeypatch.setattr(ADT.W, "confirm",
                        lambda *a, **k: (asked.append(a[1]), confirm)[1])
    return asked


# -------------------------------------------- load redraws, it does NOT re-route

def test_load_restores_the_saved_geometry_without_re_routing(tab, cockpit,
                                                             monkeypatch,
                                                             tmp_path):
    """The property the whole feature exists for. A hand-moved vertex must come
    back exactly, and the router must not run at all."""
    app, root = cockpit
    p = tmp_path / "s.adproj"
    _no_dialogs(tab, monkeypatch, p)
    dev = _place(tab, edited=True)
    dev["res"].leads[0][0][0] = 17.5            # the operator's correction
    dev["res"].leads[0][0][1] = 18.25
    saved = [q.tolist() for q in dev["res"].leads]

    tab._save_project()
    _pump(root, lambda: tab._proj_path is not None, what="save")

    # any attempt to re-route during the load is a failure, not a fallback
    def boom(*a, **k):
        raise AssertionError("load re-routed instead of redrawing the geometry")
    monkeypatch.setattr(tab._mods["gen"], "generate_electrode_polys", boom)

    tab._devices = []
    tab._load_project()
    _pump(root, lambda: len(tab._devices) == 1, what="load")

    got = tab._devices[0]["res"]
    assert [q.tolist() for q in got.leads] == saved
    assert got.leads[0][0][0] == 17.5 and got.leads[0][0][1] == 18.25


def test_load_restores_the_flags_and_provenance(tab, cockpit, monkeypatch,
                                                tmp_path):
    app, root = cockpit
    p = tmp_path / "s.adproj"
    _no_dialogs(tab, monkeypatch, p)
    _place(tab, edited=True)
    tab._save_project()
    _pump(root, lambda: tab._proj_path is not None, what="save")
    tab._devices = []
    tab._load_project()
    _pump(root, lambda: len(tab._devices) == 1, what="load")

    d = tab._devices[0]
    assert d["edited"] is True, "an edited device must reload as edited"
    assert d["forced"] is True
    assert d["epattern"] == "fet2"
    assert d["eparams"]["wire_um"] == 1.5
    r = d["res"]
    assert len(r.contacts) == 1 and len(r.channel) == 1 and len(r.etch) == 1
    assert r.padrects == [(50.0, 50.0, 5.0, 5.0)]
    assert len(r.pads) == 1 and r.pads[0].bbox == (2.0, 2.0, 6.0, 6.0)
    assert np.allclose(r.triangle, [[60, 60], [90, 60], [75, 90]])
    assert np.allclose(r.outline, [[59, 59], [91, 59], [75, 91]])


def test_saved_project_records_the_geometry_and_flags(tab, cockpit, monkeypatch,
                                                      tmp_path):
    import json
    app, root = cockpit
    p = tmp_path / "s.adproj"
    _no_dialogs(tab, monkeypatch, p)
    _place(tab, edited=True)
    tab._save_project()
    _pump(root, lambda: tab._proj_path is not None, what="save")

    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["format"] == "autodraw-project"
    d = raw["devices"][0]
    assert d["elec_edited"] is True and d["elec_forced"] is True
    assert d["geom"]["leads"] and d["geom"]["contacts"]
    # the frame's detected pads are stored ONCE, not per device
    assert raw["pads_px"] == [[2.0, 2.0, 6.0, 6.0]]
    assert raw["layers"], "layer state must persist with the project"


def test_layers_reload_with_the_project(tab, cockpit, monkeypatch, tmp_path):
    app, root = cockpit
    p = tmp_path / "s.adproj"
    _no_dialogs(tab, monkeypatch, p)
    _place(tab, edited=False)
    tab._layer("lead")["color"] = "#123456"
    tab._layer_gds["lead"].set("42")
    tab._layer_vis["etch"].set(False)
    tab._toggle_layer("etch")
    tab._save_project()
    _pump(root, lambda: tab._proj_path is not None, what="save")

    tab._layer("lead")["color"] = "#ffffff"
    tab._layer_gds["lead"].set("6")
    tab._layer_vis["etch"].set(True)
    tab._toggle_layer("etch")
    tab._devices = []
    tab._load_project()
    _pump(root, lambda: len(tab._devices) == 1, what="load")

    assert tab._layer("lead")["color"] == "#123456"
    assert tab._layer("lead")["gds_num"] == 42
    assert tab._layer("etch")["visible"] is False


def test_load_of_an_unknown_layer_key_keeps_the_defaults(tab):
    """A project from another build must open, not explode."""
    before = dict(tab._layer("lead"))
    tab._restore_layers([{"key": "no-such-layer", "color": "#000000"}])
    assert tab._layer("lead")["color"] == before["color"]


# ------------------------------------------------- protecting the hand edits

@pytest.mark.parametrize("action", ["clear", "remove"])
def test_destroying_an_edited_device_asks_first(tab, monkeypatch, action):
    asked = _no_dialogs(tab, monkeypatch, "x.adproj", confirm=True)
    _place(tab, edited=True)
    if action == "clear":
        tab._clear_devices()
    else:
        tab._route(75.0, 70.0)                 # a click inside the triangle
    assert asked, f"{action} discarded hand edits without asking"
    assert tab._devices == [], "it should proceed once confirmed"


@pytest.mark.parametrize("action", ["clear", "remove"])
def test_declining_the_prompt_keeps_the_device(tab, monkeypatch, action):
    """Answering 'no' must actually cancel — a prompt that destroys either way
    is worse than none."""
    _no_dialogs(tab, monkeypatch, "x.adproj", confirm=False)
    dev = _place(tab, edited=True)
    lead_before = dev["res"].leads[0].tolist()
    if action == "clear":
        tab._clear_devices()
    else:
        tab._route(75.0, 70.0)
    assert len(tab._devices) == 1, "declining must keep the device"
    assert tab._devices[0]["res"].leads[0].tolist() == lead_before


def test_an_untouched_device_is_discarded_without_a_prompt(tab, monkeypatch):
    """The guard must stay out of the way of the normal loop: route, look,
    re-route."""
    asked = _no_dialogs(tab, monkeypatch, "x.adproj", confirm=True)
    _place(tab, edited=False)
    tab._clear_devices()
    assert not asked, "must not prompt when nothing is hand-edited"
    assert tab._devices == []


def test_opening_another_frame_asks_before_wiping_edits(tab, monkeypatch):
    asked = _no_dialogs(tab, monkeypatch, "x.adproj", confirm=False)
    _place(tab, edited=True)
    tab._open_image()
    assert asked, "a new frame clears every device - it must ask"
    assert len(tab._devices) == 1, "declining must leave the session alone"


def test_a_structural_edit_marks_the_device_edited(tab):
    """dev['edited'] is what the guards key on, so every geometry change has to
    set it — including the right-click ones, not just drags."""
    dev = _place(tab, edited=False)
    e = tab._elec_edge_at(24.0, 20.0)
    assert e is not None
    tab._elec_insert_vertex(*e)
    assert dev["edited"] is True


# ---------------------------------------------------------------- layers

def test_every_layer_draws_its_own_objects(tab, cockpit):
    app, root = cockpit
    _place(tab, edited=False)
    tab._repaint()
    root.update()
    total = len(tab.canvas.find_withtag("ov"))
    assert total > 0

    counts = {}
    for lay in tab._layers:
        for other in tab._layers:
            other["visible"] = (other is lay)
        tab._repaint()
        root.update()
        counts[lay["key"]] = len(tab.canvas.find_withtag("ov"))
    for lay in tab._layers:
        lay["visible"] = True
    # every layer with geometry contributes, and together they are the whole scene
    assert sum(counts.values()) == total, counts
    assert counts["target"] and counts["outline"] and counts["contact"]
    assert counts["lead"] and counts["pad"] and counts["detected"]
    assert counts["etch"] == 2, "the Etch layer draws both etch and channel"


def test_hiding_every_layer_draws_nothing(tab, cockpit):
    app, root = cockpit
    _place(tab, edited=False)
    for lay in tab._layers:
        lay["visible"] = False
    tab._repaint()
    root.update()
    assert len(tab.canvas.find_withtag("ov")) == 0


def test_layer_colour_reaches_the_canvas(tab, cockpit):
    app, root = cockpit
    _place(tab, edited=False)
    tab._layer("lead")["color"] = "#123456"
    tab._repaint()
    root.update()
    outlines = {tab.canvas.itemcget(i, "outline")
                for i in tab.canvas.find_withtag("ov")}
    assert "#123456" in outlines


def test_gds_numbers_start_from_the_exporter_map(tab):
    for key, kind in (("lead", "lead"), ("contact", "contact"),
                      ("pad", "pad"), ("etch", "etch"), ("target", "material"),
                      ("exposure", "exposure")):
        assert tab._layer(key)["gds_num"] == gx.LAYER_MAP[kind]["layer"]


def test_view_only_layers_are_never_exported(tab):
    """A traced outline and the substrate's own pads are reference marks, not
    metal: they must not be able to acquire a GDS layer."""
    for key in ("outline", "detected"):
        assert tab._layer(key)["gds"] is None
        assert tab._layer(key)["gds_num"] is None
        assert key not in tab._layer_gds


def test_reassigning_a_gds_layer_does_not_mutate_the_exporter_map(tab):
    """The override is per session; LAYER_MAP is module state shared with every
    other caller."""
    before = gx.LAYER_MAP["lead"]["layer"]
    tab._layer_gds["lead"].set("42")
    lm = tab._layer_map()
    assert lm["lead"]["layer"] == 42
    assert lm["contact"]["layer"] == gx.LAYER_MAP["contact"]["layer"]
    assert gx.LAYER_MAP["lead"]["layer"] == before
    tab._layer_gds["lead"].set(str(before))


@pytest.mark.parametrize("bad", ["abc", "999", "-1", ""])
def test_a_bad_gds_layer_is_refused(tab, bad):
    tab._layer_gds["lead"].set(bad)
    with pytest.raises(ValueError):
        tab._layer_map()
    tab._layer_gds["lead"].set("6")


def test_a_hidden_layer_is_still_exported(tab, cockpit, monkeypatch, tmp_path):
    """The safety rule. Hiding is a viewing aid; dropping the etch from the mask
    because someone decluttered the canvas would only surface on the wafer."""
    app, root = cockpit
    out = tmp_path / "dev.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab, edited=False)
    tab._layer("etch")["visible"] = False
    tab._layer_vis["etch"].set(False)

    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="gds export")

    _path, counts = done[0]
    assert out.exists() and out.stat().st_size > 0
    assert counts.get("etch") == 2, f"hidden Etch must still export: {counts}"
    assert counts.get("contact") == 1 and counts.get("lead") == 1
    assert counts.get("pad") == 1 and counts.get("material") == 1


def test_the_exported_file_uses_the_reassigned_layer(tab, cockpit, monkeypatch,
                                                     tmp_path):
    app, root = cockpit
    out = tmp_path / "dev.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab, edited=False)
    tab._layer_gds["lead"].set("42")
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="gds export")
    tab._layer_gds["lead"].set("6")

    layers = {rec[0] for rec in gx.read_gds(str(out))}
    assert 42 in layers, f"the reassigned lead layer is missing: {layers}"
    assert 6 not in layers, "the default lead layer should be gone"


# ------------------------------------------------- patterns + generator kwargs

def test_every_etched_shape_is_offered(tab):
    """The selector is built from the generator's registry, so a shape added
    there must appear here with no edit to the tab."""
    codes = [c for _l, c in tab._patterns]
    for shape in gen.ETCH_SHAPES:
        assert shape in codes, f"{shape} is missing from the pattern selector"
    assert tab._rich == tuple(pipeline.RICH_PATTERNS)


def test_pattern_labels_are_unique(tab):
    """The registry calls the etched Hall bar 'Hall bar', which is also the metal
    `hall` pattern's name; _pattern_code resolves BY label, so a collision would
    silently route the wrong device."""
    labels = [l for l, _ in tab._patterns]
    assert len(set(labels)) == len(labels), labels
    assert tab._pattern_code() in tab._all
    for label, code in tab._patterns:
        tab._pattern_label.set(label)
        assert tab._pattern_code() == code


def _set_pattern(tab, code):
    for label, c in tab._patterns:
        if c == code:
            tab._pattern_label.set(label)
            tab._apply_pattern_visibility()
            return
    raise AssertionError(f"no pattern {code}")


def test_blank_shape_params_are_omitted_so_the_generator_fits_them(tab):
    """Blank means 'auto-fit the largest that fits'. Sending 0 instead would ask
    for a degenerate shape, and the generator cannot tell the difference."""
    _set_pattern(tab, "ribbon")
    for f in (tab._shape_len, tab._shape_aspect, tab._neck_w, tab._neck_len):
        f.set("")
    assert tab._read_params()["shape_params"] is None

    tab._shape_len.set("40")
    tab._neck_w.set("3")
    assert tab._read_params()["shape_params"] == {"length": 80.0, "neck_w": 6.0}

    tab._shape_len.set("0")                     # a real 0 is NOT blank
    assert tab._read_params()["shape_params"]["length"] == 0.0
    tab._shape_len.set("")
    tab._neck_w.set("")


def test_a_shape_only_gets_its_own_params(tab):
    _set_pattern(tab, "corbino")
    tab._r_out.set("25")
    tab._slot_deg.set("30")
    tab._shape_len.set("99")                    # belongs to other shapes
    assert tab._read_params()["shape_params"] == {"r_out": 50.0, "slot_deg": 30.0}
    for f in (tab._r_out, tab._slot_deg, tab._shape_len):
        f.set("")


def test_virtual_pads_and_etch_around_default_off(tab):
    """Firing virtual pads automatically would turn an honest 'no contact pads
    detected' failure into a device wired to pads that are not on the chip."""
    _set_pattern(tab, "fet2")
    p = tab._read_params()
    assert p["virtual_pads"] is False
    assert p["force_virtual_pads"] is False
    assert p["etch_around"] is False
    assert p["etch_keep_metal"] is False
    assert p["virtual_pad_px"] is None and p["virtual_pad_dist_px"] is None


def test_virtual_pad_controls_reach_the_engine_kwargs(tab):
    _set_pattern(tab, "fet2")
    tab._vpads_force.set("1")
    tab._vpad_size.set("30")
    tab._vpad_dist.set("90")
    p = tab._read_params()
    assert p["force_virtual_pads"] is True
    assert p["virtual_pad_px"] == 60.0          # 30 um at 0.5 um/px
    assert p["virtual_pad_dist_px"] == 180.0
    tab._vpads_force.set("0")
    tab._vpad_size.set("")
    tab._vpad_dist.set("")


def test_every_kwarg_the_tab_sends_exists_on_the_generator(tab):
    """A typo here fails as an unexpected-keyword TypeError inside a compute
    thread, where it surfaces only as a red status chip."""
    import inspect
    sig = inspect.signature(gen.generate_electrode_polys).parameters
    for key in ("shape_params", "etch_around", "etch_margin_px",
                "etch_keep_metal", "virtual_pads", "force_virtual_pads",
                "virtual_pad_px", "virtual_pad_dist_px"):
        assert key in sig, f"{key} is not a generate_electrode_polys kwarg"
        assert key in tab._read_params(), f"{key} missing from _read_params"


def test_settings_stay_off_the_main_panel(tab, cockpit):
    """The panel keeps what is tuned per flake; everything else lives behind
    Settings."""
    app, root = cockpit
    for _label, code in tab._patterns:
        _set_pattern(tab, code)
        root.update()
        for row in tab._settings_rows:
            assert not row[0].winfo_ismapped(), \
                f"{row[2]} is on the panel for {code}"


# --- the click path must be handed a BOUNDED CROP, and the pad floor must not
# --- scale with the frame it is measured on -------------------------------
#
# Both guards below are about the same mistake: passing a whole 129 MP map to
# something whose parameters are relative to the array it is given.
#
# `detect_contact_pads` gates on `min_area_frac * rows * cols`. On a click window
# that floor is ~7.8k px; on a full-res 11377x11377 map it balloons to ~518k px,
# while a real ~150 um pad is only ~100k px — so EVERY pad was dropped and every
# route failed with "no contact pads detected". Measured on 4.bmp: 0 pads
# frame-wide vs 389 through `detect_pads_in_region`, whose whole purpose is to
# renormalise that floor to an absolute reference. Pads are frame-wide BY DESIGN
# (detect-once, reuse); the fix is the floor, not the extent.
#
# The pickers are click-local (v1 grows a box under the click; v2 takes its
# tolerance from the local contrast against a ring at r=80..200 px), so cropping
# does not change WHICH triangle is found — it bounds the work: v2 spent ~2.3 s
# and ~1 GB per click on whole-frame morphology it only reads next to the click.


def _pad_frame(n=3000, pad=150, bg=0.2):
    """A frame big enough that the relative pad-area floor bites: 0.004*n*n =
    36k px demanded of a 22.5k px pad. Pads sit clear of the border, since a pad
    clipped by the box edge is unroutable and correctly dropped."""
    img = np.full((n, n), bg, float)
    for y in (700, 1300, 1900):
        for x in (700, 1300, 1900):
            img[y:y + pad, x:x + pad] = 1.0
    return (img * 255).astype(np.uint8)


def test_pad_floor_does_not_scale_with_the_frame(tab, monkeypatch):
    """Frame-wide pad detection must still find real pads.

    Pre-fix this returned 0 pads on any full-res map, which is not a subtle
    quality drop — it is every route failing.
    """
    monkeypatch.setitem(tab._mods, "pick_triangle", lambda *a, **k: None)
    tab._padthresh.set("0.80")
    img = _pad_frame()
    res = tab._compute_rich(img, 1500, 1500, "fet2", "v1", tab._read_params())
    assert len(res.pads) == 9, \
        f"expected the 9 planted pads, got {len(res.pads)} (relative floor?)"


def test_click_picker_gets_a_bounded_crop(tab, monkeypatch):
    """v1/v2 must see a native-res crop around the click, never the whole frame."""
    # tolerate the constant being absent so this fails on the BEHAVIOUR (the
    # picker being handed the whole frame), not on a missing symbol
    from beamxplorer.gui.tabs import autodraw_tab as _t
    _CLICK_WIN = getattr(_t, "_CLICK_WIN", 700)
    seen = {}

    def spy(arr, click):
        seen["shape"] = tuple(arr.shape)
        seen["click"] = tuple(click)
        return None

    img = _pad_frame()
    for key, method in (("pick_triangle", "v1"),
                        ("pick_triangle_by_click_v2", "v2")):
        seen.clear()
        monkeypatch.setitem(tab._mods, key, spy)
        tab._compute_rich(img, 1500, 1500, "fet2", method, tab._read_params())
        assert seen, f"{method}: picker was never called"
        h, w = seen["shape"]
        assert (h, w) != img.shape[:2], \
            f"{method}: picker got the WHOLE {img.shape[1]}x{img.shape[0]} frame"
        assert h <= 2 * _CLICK_WIN and w <= 2 * _CLICK_WIN, \
            f"{method}: crop {w}x{h} exceeds the {2 * _CLICK_WIN} px window"
        # the click must be re-expressed in crop coords, or the picker fits at
        # the wrong place inside a correctly-sized crop
        assert seen["click"] == (_CLICK_WIN, _CLICK_WIN), \
            f"{method}: click {seen['click']} is not crop-local"


def test_click_pick_rebases_vertices_to_the_full_frame(tab, monkeypatch):
    """Cropping without rebasing would silently place every device at the wrong
    spot on the wafer — the crop origin must be added back."""
    from beamxplorer.gui.tabs import autodraw_tab as _t
    _CLICK_WIN = getattr(_t, "_CLICK_WIN", 700)
    local = np.array([[10.0, 10.0], [20.0, 10.0], [15.0, 20.0]])
    img_d = np.zeros((3000, 3000))

    v = tab._click_pick(lambda arr, click: local, img_d, 1500, 1500)
    assert np.allclose(v, local + [1500 - _CLICK_WIN, 1500 - _CLICK_WIN])

    # clamped at the border: origin is 0, so the vertices come back unshifted
    v = tab._click_pick(lambda arr, click: local, img_d, 10, 10)
    assert np.allclose(v, local)

    assert tab._click_pick(lambda arr, click: None, img_d, 1500, 1500) is None


# ------------------------------------------------------------- the canvas keys
#
# The tab's operator is an occasional user who will not memorise a keymap, so a
# key that is not written down anywhere permanent does not exist. The guards
# below are about the *record* as much as the binding.

def _texts(w, out=None):
    """Every visible `text` in the tab's widget tree."""
    out = [] if out is None else out
    try:
        t = w.cget("text")
    except Exception:                               # canvases, frames, ...
        t = None
    if isinstance(t, str) and t:
        out.append(t)
    for c in w.winfo_children():
        _texts(c, out)
    return out


def _canvas_texts(tab, tag=None):
    items = tab.canvas.find_withtag(tag) if tag else tab.canvas.find_all()
    return [tab.canvas.itemcget(i, "text") for i in items
            if tab.canvas.type(i) == "text"]


def test_g_over_the_canvas_does_what_the_generate_button_does(tab, monkeypatch):
    """The hotkey the whole click->outline->Generate loop is built around."""
    calls = []
    monkeypatch.setattr(tab, "_reroute", lambda: calls.append(1))
    assert "g" in [k for k, _l, _w in tab._canvas_keys()]
    tab._fire_key("g")
    assert calls == [1], "G must be the Generate button, not its own code path"


def test_every_registered_key_is_really_bound_on_the_canvas(tab):
    """The registry is only worth having if binding actually flows from it."""
    for key, _lbl, _what in tab._canvas_keys():
        for seq in tab._key_seqs(key):
            assert tab.canvas.bind(seq), f"{seq} is registered but not bound"


def test_the_key_list_is_written_down_somewhere_permanent(tab, cockpit):
    """The canvas hint that used to document the keys is destroyed by the first
    _render_view (`canvas.delete("all")`), so a key documented only there is
    invisible in every state that matters."""
    app, root = cockpit
    tab._repaint()                                  # what wiped the old hint
    root.update()

    hints = [t for t in _texts(tab) if "WASD" in t]
    assert hints, "no permanent record of the canvas keys anywhere on the tab"
    assert any("G" in t for t in hints), "the G key is not written down"
    assert not any("WASD" in t for t in _canvas_texts(tab)), \
        "the key list is a canvas item again — the next repaint deletes it"


def test_the_hint_lists_every_key_that_is_bound(tab):
    """So a key cannot be added without the operator being told about it."""
    txt = tab._keys_note.cget("text")
    for _key, lbl, what in tab._canvas_keys():
        assert lbl in txt and what in txt, f"{lbl} is bound but undocumented"


def test_the_workbench_never_binds_a_key_globally():
    """WASD pans the view here but MOVES THE STAGE on the camera tab. These keys
    are canvas-scoped (focus is grabbed on <Enter>) on purpose: a global binding
    would let a keystroke meant for this tab drive the rig.

    An AST scan, not a substring one: the source explains this hazard in prose,
    and a grep cannot tell the warning from the mistake.
    """
    import ast
    from pathlib import Path
    from beamxplorer.gui.tabs import autodraw_tab as ADT
    tree = ast.parse(Path(ADT.__file__).read_text(encoding="utf-8"))
    called = [n.func.attr for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert "bind_all" not in called


# ------------------------------------------------- the panel's workflow order

def test_generate_is_dead_until_a_flake_is_picked(tab, cockpit):
    """Generate needs a prior canvas click that nothing on the panel announced —
    pressing it first only logged to the Console tab, so the panel looked inert
    and the operator had no way to learn what it wanted."""
    app, root = cockpit
    tab._last_click = None
    tab._update_gate()
    root.update()
    assert tab._gen_btn.instate(["disabled"])

    tab._last_click = (10.0, 10.0)
    tab._update_gate()
    root.update()
    assert not tab._gen_btn.instate(["disabled"])


def test_the_panel_names_the_next_action_at_every_step(tab, cockpit):
    app, root = cockpit
    tab._img = None
    tab._last_click = None
    tab._update_gate()
    assert "frame" in tab._step_note.cget("text").lower()

    tab._img = np.zeros((200, 200), np.uint8)
    tab._update_gate()
    assert "click a flake" in tab._step_note.cget("text").lower()

    tab._last_click = (10.0, 10.0)
    tab._update_gate()
    assert "generate" in tab._step_note.cget("text").lower()


def test_force_is_offered_only_once_a_route_has_failed(tab, cockpit, monkeypatch):
    """Force was explained ONLY in the failure message of the failure it exists
    to work around, so before then it was an unlabelled button that ignores the
    safety restrictions."""
    app, root = cockpit
    monkeypatch.setattr(tab, "_record_feedback", lambda *a, **k: None)
    tab._last_click = (10.0, 10.0)
    tab._update_gate()
    root.update()
    assert tab._force_btn.instate(["disabled"]), \
        "Force means nothing before a route has failed"

    tab._on_routed(SimpleNamespace(ok=False, pads=None, msg="no contact pads",
                                   triangle=None))
    root.update()
    assert not tab._force_btn.instate(["disabled"]), \
        "a failed route is exactly when Force becomes worth offering"
    assert "force" in tab._step_note.cget("text").lower()

    tab._on_routed(_device(tab)["res"])              # a success withdraws it
    root.update()
    assert tab._force_btn.instate(["disabled"])


def test_a_new_frame_drops_the_pick(tab, cockpit):
    """The pick belongs to the old frame. Keeping it would leave Generate live,
    aimed at coordinates that now mean something else entirely."""
    app, root = cockpit
    tab._last_click = (10.0, 10.0)
    tab._last_tri = np.array([[1.0, 1.0], [2.0, 1.0], [1.5, 2.0]])
    tab._route_failed = True
    tab._set_image(np.zeros((120, 120), np.uint8))
    root.update()
    assert tab._last_click is None and tab._last_tri is None
    assert tab._gen_btn.instate(["disabled"])
    assert tab._force_btn.instate(["disabled"])


# ------------------------------------------------------- the manual draw tool

def _draw(tab, *pts):
    tab._draw_var.set(True)
    tab._toggle_draw()
    for p in pts:
        tab._draw_add_point(*p)


_TRI = ((60.0, 60.0), (90.0, 60.0), (75.0, 90.0))


def test_three_clicks_in_draw_mode_route_the_operators_triangle(tab, monkeypatch):
    """The point of the tool: when the detector cannot find the flake, the
    operator outlines it and gets a device anyway."""
    routed = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None:
                        routed.append((ix, iy, force, tri)))
    _draw(tab, *_TRI[:2])
    assert not routed, "must wait for all three corners"
    assert tab._draw, "two corners in, still drawing"

    tab._draw_add_point(*_TRI[2])
    assert not tab._draw, "the third corner leaves draw mode"
    assert routed, "the finished triangle was never routed"
    ix, iy, force, tri = routed[0]
    assert np.allclose(tri, _TRI), "the routed triangle is not the drawn one"
    assert (ix, iy) == pytest.approx((75.0, 70.0)), "routed off its centroid"
    assert force is False


def test_generate_reuses_the_drawn_triangle_instead_of_re_picking(tab,
                                                                  monkeypatch):
    """A manual draw exists BECAUSE the detector could not find the flake.
    Re-picking on Generate would throw the correction away and hand back the
    failure the operator just worked around."""
    seen = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None: seen.append(tri))
    _draw(tab, *_TRI)
    seen.clear()

    tab._reroute()                                  # the Generate button / G key
    assert seen, "Generate did nothing after a manual draw"
    assert seen[0] is not None, "Generate re-picked instead of using the draw"
    assert np.allclose(seen[0], _TRI)

    tab._force_route()                              # Force must keep it too
    assert np.allclose(seen[-1], _TRI)

    seen.clear()
    tab._route(150.0, 150.0)                        # a fresh click elsewhere
    assert seen == [None], "a bare click must let the detector pick again"


def test_a_drawn_triangle_is_never_second_guessed_by_the_detector(tab,
                                                                  monkeypatch):
    called = []
    for key in ("pick_triangle", "pick_triangle_by_click_v2"):
        monkeypatch.setitem(tab._mods, key,
                            lambda *a, **k: called.append(1))
    tab._timeout.set("2")
    tri = np.array([[1250.0, 1250.0], [1450.0, 1250.0], [1350.0, 1450.0]])
    res = tab._compute_rich(_pad_frame(), 1350, 1350, "fet2", "v2",
                            tab._read_params(), tri=tri)
    tab._timeout.set("10")
    assert not called, "the operator's own triangle was handed to a picker"
    assert np.allclose(res.triangle, tri)
    assert res.outline is None, \
        "a traced boundary can only contradict what the operator just drew"


def test_draw_mode_is_visible_on_the_canvas(tab, cockpit):
    """This mode changes what a click DOES, so it has to be visible on the thing
    whose behaviour changed — not only on a checkbox across the window."""
    app, root = cockpit
    tab._repaint()
    root.update()
    assert not tab.canvas.find_withtag("drawui")

    tab._draw_var.set(True)
    tab._toggle_draw()
    root.update()
    assert tab.canvas.find_withtag("drawui"), "draw mode is invisible"
    assert any("corner 1 of 3" in t for t in _canvas_texts(tab, "drawui"))

    tab._draw_add_point(*_TRI[0])
    root.update()
    assert any("corner 2 of 3" in t for t in _canvas_texts(tab, "drawui")), \
        "no progress shown after the first corner"
    assert "corner 2 of 3" in tab._step_note.cget("text")


def test_the_draw_overlay_is_not_counted_as_device_metal(tab, cockpit):
    """It is UI chrome. Tagging it "ov" would fold it into the layer accounting
    that test_every_layer_draws_its_own_objects checks."""
    app, root = cockpit
    for lay in tab._layers:
        lay["visible"] = False
    _draw(tab, *_TRI[:1])
    root.update()
    assert tab.canvas.find_withtag("drawui")
    assert not tab.canvas.find_withtag("ov")
    for lay in tab._layers:
        lay["visible"] = True


def test_escape_cancels_the_draw(tab, cockpit):
    app, root = cockpit
    _draw(tab, *_TRI[:1])
    assert tab._draw_pts
    tab._fire_key("Escape")                         # Esc over the canvas
    assert not tab._draw and not tab._draw_pts
    assert not tab._draw_var.get(), "the checkbox must clear with the mode"
    root.update()
    assert not tab.canvas.find_withtag("drawui")


def test_a_second_toggle_click_cancels_the_draw(tab):
    _draw(tab, *_TRI[:1])
    tab._draw_var.set(False)                        # the operator un-ticks it
    tab._toggle_draw()
    assert not tab._draw and not tab._draw_pts


def test_escape_outside_draw_mode_does_nothing(tab):
    """A key whose meaning depends on invisible state is worse than no key."""
    tab._fire_key("Escape")
    assert not tab._draw


def test_draw_and_edit_cannot_both_be_on(tab):
    """Both redefine the left click; together the click has no defined meaning."""
    tab._edit_var.set(True)
    tab._toggle_edit()
    tab._draw_var.set(True)
    tab._toggle_draw()
    assert tab._draw and not tab._edit and not tab._edit_var.get()

    tab._edit_var.set(True)
    tab._toggle_edit()
    assert tab._edit and not tab._draw and not tab._draw_var.get()
    tab._edit_var.set(False)
    tab._toggle_edit()


def test_corners_in_a_line_are_refused(tab, monkeypatch):
    """A zero-area triangle is not a flake, and it would hand the router a proxy
    with no interior to anchor contacts in."""
    routed = []
    monkeypatch.setattr(tab, "_do_route", lambda *a, **k: routed.append(1))
    _draw(tab, (10.0, 10.0), (20.0, 20.0), (30.0, 30.0))
    assert not routed, "a degenerate triangle reached the router"
    assert tab._draw, "stay in draw mode so the corners can be re-placed"
    assert tab._draw_pts == []


def test_the_legacy_pattern_refuses_a_drawn_triangle_rather_than_faking_it(
        tab, monkeypatch):
    """pipeline.autodraw_electrodes picks its own triangle and has no override,
    so the classic 3-term T cannot honour a drawn one. Routing the detector's
    triangle and passing it off as the operator's would be a silent lie."""
    ran = []
    monkeypatch.setattr(tab.bridge, "run_compute",
                        lambda *a, **k: ran.append(1))
    _set_pattern(tab, "3term")
    tab._do_route(75.0, 70.0, tri=np.array(_TRI))
    assert not ran, "the legacy path silently ignored the drawn triangle"
    _set_pattern(tab, "fet2")


# ---------------------------------------- provenance of an operator-drawn shape
#
# Nothing consumes this yet. It is recorded now because it cannot be recovered
# from the geometry afterwards: a later pass wants manual draws as training
# labels, and by then the fact that a human drew this one is simply gone.

def test_a_drawn_device_is_marked_as_operator_drawn(tab, monkeypatch):
    from beamxplorer.gui.tabs import autodraw_tab as ADT
    monkeypatch.setattr(ADT.prefs, "record_feedback", lambda *a, **k: None)
    tab._route_meta = {"eparams": {}, "epattern": "fet2", "forced": False,
                       "drawn": True}
    tab._on_routed(_device(tab)["res"])
    assert tab._devices[-1]["drawn"] is True

    tab._route_meta = {"eparams": {}, "epattern": "fet2", "forced": False,
                       "drawn": False}
    tab._on_routed(_device(tab)["res"])
    assert tab._devices[-1]["drawn"] is False, "a picked device is not drawn"


def test_the_operator_drawn_flag_survives_save_and_load(tab, cockpit,
                                                        monkeypatch, tmp_path):
    import json
    app, root = cockpit
    p = tmp_path / "d.adproj"
    _no_dialogs(tab, monkeypatch, p)
    _place(tab, edited=False)["drawn"] = True
    tab._save_project()
    _pump(root, lambda: tab._proj_path is not None, what="save")

    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["devices"][0]["elec_drawn"] is True, \
        "the .adproj dropped the provenance"

    tab._devices = []
    tab._load_project()
    _pump(root, lambda: len(tab._devices) == 1, what="load")
    assert tab._devices[0]["drawn"] is True


def test_the_feedback_log_records_that_the_shape_was_drawn(tab, monkeypatch):
    """In `context`, not as a new `kind`: kind is a documented enum and
    suggest_from_feedback learns from the accept/adjust events — a drawn device
    IS accepted, so a 'draw' kind would drop it out of the very thing it feeds."""
    from beamxplorer.gui.tabs import autodraw_tab as ADT
    events = []
    monkeypatch.setattr(ADT.prefs, "record_feedback",
                        lambda kind, pattern, params, **k:
                        events.append((kind, k.get("context"))))
    dev = _device(tab)
    dev["drawn"] = True
    tab._record_feedback("accept", dev)
    assert events, "nothing was logged"
    kind, ctx = events[0]
    assert kind == "accept", "a drawn device is still an accepted one"
    assert ctx["drawn"] is True
