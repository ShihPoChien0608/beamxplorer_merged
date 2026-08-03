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
from beamxplorer.electrodes import geometry as gy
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
    t._pending = None
    t._candidates = []
    t._align_polys = []
    t._pad_array = []
    t._route_queue = []
    t._routing_all = False
    t._tdrag = None
    t._edrag = None
    t._route_failed = False
    t._route_meta = {}
    t._draw = False
    t._draw_pts = []
    t._draw_var.set(False)
    t._draw_mode_label.set(t._DRAW_MODES[0][0])     # Route, as it is built
    t._measure = False
    t._measure_line = None
    t._mdrag = None
    t._measure_len_px = 0.0
    t._measure_var.set(False)
    t._measure_um.set("")
    t._edit = False
    t._edit_var.set(False)
    t._one_step_var.set(False)          # two-step is the default
    t._find_sec.set_open(False)
    t._align_sec.set_open(False)
    t._padarray_sec.set_open(False)
    t._pa_rows.set("3"); t._pa_cols.set("3")
    t._pa_pad.set("150"); t._pa_gap.set("100")
    t._align_thresh.set("")
    t._align_bright.set(True)
    t._align_view_only.set(False)
    t._align_marks_var.set(False)
    t._slice_var.set(False)
    t._find_min.set("2")
    t._find_max.set("0")
    t._find_cls.set("")
    t._find_gate.set(False)             # ML class gate off by default
    t._find_blob.set(False)
    t._update_gate()
    t._restore_layers([{k: lay[k] for k in ("key", "color", "visible",
                                            "gds_num")}
                       for lay in t._default_layers()])
    for field in (t._shape_len, t._shape_width, t._arm_len, t._arm_w,
                  t._etch_clear, t._min_feat, t._shape_aspect, t._neck_w,
                  t._neck_len, t._r_out, t._r_in, t._slot_deg, t._vpad_size,
                  t._vpad_dist):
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


#: A target triangle, well clear of the 200x200 test frame's edges. Its shortest
#: edge is 30 px, which matters to the corner-grab cap (see _target_vertex_at).
_TRI = ((60.0, 60.0), (90.0, 60.0), (75.0, 90.0))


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


# ------------------------------------------------- route ribbons (the edit model)

#: A lead's centreline: four cross-sections in a straight run, which is what the
#: router actually emits. Two would be too few to braid.
_LEAD_CL = [(10.0, 20.0), (30.0, 20.0), (50.0, 20.0), (70.0, 20.0)]


def _ribbon(centreline, half=3.0):
    """A lead built exactly the way the engine builds one: a centreline offset
    into a 2N-vertex outline by the engine's OWN offset_polyline. A hand-written
    polygon would prove nothing about the shapes this code really sees."""
    return np.asarray(gy.offset_polyline(np.asarray(centreline, float), half),
                      float)


def _place_ribbon(tab, edited=False):
    """A placed device whose single lead is a real offset ribbon."""
    res = SimpleNamespace(
        ok=True, pads=[], polys=[], channel=[], etch=[], exposure=[],
        triangle=np.array([[60.0, 60.0], [90.0, 60.0], [75.0, 90.0]]),
        outline=None, contacts=[], leads=[_ribbon(_LEAD_CL)],
        padrects=[], detected=[], msg="")
    tab._rebuild_polys(res)
    dev = {"res": res, "obst": [], "padc": [], "edited": edited, "eparams": {},
           "epattern": "fet2", "forced": False}
    tab._rebuild_obst(dev)
    tab._devices = [dev]
    tab._design_polys_px = tab._all_design_polys()
    return dev


def _handles(tab, cat):
    return [h for h in tab._edit_handles() if h[1] == cat]


def _add_action(tab, x, y):
    """The insert the right-click menu offers there -> (label, callable).

    Deliberately takes whatever the menu puts FIRST rather than asking for one
    by name: the bug was the menu offering the operator an edit that corrupts
    the thing they clicked, so the test has to be able to pick the wrong one."""
    for label, fn in tab._elec_context_actions(x, y):
        if label.startswith("Add"):
            return label, fn
    raise AssertionError(f"no insert offered at ({x}, {y})")


def _is_simple(poly) -> bool:
    """True if the closed polygon does not cross itself.

    A braid IS a self-intersection: the ribbon's two sides swap over, so an edge
    of one chain crosses an edge of the other. Uses the ENGINE's own segment
    test, so "crossing" means here what it means to the router. Edges that share
    a vertex are skipped — they touch by construction.
    """
    p = np.asarray(poly, float)
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if (i + 1) % n == j or (j + 1) % n == i:
                continue
            if gy._segments_intersect(p[i], p[(i + 1) % n],
                                      p[j], p[(j + 1) % n]):
                return False
    return True


def test_the_self_intersection_check_can_tell_the_two_apart():
    """The braid guard is only worth having if it can see a braid."""
    assert _is_simple([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert not _is_simple([(0, 0), (10, 10), (10, 0), (0, 10)])      # bowtie
    assert _is_simple(_ribbon(_LEAD_CL))


# ---------------------------------------- one model for a ribbon: bugs 6 and 7
#
# Both bugs were one root cause: two vertex-edit systems over one array, with
# incompatible invariants. The drag side read a lead as an offset outline whose
# centre `ci` is the midpoint of vertex `ci` and vertex `m-1-ci`, and skipped any
# poly with an odd vertex count. The menu side offered `np.insert` of ONE vertex
# into that same array — so the count went odd (every handle vanished, and a
# second insert brought them back) and the pairing was destroyed (the next drag
# moved two unrelated vertices together, and the ribbon crossed itself).

def test_a_lead_is_never_offered_a_bare_vertex_edit(tab):
    """The root cause, where it started: the menu offered a lead BOTH a
    bare-vertex insert and a cross-section insert. Only one of them can be right
    — a lead is metal laid down by offsetting a centreline, so a vertex on it has
    no side to belong to and no width to keep."""
    _place_ribbon(tab)
    labels = [l for l, _fn in tab._elec_context_actions(20.0, 20.0)]
    assert "Add cross-section here" in labels, \
        f"a lead must be editable by cross-section; got {labels}"
    assert "Add vertex here" not in labels, \
        "the menu still offers the edit that tears a lead's outline in half"
    assert "Remove this vertex" not in labels


def test_adding_a_vertex_to_a_lead_keeps_its_handles(tab):
    """Bug 6: right-click 'Add vertex here' on a lead made every drag handle on
    it DISAPPEAR, and clicking it a second time brought them back."""
    _place_ribbon(tab)
    before = len(_handles(tab, "leads"))
    assert before == len(_LEAD_CL), "a handle per cross-section, to begin with"

    label, fn = _add_action(tab, 20.0, 20.0)        # between two cross-sections
    fn()
    after = len(_handles(tab, "leads"))
    assert after == before + 1, \
        f"{label!r} left the lead with {after} handles, not {before + 1}"


def test_dragging_a_lead_handle_never_braids_the_ribbon(tab):
    """Bug 7: dragging a vertex made the lead BRAID — the ribbon crossed itself,
    which on a mask is a short.

    The ribbon is rebuilt from its centreline through offset_polyline after every
    edit now, so its two sides are two sides by construction and no drag can swap
    them over."""
    dev = _place_ribbon(tab)
    _add_action(tab, 20.0, 20.0)[1]()

    tab._edit = True
    hit = tab._edit_hit(20.0, 20.0)
    assert hit is not None, "the inserted cross-section is not draggable"
    assert hit["kind"] == "centre" and hit["cat"] == "leads"
    tab._edit_move(hit, 20.0, 45.0)                 # far off the original line

    poly = dev["res"].leads[0]
    assert len(poly) % 2 == 0, "a rebuilt ribbon always has two sides"
    assert _is_simple(poly), "the lead braided: its outline crosses itself"


def test_every_handle_of_a_lead_survives_being_dragged_away(tab):
    """The invariant behind bug 7, over the whole ribbon rather than one vertex:
    no single drag of any cross-section may leave the outline crossing itself."""
    for k in range(len(_LEAD_CL)):
        dev = _place_ribbon(tab)
        tab._edit = True
        cx, cy = _LEAD_CL[k]
        hit = tab._edit_hit(cx, cy)
        assert hit is not None, f"cross-section {k} has no handle"
        tab._edit_move(hit, cx + 12.0, cy + 28.0)
        assert _is_simple(dev["res"].leads[0]), \
            f"dragging cross-section {k} braided the lead"


def test_a_bare_vertex_insert_is_refused_on_a_lead(tab):
    """The backstop behind the menu. This is the call that used to tear the two
    sides apart, so it has to refuse even when reached directly — otherwise the
    invariant holds only as long as every caller remembers it."""
    dev = _place_ribbon(tab)
    before = np.array(dev["res"].leads[0], float)
    assert tab._elec_edge_at(20.0, 23.0) is None, \
        "a lead's edge is not a plain-polygon edge to insert into"

    tab._elec_insert_vertex(dev, "leads", 0, 0, 20.0, 23.0)
    assert np.allclose(dev["res"].leads[0], before), \
        "a bare vertex went into a lead — its outline no longer has two sides"
    assert _handles(tab, "leads"), "the lead lost its handles"


def test_a_dragged_lead_keeps_its_width(tab):
    """What the centreline model is FOR: the half-widths are carried through the
    rebuild, so correcting a route's path never quietly re-sizes the metal."""
    dev = _place_ribbon(tab)
    tab._edit = True
    _, half_before = tab._elec_recover_centre(dev["res"].leads[0])
    tab._edit_move(tab._edit_hit(30.0, 20.0), 34.0, 33.0)
    _, half_after = tab._elec_recover_centre(dev["res"].leads[0])
    assert np.allclose(half_before, half_after), "the lead changed width"


def test_a_tapered_lead_stays_tapered_through_an_edit(tab):
    """offset_polyline takes a PER-VERTEX half-width, and the widened lead the
    generator emits (wide_mult) is exactly that. Rebuilding with a scalar would
    silently square off every taper on the chip."""
    dev = _place_ribbon(tab)
    taper = np.array([2.0, 3.0, 5.0, 9.0])
    dev["res"].leads[0] = np.asarray(
        gy.offset_polyline(np.asarray(_LEAD_CL, float), taper), float)
    tab._rebuild_polys(dev["res"])
    tab._edit = True
    tab._edit_move(tab._edit_hit(30.0, 20.0), 30.0, 26.0)
    _, half_after = tab._elec_recover_centre(dev["res"].leads[0])
    assert np.allclose(half_after, taper), "the taper was flattened by an edit"


def test_a_plain_polygon_is_still_edited_vertex_by_vertex(tab):
    """The other half of the model. An etch shape has no centreline to recover,
    so its handles are its own vertices and the menu offers vertex edits."""
    dev = _place(tab, edited=False)
    labels = [l for l, _fn in tab._elec_context_actions(44.0, 40.0)]
    assert "Add vertex here" in labels, f"got {labels}"
    assert "Add cross-section here" not in labels
    kinds = {h[3] for h in tab._edit_handles() if h[1] == "etch"}
    assert kinds == {"vertex"}


def test_an_odd_lead_from_an_older_build_still_has_handles(tab):
    """A project saved after the old bare insert holds a lead with an ODD vertex
    count, which no offset_polyline output ever has. There is no centreline to
    recover from it, so it degrades to plain vertex editing — the one thing it
    must not do is what it used to do, which is silently lose every handle."""
    dev = _place_ribbon(tab)
    dev["res"].leads[0] = np.insert(dev["res"].leads[0], 1, [20.0, 26.0], axis=0)
    handles = _handles(tab, "leads")
    assert handles, "an odd lead lost its handles again"
    assert {h[3] for h in handles} == {"vertex"}, \
        "an odd lead cannot be read as a centreline and must not pretend to be"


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
    e = tab._elec_edge_at(34.0, 30.0)                   # an edge of the channel
    assert e is not None
    tab._elec_insert_vertex(*e)
    assert dev["edited"] is True


def test_a_cross_section_edit_marks_the_device_edited(tab):
    """The same guard on the ribbon half of the model: a lead is edited through
    its cross-sections, and that is a geometry change like any other."""
    dev = _place(tab, edited=False)
    s = tab._elec_center_seg_at(24.0, 24.0)             # the lead's centreline
    assert s is not None
    tab._elec_insert_center(*s)
    assert dev["edited"] is True


# ------------------------------------------------------------------- layout
#
# The workbench canvas only grows if it is ALONE in the left column: a sibling
# section there competes with it for height and takes whatever it asks for.
# Frame Source and Scan & Stitch used to sit in that stack, and held the canvas
# at its bare request on a 1080p screen — measured at 1728x972 (what the cockpit
# opens at on 1920x1080): 1298x380, a 3.42:1 letterbox strip. With the source
# moved to a toolbar row inside the workbench and Scan & Stitch collapsed into
# the side column: 1236x632, a 1.96:1 view with 66% more area.
#
# These are structural rather than pixel assertions on purpose: the cockpit
# fixture is withdrawn (so nothing has a true size) and a second Tk root in one
# process is flaky. The structure is what regressed, and what has to hold.

def _under(w, ancestor) -> bool:
    while w is not None:
        if w is ancestor:
            return True
        w = w.master
    return False


def test_the_workbench_column_holds_nothing_but_the_workbench(tab):
    """Anything packed beside the canvas is height the canvas does not get."""
    left = tab._wb_sec.master
    kids = left.winfo_children()
    assert kids == [tab._wb_sec], \
        f"something else is sharing the canvas's column: {kids}"


def test_the_frame_source_is_a_toolbar_over_the_view(tab):
    """It is one row of controls; as its own Section it cost ~120 px of canvas."""
    assert _under(tab._upp, tab._wb_sec), "the scale field left the workbench"
    assert _under(tab._grab_btn, tab._wb_sec)
    assert _under(tab._open_btn, tab._wb_sec)


def test_the_side_column_scrolls(tab):
    """Stacked, the side sections are ~1130 px against the ~790 a 1080p window
    leaves. Before it scrolled, the Run Strip's last step sat below the window —
    and a step that cannot be reached is a step that does not exist."""
    for name, w in (("Generate", tab._gen_btn),
                    ("Expose", tab._steps["expose"])):
        assert _under(w, tab._side.body), f"{name} is outside the scroller"


def test_scan_lives_in_a_popup_off_the_canvas(tab, cockpit):
    """Scan & Stitch is a chip-start task that used to charge the canvas ~200 px as
    a rail section; it is now the 'Scan…' toolbar popup. Its STATE persists off the
    canvas (calibration is read by _do_scan and by test_scan_calib) and the run
    button + note are built only when the popup opens."""
    app, root = cockpit
    # State fields exist and hold their defaults, without anything on the canvas.
    assert tab._grid.get() == "2x2" and tab._overlap.get() == "30"
    assert not _under(tab._grid, tab._side.body), "scan fields leaked into the rail"
    assert tab._scan_btn is None, "the run button is built with the popup, not before"

    dlg = tab._scan_dialog()
    root.update()
    try:
        assert tab._scan_btn is not None and tab._scan_btn.winfo_exists(), \
            "the popup did not build the Scan Chip button"
        # the popup's entries drive the SAME vars the scan reads
        tab._grid.var.set("3x3")
        assert tab._grid.get() == "3x3"
    finally:
        dlg.destroy()
        root.update()
    # After close, the run button is gone but the state (vars) is intact.
    assert not tab._scan_ui("_scan_btn"), "a dead popup widget is still referenced"
    assert tab._grid.get() == "3x3"
    tab._grid.var.set("2x2")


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


def test_slicing_writes_one_gds_per_device_with_local_marks(tab, cockpit, monkeypatch,
                                                            tmp_path):
    """Slicing mode: each device becomes its own <name>_devN.gds so the litho tool can
    expose them separately, and (with marks on) each slice carries its own local cross
    fiducials (GDS layer 63) for per-area alignment."""
    app, root = cockpit
    out = tmp_path / "chip.gds"
    _no_dialogs(tab, monkeypatch, out)
    tab._devices = [_device(tab, edited=False), _device(tab, edited=False)]
    tab._slice_var.set(True)
    tab._align_marks_var.set(True)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="sliced gds export")

    paths, _counts = done[0]
    assert isinstance(paths, (list, tuple)) and len(paths) == 2, paths
    for p in paths:
        assert __import__("os").path.exists(p), p
        layers = {rec[0] for rec in gx.read_gds(p)}
        assert 63 in layers, f"each slice must carry its local alignment marks: {layers}"


def test_slicing_off_writes_a_single_file(tab, cockpit, monkeypatch, tmp_path):
    """Default (unsliced) export is one file -- the historical shape -- so callers that
    expect (path, counts) are unaffected."""
    app, root = cockpit
    out = tmp_path / "chip.gds"
    _no_dialogs(tab, monkeypatch, out)
    tab._devices = [_device(tab, edited=False), _device(tab, edited=False)]
    tab._slice_var.set(False)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="single gds export")
    path, _counts = done[0]
    assert not isinstance(path, (list, tuple)) and out.exists()


def test_pad_array_generates_and_exports_on_the_contact_layer(tab, cockpit, monkeypatch,
                                                              tmp_path):
    """A generated pad grid draws as an overlay and exports on the contact layer (7) --
    even with no device (it is the landing grid a device would route to)."""
    app, root = cockpit
    tab._img = np.zeros((400, 400), np.uint8)
    tab._view = [0.0, 0.0, 400.0, 400.0]
    tab._upp.set("0.5")                                  # 2 px/µm
    tab._pa_rows.set("2"); tab._pa_cols.set("3")
    tab._pa_pad.set("150"); tab._pa_gap.set("100")
    tab._gen_padarray()
    assert len(tab._pad_array) == 6

    out = tmp_path / "pads.gds"
    _no_dialogs(tab, monkeypatch, out)
    tab._devices = []                                    # pad-array-only export
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="pad array export")
    layers = {rec[0] for rec in gx.read_gds(str(out))}
    assert 7 in layers, f"the pad array must export on the contact layer 7: {layers}"


def test_pad_array_omit_centre_leaves_a_hole(tab):
    """The 3x3-minus-centre ring: a device sits in the middle and the pads ring it."""
    tab._img = np.zeros((400, 400), np.uint8)
    tab._view = [0.0, 0.0, 400.0, 400.0]
    tab._pa_rows.set("3"); tab._pa_cols.set("3")
    tab._pa_skip_center.set(True)
    tab._gen_padarray()
    assert len(tab._pad_array) == 8
    cens = [tuple(((p.min(0) + p.max(0)) / 2.0).round(3)) for p in tab._pad_array]
    mid = tuple(np.round(np.mean(np.vstack(tab._pad_array), axis=0), 3))
    assert mid not in cens, "the centre cell must be empty"
    tab._pa_skip_center.set(False)       # the tab fixture is shared -- leave it as found


def test_pad_array_omit_centre_on_an_even_grid_refuses_and_keeps_the_old_array(tab, monkeypatch):
    """A 4x4 has no centre cell. The tab must report it, not silently pick one of the four
    middle pads -- and must not wipe the array the operator already has."""
    tab._img = np.zeros((400, 400), np.uint8)
    tab._view = [0.0, 0.0, 400.0, 400.0]
    tab._pa_rows.set("3"); tab._pa_cols.set("3")
    tab._pa_skip_center.set(False)
    tab._gen_padarray()
    before = list(tab._pad_array)
    assert len(before) == 9

    said = []
    monkeypatch.setattr(tab, "_set_status", lambda text, color=None: said.append(text))
    tab._pa_rows.set("4"); tab._pa_cols.set("4")
    tab._pa_skip_center.set(True)
    tab._gen_padarray()
    assert len(tab._pad_array) == len(before)            # unchanged, not a wrong 15/16
    assert said and "centre" in said[-1].lower()


# ------------------------------------------------------------------- DRC gate

def _short_the_device(tab, dev):
    """Give the device a second terminal whose contact sits on top of the first -- the
    reduced form of the Hall failure, two terminals fused into one piece of metal."""
    res = dev["res"]
    res.contacts = list(res.contacts) + [np.asarray(res.contacts[0], float).copy()]
    res.leads = list(res.leads) + [_sq(70, 70)]
    tab._rebuild_polys(res)
    tab._rebuild_obst(dev)
    tab._design_polys_px = tab._all_design_polys()


def test_export_warns_before_writing_a_device_with_shorted_terminals(tab, cockpit,
                                                                     monkeypatch, tmp_path):
    """Export is the irreversible step, so it is the last place to catch a short."""
    app, root = cockpit
    out = tmp_path / "shorted.gds"
    asked = _no_dialogs(tab, monkeypatch, out, confirm=False)   # operator says "Go back"
    dev = _place(tab)
    _short_the_device(tab, dev)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    assert asked, "a shorted device must raise a confirmation, not export silently"
    assert not out.exists(), "declining the warning must not write the GDS"
    assert not done


def test_export_proceeds_when_the_operator_accepts_the_short(tab, cockpit, monkeypatch,
                                                             tmp_path):
    """It warns, it does not block: Force deliberately emits touching leads, so refusing
    outright would break that workflow."""
    app, root = cockpit
    out = tmp_path / "anyway.gds"
    _no_dialogs(tab, monkeypatch, out, confirm=True)            # "Export anyway"
    dev = _place(tab)
    _short_the_device(tab, dev)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="export after accepting the DRC warning")
    assert out.exists()


def test_a_clean_device_exports_with_no_drc_prompt(tab, cockpit, monkeypatch, tmp_path):
    """The gate must be silent on good designs, or it trains people to click through it."""
    app, root = cockpit
    out = tmp_path / "clean.gds"
    asked = _no_dialogs(tab, monkeypatch, out, confirm=True)
    _place(tab)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="clean export")
    assert not asked, f"a clean device must not prompt: {asked}"
    assert out.exists()


def test_no_profile_means_the_export_drc_checks_hard_shorts_only(tab, cockpit, monkeypatch,
                                                                 tmp_path):
    """Adopting a process profile is what opts you into the stricter min-gap check. With
    no profile the behaviour must be exactly what it was before profiles existed."""
    app, root = cockpit
    out = tmp_path / "noprofile.gds"
    asked = _no_dialogs(tab, monkeypatch, out, confirm=True)
    assert tab._profile is None
    _place(tab)                                   # a clean, non-shorted device
    seen = []
    real = tab._mods["drc"].check_device
    monkeypatch.setattr(tab._mods["drc"], "check_device",
                        lambda r, **k: (seen.append(k.get("clearance", 0.0)), real(r, **k))[1])
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="export with no profile")
    assert seen == [0.0], f"expected a 0.0 clearance without a profile, got {seen}"
    assert not asked


def test_a_process_profile_supplies_the_export_drc_min_gap(tab, cockpit, monkeypatch,
                                                           tmp_path):
    """With a profile loaded, the gate asks 'will this survive lift-off?' instead of only
    'is this a hard short?'."""
    from beamxplorer.electrodes.process import ProcessProfile

    app, root = cockpit
    out = tmp_path / "profile.gds"
    _no_dialogs(tab, monkeypatch, out, confirm=True)
    tab._upp.set("0.5")                                     # 2 px/µm
    tab._profile = ProcessProfile(name="t", liftoff_min_gap_um=3.0)
    _place(tab)
    seen = []
    real = tab._mods["drc"].check_device
    monkeypatch.setattr(tab._mods["drc"], "check_device",
                        lambda r, **k: (seen.append(k.get("clearance", 0.0)), real(r, **k))[1])
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="export with a profile")
    assert seen == [6.0], f"3 um at 2 px/um should be a 6 px clearance, got {seen}"
    tab._profile = None                                     # the tab fixture is shared


def test_export_writes_the_terminal_map_beside_the_gds(tab, cockpit, monkeypatch, tmp_path):
    """The map travels with the GDS -- without it, which pad is which lives only in the
    operator's head, and it is read weeks later at a probe station."""
    import json
    app, root = cockpit
    out = tmp_path / "withmap.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="export with terminal map")
    side = tmp_path / "withmap.terminals.json"
    assert side.exists(), "no terminal map written next to the GDS"
    doc = json.loads(side.read_text(encoding="utf-8"))
    assert doc["devices"] == 1 and len(doc["terminals"]) == 1
    assert doc["terminals"][0]["contact_um"] is not None


def test_a_terminal_map_failure_does_not_lose_the_gds(tab, cockpit, monkeypatch, tmp_path):
    """The sidecar is a convenience; the GDS is the deliverable. A broken map must never
    take the export down with it."""
    app, root = cockpit
    out = tmp_path / "stillwritten.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab)
    boom = tab._mods["terminalmap"]
    monkeypatch.setattr(boom, "write_terminal_map",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope")))
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="export despite a broken terminal map")
    assert out.exists(), "the GDS must still be written"


def test_clear_pad_array_empties_it(tab):
    tab._img = np.zeros((400, 400), np.uint8)
    tab._view = [0.0, 0.0, 400.0, 400.0]
    tab._gen_padarray()
    assert tab._pad_array
    tab._clear_padarray()
    assert tab._pad_array == []


# ----------------------------------------------------------------- hotkeys

def test_every_canvas_key_resolves_to_an_action_and_sequences(tab):
    """The registry is the single source of truth for both the binding and the Help hint,
    so every entry must resolve to a callable, at least one Tk sequence, and Help text."""
    for key, label, what in tab._canvas_keys():
        assert tab._key_action(key) is not None, f"{key} has no action"
        assert tab._key_seqs(key), f"{key} has no key sequence"
        assert label and what, f"{key} missing Help text"


def test_ctrl_keys_bind_both_cases(tab):
    """Ctrl+S must fire whether or not Shift / Caps is down."""
    seqs = tab._key_seqs("Control-s")
    assert "<Control-s>" in seqs and "<Control-S>" in seqs


def test_plus_minus_cover_shift_and_numpad(tab):
    assert set(tab._key_seqs("plus")) >= {"<plus>", "<equal>", "<KP_Add>"}
    assert set(tab._key_seqs("minus")) >= {"<minus>", "<KP_Subtract>"}


def test_the_new_hotkeys_are_documented(tab):
    hint = tab._key_hint_text()
    for token in ("Ctrl+S", "Ctrl+O", "Ctrl+E", "Del", "+", "-"):
        assert token in hint, f"{token} missing from the Help hint"


def test_zoom_key_zooms_about_the_centre_and_reverses(tab):
    tab._img = np.zeros((200, 200), np.uint8)
    tab._view = [0.0, 0.0, 200.0, 200.0]
    before = tab._view[2] - tab._view[0]
    tab._zoom_view(0.8)                                  # in
    assert (tab._view[2] - tab._view[0]) < before
    assert (tab._view[0] + tab._view[2]) / 2 == pytest.approx(100.0), "centre held"
    tab._zoom_view(1.25)                                 # out -> back (0.8 * 1.25 == 1)
    assert (tab._view[2] - tab._view[0]) == pytest.approx(before)


def test_delete_clears_the_pick_but_not_committed_devices(tab):
    dev = _device(tab, edited=False)
    tab._devices = [dev]
    tab._img = np.zeros((200, 200), np.uint8)
    tab._pending = {"tri": np.asarray(_TRI, float), "outline": None, "click": (75.0, 70.0)}
    tab._last_click = (75.0, 70.0)
    tab._delete_key()
    assert tab._pending is None and tab._last_click is None
    assert tab._devices == [dev], "committed devices must survive Del (there is no undo)"


def test_pad_overlay_merges_onto_the_contact_layer(tab, cockpit, monkeypatch, tmp_path):
    """The device metal is one single-metal lift-off deposition, so the pad landing rects
    export on the SAME GDS layer as the contacts (7), not a separate pad layer (was 2)."""
    app, root = cockpit
    assert gx.LAYER_MAP["pad"]["layer"] == gx.LAYER_MAP["contact"]["layer"] == 7
    out = tmp_path / "dev.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab, edited=False)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="gds export")
    layers = {rec[0] for rec in gx.read_gds(str(out))}
    assert 7 in layers, f"contacts + pads must be on layer 7: {layers}"
    assert 2 not in layers, f"the old separate pad layer 2 must be gone: {layers}"


# ----------------------------------------------- alignment layer from the image

def _bright_square_img(np, side=200, lo=40, hi=160):
    """A dark frame with one bright square -- one thresholdable feature."""
    im = np.zeros((side, side), np.uint8)
    im[lo:hi, lo:hi] = 255
    return im


def test_alignment_layer_from_image_exports_to_layer_63(tab, cockpit, monkeypatch,
                                                        tmp_path):
    """The scanned/loaded image's own features become the GDS alignment layer (63),
    the registration reference for the maskless-litho tool."""
    app, root = cockpit
    np = tab._mods["np"]
    tab._img = _bright_square_img(np)
    tab._view = [0.0, 0.0, 200.0, 200.0]

    tab._align_bright.set(True)
    tab._gen_align()
    assert len(tab._align_polys) >= 1, "a bright square must yield an alignment feature"

    out = tmp_path / "align.gds"
    _no_dialogs(tab, monkeypatch, out)
    _place(tab, edited=False)                    # a device rides alongside the layer
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="gds export")
    layers = {rec[0] for rec in gx.read_gds(str(out))}
    assert 63 in layers, f"the alignment layer (63) is missing: {layers}"


def test_alignment_layer_exports_with_no_device(tab, cockpit, monkeypatch, tmp_path):
    """The alignment layer is a registration reference in its own right: exporting
    it must NOT require a routed device."""
    app, root = cockpit
    np = tab._mods["np"]
    tab._img = _bright_square_img(np)
    tab._view = [0.0, 0.0, 200.0, 200.0]
    tab._gen_align()
    assert tab._align_polys and not tab._devices

    out = tmp_path / "align_only.gds"
    _no_dialogs(tab, monkeypatch, out)
    done = []
    monkeypatch.setattr(tab, "_exported", lambda r: done.append(r))
    tab._export_gds()
    _pump(root, lambda: done, what="align-only gds export")
    assert out.exists() and out.stat().st_size > 0
    assert 63 in {rec[0] for rec in gx.read_gds(str(out))}


def test_clear_alignment_layer_empties_it(tab):
    np = tab._mods["np"]
    tab._img = _bright_square_img(np)
    tab._view = [0.0, 0.0, 200.0, 200.0]
    tab._gen_align()
    assert tab._align_polys
    tab._clear_align()
    assert tab._align_polys == []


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


def test_rect_bar_exposes_length_width_and_n_terminals(tab):
    """The rectangle bar takes its own length + width into shape_params, and the
    N-electrodes count into n_terminals (ppu = 2 px/µm in the fixture)."""
    _set_pattern(tab, "rect_bar")
    # N electrodes is a rect_bar field now, packed on the main panel.
    assert tab._nterm.winfo_manager() != "", "N electrodes must show for rect_bar"

    tab._shape_len.set("50")
    tab._shape_width.set("15")
    tab._nterm.set("6")
    P = tab._read_params()
    assert P["shape_params"] == {"length": 100.0, "width": 30.0}
    assert P["n_terminals"] == 6

    # Blank width is omitted, so the generator auto-fits it (never sent as 0).
    tab._shape_width.set("")
    assert "width" not in (tab._read_params()["shape_params"] or {})
    for f in (tab._shape_len, tab._shape_width):
        f.set("")


def test_hall_bar_exposes_its_channel_and_arm_dimensions(tab):
    """The Hall bar used to be sized ONLY by aspect — no way to ask for a given L x W.
    Length/width/arm dimensions now reach shape_params (ppu = 2 px/µm in the fixture)."""
    _set_pattern(tab, "hallbar")
    tab._shape_len.set("75")
    tab._shape_width.set("20")
    tab._arm_len.set("6")
    tab._arm_w.set("2.5")
    assert tab._read_params()["shape_params"] == {
        "length": 150.0, "width": 40.0, "arm_len": 12.0, "arm_w": 5.0}
    for f in (tab._shape_len, tab._shape_width, tab._arm_len, tab._arm_w):
        f.set("")


def test_edge_clearance_and_min_feature_apply_to_every_etched_shape(tab):
    """Both are process limits, not per-shape quirks, so every etched shape offers them."""
    from beamxplorer.gui.tabs import autodraw_tab as ADT
    assert set(ADT._ETCH_SHAPES_GUI) == set(gen.ETCH_SHAPES), (
        "the shared-param shape list has drifted from the engine registry")
    for shape in gen.ETCH_SHAPES:
        _set_pattern(tab, shape)
        tab._etch_clear.set("4")
        tab._min_feat.set("1.5")
        sp = tab._read_params()["shape_params"]
        assert sp["margin"] == 8.0 and sp["min_width"] == 3.0, (shape, sp)
    for f in (tab._etch_clear, tab._min_feat):
        f.set("")


# ------------------------------------------------------- hover descriptions

def test_every_method_pattern_and_param_has_a_hover_description(tab):
    """A method, pattern or parameter added without a tooltip is a gap the operator
    only finds by hovering and getting nothing. This guard caught the legacy '3term'
    pattern the day it was written -- keep it."""
    for m in ("v2", "v1", "smart", "opencv"):
        assert tab._METHOD_DESC.get(m), f"method {m} has no description"
    for _label, code in tab._patterns:
        assert tab._PATTERN_DESC.get(code), f"pattern {code} has no description"
    fields = {f for f, _ in tab._param_rows} | {r[0] for r in tab._settings_rows}
    for f in fields:
        assert tab._field_desc.get(f), "a parameter field has no hover description"


def test_pattern_tooltip_tracks_the_current_selection(tab):
    """The pattern tip is dynamic: ONE hover-binding resolves to whatever pattern is
    selected, so it can never fall out of sync with the dropdown."""
    from beamxplorer.gui import widgets as W
    tip = W.Tooltip(tab._pattern_combo,
                    lambda: tab._PATTERN_DESC.get(tab._pattern_code(), ""))
    for label, code in tab._patterns:
        tab._pattern_label.set(label)
        assert tip._resolve() == tab._PATTERN_DESC[code]


def test_tooltip_popup_builds_and_clears(tab):
    """The popup appears on demand and tears down cleanly -- no leaked Toplevel, and
    a blank description shows nothing rather than an empty box."""
    from beamxplorer.gui import widgets as W
    tip = W.Tooltip(tab._wire, "hover me")
    tip._show()
    assert tip._tip is not None
    tip._hide()
    assert tip._tip is None

    blank = W.Tooltip(tab._gap, "")
    blank._show()
    assert blank._tip is None, "an empty description must not pop an empty card"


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
    Settings.

    Asks the geometry MANAGER, not `winfo_ismapped`. The cockpit fixture's root
    is withdrawn, and under a withdrawn toplevel ismapped is 0 for every widget
    whatever its state — so this guard used to pass no matter what was on the
    panel, which is the one thing a guard must never do.
    """
    app, root = cockpit
    for _label, code in tab._patterns:
        _set_pattern(tab, code)
        root.update()
        for row in tab._settings_rows:
            assert not row[0].winfo_manager(), \
                f"{row[2]} is on the panel for {code}"


def test_the_panel_shows_the_params_that_do_apply(tab, cockpit):
    """The other half of the claim above: a guard that only ever checks things
    are absent is satisfied by a panel with nothing on it at all."""
    app, root = cockpit
    _set_pattern(tab, "fetn")
    root.update()
    shown = [w for w, pats in tab._param_rows if w.winfo_manager()]
    assert tab._wire in shown and tab._nterm in shown, \
        "the N-term FET panel is missing the params it is tuned by"
    assert tab._hallpairs not in shown, "Hall pairs is not an N-term FET param"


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


def test_the_key_list_is_documented_off_the_canvas(tab, cockpit):
    """The canvas hint that shows the keys is destroyed by the first _render_view
    (`canvas.delete("all")`), so the durable record must live somewhere else — now
    the Help popup. A key documented only on the canvas is invisible in every state
    that matters."""
    app, root = cockpit
    tab._repaint()                                  # what wipes the canvas hint
    root.update()
    assert not any("WASD" in t for t in _canvas_texts(tab)), \
        "the key list is a canvas item again — the next repaint deletes it"

    dlg = tab._help_dialog()
    root.update()
    try:
        texts = _texts(dlg)
        assert any("WASD" in t for t in texts), "Help does not list the pan keys"
        assert any("G" in t for t in texts), "Help does not list the G key"
    finally:
        dlg.destroy()
        root.update()


def test_the_help_text_lists_every_key_that_is_bound(tab):
    """So a key cannot be added without the operator being told about it. The Help
    popup renders `_key_hint_text()`, so asserting on that is asserting on Help."""
    txt = tab._key_hint_text()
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
    _pend(tab)
    tab._route_failed = True
    tab._set_image(np.zeros((120, 120), np.uint8))
    root.update()
    assert tab._last_click is None and tab._last_tri is None
    assert tab._pending is None, "the target still points into the old frame"
    assert not tab.canvas.find_withtag("pend"), "the old target is still drawn"
    assert tab._gen_btn.instate(["disabled"])
    assert tab._force_btn.instate(["disabled"])


# ------------------------------------------------------- two-step generation
#
# A click fits a TARGET and draws it; Generate turns that target into metal.
# Routing on the click reads as faster and is, right up until the detector fits
# the wrong shape — the case the draw tool and Force both exist for — and then
# the route was wasted work on a proxy that had to be thrown away anyway.

def _pend(tab, tri=_TRI, outline=None, click=(75.0, 70.0)):
    """The state a two-step click leaves behind, without running a detector."""
    tab._target_picked(click[0], click[1], "v2",
                       (np.array(tri, float), outline, None, 0.0))
    return tab._pending


def test_a_click_fits_a_target_instead_of_routing_it(tab, monkeypatch):
    """The headline default."""
    routed, picked = [], []
    monkeypatch.setattr(tab, "_do_route", lambda *a, **k: routed.append(a))
    monkeypatch.setattr(tab, "_pick_target", lambda ix, iy: picked.append((ix, iy)))
    tab._route(120.0, 120.0)
    assert picked == [(120.0, 120.0)], "the click never reached the fitter"
    assert routed == [], "the click routed; two-step is not the default"


def test_one_step_routes_on_the_click(tab, monkeypatch):
    """The way out, for anyone whose flakes the detector gets right first time."""
    routed = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k:
                        routed.append((ix, iy, tri)))
    tab._one_step_var.set(True)
    tab._route(120.0, 120.0)
    assert routed == [(120.0, 120.0, None)], \
        "one-step must route on the click and let the detector pick"


def test_a_two_step_click_fits_through_the_compute_thread(tab, cockpit,
                                                          monkeypatch):
    """Step 1 fits on a compute thread and comes back through the bridge. That
    hand-off is the one link the stubbed tests above cannot see, and a click that
    never produces a target is a workbench that does nothing at all."""
    app, root = cockpit
    monkeypatch.setattr(tab, "_fit_target",
                        lambda *a, **k: (np.array(_TRI, float), None, None, 0.0))
    tab._route(75.0, 70.0)                          # the real click path
    _pump(root, lambda: tab._pending is not None, what="the target to be fitted")
    assert np.allclose(tab._pending["tri"], _TRI)
    assert tab._pending["click"] == (75.0, 70.0)
    assert tab._pending["dev"] is None, "step 1 must not bind a device"
    assert not tab._devices, "the click routed instead of only fitting"
    assert not tab._gen_btn.instate(["disabled"]), \
        "a fitted target must leave Generate live"


def test_the_legacy_pattern_still_routes_on_the_click(tab, monkeypatch):
    """Two-step hands the target back as `tri`, and the classic 3-term T refuses
    a `tri` because it picks its own triangle from the click. So two-step must
    not apply to it — offering corner handles for a shape it cannot honour would
    promise a correction that is then silently dropped, and every Generate on the
    pattern would be refused outright."""
    routed, picked = [], []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k:
                        routed.append((ix, iy, tri)))
    monkeypatch.setattr(tab, "_pick_target", lambda ix, iy: picked.append(1))
    _set_pattern(tab, "3term")
    try:
        tab._route(120.0, 120.0)
    finally:
        _set_pattern(tab, "fet2")
    assert picked == [], "the legacy pattern was offered a target it cannot use"
    assert routed == [(120.0, 120.0, None)], "the legacy click must still route"


def test_the_fitted_target_is_drawn_with_draggable_corners(tab, cockpit):
    app, root = cockpit
    _pend(tab)
    root.update()
    assert tab.canvas.find_withtag("pend"), "the fitted target is invisible"
    assert not tab._devices, "step 1 placed a device; it must only fit"
    for vi, (vx, vy) in enumerate(_TRI):
        assert tab._target_vertex_at(vx, vy) == vi, f"corner {vi} is not grabbable"


def test_generate_routes_the_pending_target(tab, monkeypatch):
    seen = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k:
                        seen.append((ix, iy, tri)))
    _pend(tab)
    tab._reroute()                                  # the Generate button / G key
    assert seen, "Generate did nothing with the fitted target"
    ix, iy, tri = seen[0]
    assert (ix, iy) == (75.0, 70.0), "routed somewhere other than the pick"
    assert np.allclose(tri, _TRI), "Generate re-picked instead of using the fit"


def test_dragging_a_target_corner_changes_what_gets_routed(tab, monkeypatch):
    """The entire point: correct the shape BEFORE paying for a route."""
    seen = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k:
                        seen.append((tri, k.get("drawn"))))
    _pend(tab)
    vi = tab._target_vertex_at(60.0, 60.0)
    assert vi is not None
    tab._target_move(vi, 40.0, 45.0)
    assert np.allclose(tab._pending["tri"][vi], (40.0, 45.0))

    tab._reroute()
    tri, drawn = seen[0]
    assert np.allclose(tri[vi], (40.0, 45.0)), "the correction was thrown away"
    assert drawn is True, \
        "a shape the operator corrected came from them, not from the detector"


def test_a_zoomed_out_target_is_clicked_not_grabbed(tab):
    """auto_pattern's cap, and the reason for it: zoomed out, a flake is a few
    pixels across and every corner sits within a grab radius of the click. Without
    the cap a click meant to pick would grab whichever corner was nearest."""
    _pend(tab, tri=((100.0, 100.0), (104.0, 100.0), (102.0, 104.0)))
    assert tab._target_vertex_at(102.0, 102.0) is None, \
        "a click inside a tiny target grabbed a corner instead of picking"
    assert tab._target_vertex_at(100.0, 100.0) == 0, \
        "a click right on a corner must still grab it"


def test_the_target_overlay_is_not_counted_as_device_metal(tab, cockpit):
    """It is UI chrome, like the draw overlay: "ov" is what the layer accounting
    counts, and a target is not metal."""
    app, root = cockpit
    for lay in tab._layers:
        lay["visible"] = False
    _pend(tab)
    root.update()
    assert tab.canvas.find_withtag("pend")
    assert not tab.canvas.find_withtag("ov")
    for lay in tab._layers:
        lay["visible"] = True


def test_re_generating_replaces_the_device_it_made(tab, monkeypatch):
    """The target stays live after Generate so the shape can still be corrected.
    Routing it again must REPLACE the device it made — two devices on one flake
    is two overlapping metal sets on the mask."""
    monkeypatch.setattr(tab, "_record_feedback", lambda *a, **k: None)
    tab._route_meta = {"eparams": {}, "epattern": "fet2", "forced": False,
                       "drawn": False}
    tab._on_routed(_device(tab)["res"])
    assert len(tab._devices) == 1
    first = tab._devices[0]
    assert tab._pending is not None, "the target must stay live after Generate"
    assert tab._pending["dev"] is first

    seen = []
    monkeypatch.setattr(tab, "_do_route", lambda *a, **k: seen.append(1))
    tab._reroute()
    assert seen, "Generate did not re-route the target"
    assert first not in tab._devices, "the device it replaced was left behind"


def test_removing_a_device_takes_its_target_with_it(tab, monkeypatch):
    """Clicking a placed flake removes it. Leaving the target behind would leave
    Generate aimed at a device that no longer exists."""
    monkeypatch.setattr(tab, "_record_feedback", lambda *a, **k: None)
    tab._route_meta = {"eparams": {}, "epattern": "fet2", "forced": False}
    tab._on_routed(_device(tab)["res"])
    assert tab._pending is not None
    tab._route(75.0, 70.0)                          # click inside its triangle
    assert not tab._devices
    assert tab._pending is None, "the removed device's target is still live"


def test_a_two_step_device_keeps_the_outline_traced_for_its_target(tab):
    """The traced boundary is the evidence of how well the routing proxy fits the
    material. Step 2 skips the detector, so unless step 1's outline is carried
    through, every two-step device silently loses the outline a one-step one
    shows."""
    tri = np.array([[1250.0, 1250.0], [1450.0, 1250.0], [1350.0, 1450.0]])
    outline = np.array([[1240.0, 1240.0], [1460.0, 1240.0], [1350.0, 1460.0]])
    tab._timeout.set("2")
    res = tab._compute_rich(_pad_frame(), 1350, 1350, "fet2", "v2",
                            tab._read_params(), tri=tri, outline=outline)
    tab._timeout.set("10")
    assert res.outline is not None, "the target's traced boundary was dropped"
    assert np.allclose(res.outline, outline)


# ------------------------------------------------------- the manual draw tool

def _draw(tab, *pts, finish=True):
    """Draw a shape and close it. A shape is now N corners closed by Enter, not exactly
    three that auto-finish, so the helper closes explicitly; `finish=False` leaves it open
    for the tests that are about the partial state."""
    tab._draw_var.set(True)
    tab._toggle_draw()
    for p in pts:
        tab._draw_add_point(*p)
    if finish:
        tab._finish_draw()


def test_three_clicks_in_draw_mode_route_the_operators_triangle(tab, monkeypatch):
    """The point of the tool: when the detector cannot find the flake, the
    operator outlines it and gets a device anyway."""
    routed = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k:
                        routed.append((ix, iy, force, tri)))
    _draw(tab, *_TRI[:2], finish=False)
    assert not routed, "must wait for a closed shape"
    assert tab._draw, "two corners in, still drawing"

    tab._draw_add_point(*_TRI[2])
    assert tab._draw, "a third corner no longer auto-closes -- a shape can have N of them"
    assert not routed, "nothing is routed until the shape is closed"

    tab._finish_draw()                              # Enter / double-click
    assert not tab._draw, "closing the shape leaves draw mode"
    assert routed, "the finished shape was never routed"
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
                        lambda ix, iy, force=False, tri=None, **k:
                        seen.append(tri))
    _draw(tab, *_TRI)
    seen.clear()

    tab._reroute()                                  # the Generate button / G key
    assert seen, "Generate did nothing after a manual draw"
    assert seen[0] is not None, "Generate re-picked instead of using the draw"
    assert np.allclose(seen[0], _TRI)

    tab._force_route()                              # Force must keep it too
    assert np.allclose(seen[-1], _TRI)

    # A fresh click elsewhere must let the detector pick again. Under two-step
    # that is _pick_target's job, and the click itself routes nothing.
    seen.clear()
    picked = []
    monkeypatch.setattr(tab, "_pick_target", lambda ix, iy: picked.append((ix, iy)))
    tab._route(150.0, 150.0)
    assert seen == [], "a bare click routed instead of fitting a target first"
    assert picked == [(150.0, 150.0)], "the detector never got the fresh click"

    tab._one_step_var.set(True)                     # one-step: the click routes
    tab._route(150.0, 150.0)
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
    texts = _canvas_texts(tab, "drawui")
    assert any("DRAW" in t for t in texts), texts
    assert any("0 corners" in t for t in texts), texts

    tab._draw_add_point(*_TRI[0])
    root.update()
    assert any("1 corner" in t for t in _canvas_texts(tab, "drawui")), \
        "no progress shown after the first corner"
    assert "1 corner" in tab._step_note.cget("text")


def _set_draw_mode(tab, code):
    for label, c in tab._DRAW_MODES:
        if c == code:
            tab._draw_mode_label.set(label)
            return
    raise AssertionError(f"no draw mode {code}")


#: A five-sided shape -- the point being that it is NOT three corners.
_PENTA = ((40.0, 40.0), (120.0, 30.0), (150.0, 100.0), (90.0, 150.0), (30.0, 110.0))


def test_a_drawn_shape_can_have_more_than_three_corners(tab, monkeypatch):
    """The picker used to demand exactly three clicks. A flake is not always a triangle,
    and a film you want to cut to shape never is."""
    routed = []
    monkeypatch.setattr(tab, "_do_route",
                        lambda ix, iy, force=False, tri=None, **k: routed.append(tri))
    _set_draw_mode(tab, "route")
    _draw(tab, *_PENTA)
    assert routed, "a five-corner shape was never routed"
    assert len(routed[0]) >= 3, "the router still needs a usable proxy"


def test_drawing_a_keep_shape_etches_around_it_with_no_electrodes(tab):
    """The large-film case: outline what to KEEP, everything around it etches, and no
    electrodes are involved at all."""
    _set_draw_mode(tab, "keep")
    _draw(tab, *_PENTA)
    assert len(tab._devices) == 1
    res = tab._devices[0]["res"]
    assert len(res.channel) == 1, "the drawn outline is the material to keep"
    assert np.allclose(res.channel[0], np.asarray(_PENTA, float)), \
        "the EXACT polygon must survive -- hulling it would lose the shape"
    assert res.exposure, "something has to say what gets etched around it"
    assert not res.contacts and not res.leads, "an etch-only shape has no metal"
    # and it exports on the etch/exposure layers with the rest
    geom = tab._device_geom(res)
    assert geom["channel"] and geom["exposure"] and not geom["leads"]


def test_drawing_a_remove_shape_becomes_the_etch_region(tab):
    _set_draw_mode(tab, "remove")
    _draw(tab, *_PENTA)
    res = tab._devices[0]["res"]
    assert len(res.etch) == 1 and not res.channel
    assert np.allclose(res.etch[0], np.asarray(_PENTA, float))
    assert not res.contacts and not res.leads


def test_a_concave_drawn_keep_shape_is_not_hulled(tab):
    """Shaping a film means concave outlines have to survive verbatim; only the ROUTE
    mode hulls, because the router's containment test is per-edge convex."""
    concave = ((0.0, 0.0), (120.0, 0.0), (120.0, 120.0), (60.0, 40.0), (0.0, 120.0))
    _set_draw_mode(tab, "keep")
    _draw(tab, *concave)
    assert np.allclose(tab._devices[0]["res"].channel[0],
                       np.asarray(concave, float))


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


# ---------------------------------------------------------------- find targets
#
# The GUI hook for `scan.find_targets`: a whole-frame sweep that OUTLINES every
# candidate and routes nothing until asked. The scan has already fitted each
# flake, so clicking one must adopt that fit rather than re-run the detector
# behind the operator's back and select a different shape than the one they
# aimed at.


def _found_target(cx, cy, side=40.0, label="crystalline_flake"):
    from beamxplorer.electrodes import scan
    h = side / 2.0
    tri = np.array([[cx - h, cy + h], [cx + h, cy + h], [cx, cy - h]], float)
    return scan.Target(triangle=tri, outline=tri.copy(),
                       centroid=np.array([cx, cy], float), side_px=side,
                       label=label, score=0.9, tile_ij=(0, 0))


def _find_probe(tab, monkeypatch):
    """Capture the kwargs the panel hands the engine, and run compute inline."""
    from beamxplorer.electrodes import scan
    seen = {}
    monkeypatch.setattr(scan, "find_targets",
                        lambda source, **kw: (seen.update(kw), [])[1])
    monkeypatch.setattr(tab.bridge, "run_compute",
                        lambda fn, on_done=None, on_error=None: on_done(fn()))
    return seen


def test_clicking_a_found_target_adopts_its_fit(tab, monkeypatch):
    picked = []
    monkeypatch.setattr(tab, "_pick_target", lambda *a, **k: picked.append(a))
    t = _found_target(100, 100)
    tab._candidates = [t]

    tab._route(100, 100)
    assert not picked, "clicking a found target re-ran the detector"
    assert tab._pending is not None, "the click did not adopt the candidate"
    assert np.allclose(tab._pending["tri"], t.triangle)
    assert tab._pending["label"] == "crystalline_flake"
    assert tab._pending["drawn"] is False, "a scanned fit is not operator-drawn"


def test_clicking_away_from_every_found_target_still_detects(tab, monkeypatch):
    """The hook must not swallow clicks on flakes the scan never found."""
    picked = []
    monkeypatch.setattr(tab, "_pick_target", lambda *a, **k: picked.append(a))
    tab._candidates = [_found_target(150, 150)]
    tab._route(10, 10)
    assert picked, "a click off every candidate never reached the detector"


def test_candidate_hit_test(tab):
    tab._candidates = [_found_target(50, 50), _found_target(150, 150)]
    assert tab._candidate_at(50, 52) is tab._candidates[0]
    assert tab._candidate_at(150, 152) is tab._candidates[1]
    assert tab._candidate_at(5, 5) is None


def test_clearing_the_search_keeps_the_design(tab):
    tab._candidates = [_found_target(100, 100)]
    tab._devices = [_device(tab)]
    tab._clear_candidates()
    assert tab._candidates == []
    assert len(tab._devices) == 1, "Clear dropped placed devices, not the search"


def test_route_all_refuses_the_legacy_pattern_rather_than_stalling(tab, monkeypatch):
    """`_do_route` bounces before dispatching under the legacy 3-term T, so
    `_on_routed` never fires — a batch would wait on it forever."""
    sent = []
    monkeypatch.setattr(tab, "_do_route", lambda *a, **k: sent.append(a))
    monkeypatch.setattr(tab, "_pattern_code", lambda: "t3")     # not in _rich
    tab._candidates = [_found_target(100, 100)]
    tab._route_all()
    assert not sent
    assert tab._route_queue == []
    assert tab._routing_all is False


def test_route_all_routes_one_at_a_time(tab, monkeypatch):
    """Sequential, not parallel: each device must see the ones already placed as
    obstacles, or leads from different flakes would cross."""
    sent = []
    monkeypatch.setattr(tab, "_do_route", lambda ix, iy, **k: sent.append((ix, iy)))
    monkeypatch.setattr(tab, "_pattern_code", lambda: tab._rich[0])
    tab._candidates = [_found_target(60, 60), _found_target(120, 120),
                       _found_target(180, 60)]
    tab._route_all()
    assert tab._routing_all is True
    assert len(sent) == 1, "Route all dispatched more than one route at once"
    assert len(tab._route_queue) == 2
    while tab._route_queue:                 # drain, as _on_routed does
        tab._route_next()
    assert [s[0] for s in sent] == [60.0, 120.0, 180.0]


def test_route_all_skips_targets_already_routed(tab, monkeypatch):
    sent = []
    monkeypatch.setattr(tab, "_do_route", lambda ix, iy, **k: sent.append((ix, iy)))
    monkeypatch.setattr(tab, "_pattern_code", lambda: tab._rich[0])
    t = _found_target(100, 100)
    tab._candidates = [t]
    dev = _device(tab)
    dev["res"].triangle = t.triangle        # a device already stands here
    tab._devices = [dev]
    tab._route_all()
    assert not sent, "Route all re-routed a flake that already has a device"


def test_find_filters_reach_the_engine_in_pixels(tab, monkeypatch):
    seen = _find_probe(tab, monkeypatch)
    tab._find_min.set("2")
    tab._find_max.set("0")
    tab._do_find()
    ppu = tab._ppu()
    assert seen["min_side_px"] == pytest.approx(2.0 * ppu)
    assert seen["max_side_px"] == pytest.approx(0.0)
    assert seen["allow_non_triangle"] is False


def test_class_gate_has_all_three_engine_states(tab, monkeypatch):
    """`include_classes` is None=off / []=crystalline-only / [..]=plus those.
    The panel must reach all three, or a state is unreachable from the GUI."""
    seen = _find_probe(tab, monkeypatch)

    tab._do_find()
    assert seen["include_classes"] is None, "the class gate must default OFF"

    tab._find_gate.set(True)
    tab._do_find()
    assert seen["include_classes"] == [], "ticked + blank = crystalline only"

    tab._find_cls.set(" bilayer , polycrystal ")
    tab._do_find()
    assert seen["include_classes"] == ["bilayer", "polycrystal"]


def test_naming_a_class_implies_the_gate(tab, monkeypatch):
    """Typing a class with the switch off must not silently change nothing."""
    seen = _find_probe(tab, monkeypatch)
    tab._find_gate.set(False)
    tab._find_cls.set("bilayer")
    tab._do_find()
    assert seen["include_classes"] == ["bilayer"]


# ---------------------------------------------------------- scale measurement
#
# The draggable measure line turns (pixels on the view, a typed real length in
# µm) into the µm/px scale. What matters is that it feeds the SAME `_ppu()`
# everything downstream reads, that its click never routes, and that it refuses
# incomplete input instead of setting a bogus scale.

def _evt(x, y):
    return SimpleNamespace(x=float(x), y=float(y))


def test_measure_sets_scale_from_line_and_length(tab):
    """A line of known px length + a typed µm length yields µm/px, and that is
    exactly what `_ppu()` then reports."""
    tab._measure = True
    tab._measure_var.set(True)
    # A 100-px horizontal line in image space, as a drag would leave it.
    tab._measure_line = [[10.0, 10.0], [110.0, 10.0]]
    tab._update_measure_readout()
    assert tab._measure_len() == pytest.approx(100.0)

    tab._measure_um.set("50")               # 100 px == 50 µm  ->  0.5 µm/px
    tab._apply_measure_scale()
    assert tab._upp.get_float(None) == pytest.approx(0.5)
    assert tab._ppu() == pytest.approx(2.0)
    assert tab._upp_prov.cget("text") == "measured"


def test_measure_line_reads_in_um_once_a_scale_exists(tab):
    """With a µm/px scale set, the drag line is a RULER: it reports the real length, not
    just pixels. The fixture's scale is 0.5 µm/px, so a 100 px line is 50 µm."""
    tab._measure = True
    tab._measure_line = [[10.0, 10.0], [110.0, 10.0]]      # 100 px
    tab._upp.set("0.5")
    tab._update_measure_readout()
    assert tab._measure_um_len() == pytest.approx(50.0)
    assert "50 µm" in tab._measure_px_lbl.cget("text")

    # No scale -> px only, no µm claim.
    tab._upp.set("")
    tab._um_per_px = None
    tab._update_measure_readout()
    assert tab._measure_um_len() is None
    assert "µm" not in tab._measure_px_lbl.cget("text").split("->")[0]
    tab._upp.set("0.5")


def test_measure_mode_never_routes_and_is_exclusive(tab):
    """The click is redefined in measure mode: press-drag-release draws a line,
    it does not route a device. And turning measure on clears edit/draw, because
    a click cannot mean two things."""
    tab._edit = True
    tab._edit_var.set(True)
    tab._draw = True
    tab._draw_var.set(True)
    tab._measure_var.set(True)
    tab._toggle_measure()
    assert tab._measure is True
    assert tab._edit is False and tab._draw is False

    tab._devices = []
    tab._on_press(_evt(120, 80))
    tab._on_motion(_evt(300, 80))
    tab._on_release(_evt(300, 80))
    assert tab._measure_line is not None
    assert tab._measure_len() > 0
    assert tab._devices == [], "a measure drag must not route a device"


def test_measure_apply_refuses_incomplete_input(tab):
    """No line, or no µm, refuses rather than setting a bogus scale."""
    tab._upp.set("0.5")
    tab._um_per_px = None

    tab._measure_line = None                 # nothing drawn yet
    tab._measure_um.set("50")
    tab._apply_measure_scale()
    assert tab._upp.get_float(None) == pytest.approx(0.5)   # unchanged

    tab._measure_line = [[10.0, 10.0], [110.0, 10.0]]        # line but no length
    tab._measure_um.set("")
    tab._apply_measure_scale()
    assert tab._upp.get_float(None) == pytest.approx(0.5)   # still unchanged


def test_measure_endpoints_are_grabbable(tab):
    """Both ends stay grabbable so a measurement can be refined; a point clear of
    both grabs neither, so a fresh press there starts a new line."""
    tab._measure = True
    tab._measure_line = [[10.0, 10.0], [110.0, 10.0]]
    assert tab._measure_handle_at(110.0, 11.0) == 1     # near the far end
    assert tab._measure_handle_at(10.0, 9.0) == 0       # near the near end
    assert tab._measure_handle_at(60.0, 80.0) is None   # clear of both
