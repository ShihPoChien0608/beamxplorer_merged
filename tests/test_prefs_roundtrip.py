"""Saving defaults keeps every setting the dialog offers — and keeps blank blank.

Two claims, and they pull against each other, which is why this file exists.

**"Save my defaults" must keep what the Settings dialog says it keeps.** The
dialog tells the operator, in its own words: *"Changes apply immediately; 'Save
my defaults' on the panel keeps them for next time."* For 16 of its 21 rows that
was false — ``_fields_to_prefs`` walked an 11-entry map and ``prefs._clean``
filtered the rest out against ``BUILTIN``. Configure a Corbino's radii and slot
angle, save, relaunch, and the fields came back blank with nothing to say they
had been dropped. Silent, plausible-looking, and only discoverable later — the
same shape as the two defects found on 2026-07-16.

**Blank must survive the round trip as blank.** The fix that looks obvious —
give every field a BUILTIN default — is the one that breaks the product. Blank
on a shape field is not "unset", it is the documented instruction *let the
generator fit the largest that fits*; ``0`` asks for a degenerate shape. A
builtin default would push a hard number into every optional field on every
pattern change. So those keys live in ``prefs.OPTIONAL`` with no default, and
**absence is the value**: blank omits the key, and a key nobody set never
appears.

The tests below pin both halves, plus the leak the second one invites — an
optional key set for one pattern must not follow the operator to another.
"""
from __future__ import annotations

import pytest

from beamxplorer import prefs
from beamxplorer.gui.tabs.autodraw_tab import AutoDrawTab


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Point prefs at a scratch dir so a test never reads or writes the real
    ~/.beamxplorer, and never sees defaults the developer happens to have saved."""
    monkeypatch.setenv("BEAMXPLORER_CONFIG", str(tmp_path))
    monkeypatch.setenv("BEAMXPLORER_ADMIN", str(tmp_path / "admin"))
    return tmp_path


# --------------------------------------------------------------- the contract

def test_every_settings_row_is_persistable():
    """The regression guard for the actual bug.

    Each row the Settings dialog renders must map to a prefs key, or "Save my
    defaults" drops it while the dialog claims otherwise. Asserting against the
    dialog's own row list means a new setting added there fails here until it is
    wired up — which is exactly how the 16 got lost.
    """
    mapped = {attr for _k, attr in AutoDrawTab._PREF_FIELDS}
    mapped |= {attr for _k, attr in AutoDrawTab._PREF_FIELDS_OPT}
    # _settings_rows holds the live LabeledField objects, so read the attribute
    # names off the class the same way the dialog reaches them.
    rows = [r for r in _settings_row_attrs()]
    missing = [a for a in rows if a not in mapped]
    assert not missing, (
        "Settings rows with no prefs key — 'Save my defaults' would silently "
        f"drop these: {missing}")


def _settings_row_attrs():
    """The field attribute names `_build_params` puts in `_settings_rows`.

    Read from the source rather than a live tab: this claim is about the class,
    needs no Tk, and must hold on a headless box.
    """
    import ast
    import inspect
    src = inspect.getsource(AutoDrawTab._build_params)
    tree = ast.parse(src.strip().replace("\n    ", "\n"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        tgt = node.targets[0]
        if not (isinstance(tgt, ast.Attribute) and tgt.attr == "_settings_rows"):
            continue
        out = []
        for row in node.value.elts:                 # each row is a tuple literal
            field = row.elts[0]                     # (field, patterns, label, unit)
            if isinstance(field, ast.Attribute):
                out.append(field.attr)
        return out
    raise AssertionError("could not find _settings_rows in _build_params")


def test_no_key_is_in_both_builtin_and_optional():
    """A key with a builtin default is not blank-able by definition; one in both
    lists would make `_clean` and `effective_params` disagree about what absence
    means."""
    assert not (set(prefs.BUILTIN) & set(prefs.OPTIONAL))


def test_prefs_keys_cover_the_field_maps():
    for key, _attr in AutoDrawTab._PREF_FIELDS:
        assert key in prefs.BUILTIN, f"{key} has no builtin default"
    for key, _attr in AutoDrawTab._PREF_FIELDS_OPT:
        assert key in prefs.OPTIONAL, f"{key} is not declared blank-able"


# ------------------------------------------------------- blank stays blank

def test_an_unset_optional_key_is_absent_not_zero(cfg):
    """The whole reason OPTIONAL exists. `0` is not `auto` — it asks the
    generator for a degenerate shape."""
    eff = prefs.effective_params("corbino")
    for key in prefs.OPTIONAL:
        assert key not in eff, f"{key} materialised a default; blank/auto is gone"


def test_clearing_a_field_drops_the_key(cfg):
    prefs.save_user_params({"r_out_um": 40.0}, pattern="corbino")
    assert prefs.effective_params("corbino")["r_out_um"] == 40.0
    prefs.save_user_params({"wire_um": 2.0}, pattern="corbino")   # radius cleared
    assert "r_out_um" not in prefs.effective_params("corbino"), (
        "a cleared field wrote a value instead of dropping the key")


def test_an_optional_key_does_not_leak_across_patterns(cfg):
    prefs.save_user_params({"r_out_um": 40.0, "slot_deg": 30.0}, pattern="corbino")
    other = prefs.effective_params("fet2")
    assert "r_out_um" not in other and "slot_deg" not in other


# ----------------------------------------------------------- what got dropped

@pytest.mark.parametrize("key, value", [
    ("r_out_um", 40.0),            # the reported case: Corbino geometry
    ("r_in_um", 12.0),
    ("slot_deg", 30.0),
    ("shape_len_um", 90.0),
    ("neck_w_um", 0.8),
    ("vpad_size_um", 60.0),
    ("force_virtual_pads", 1),     # flags: never blank, so they carry a default
    ("etch_around", 1),
    ("etch_margin_px", None),      # sanity: a px key is NOT a prefs key
])
def test_the_previously_dropped_params_now_round_trip(cfg, key, value):
    if value is None:
        assert key not in prefs.BUILTIN and key not in prefs.OPTIONAL
        return
    prefs.save_user_params({key: value}, pattern="corbino")
    assert prefs.effective_params("corbino")[key] == value


def test_flags_keep_their_builtin_default_when_never_saved(cfg):
    eff = prefs.effective_params("fet2")
    assert eff["force_virtual_pads"] == 0, "virtual pads must default OFF"
    assert eff["virtual_pads"] == 0
    assert eff["etch_around"] == 0
    assert eff["etch_shorts"] == 1


def test_provenance_reports_an_optional_key_the_user_set(cfg):
    prefs.save_user_params({"r_out_um": 40.0}, pattern="corbino")
    src = prefs.params_provenance("corbino")
    assert src["r_out_um"] == "user"
    assert src["wire_um"] == "builtin"
