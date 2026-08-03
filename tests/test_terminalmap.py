"""The terminal map sidecar: which physical pad is which terminal, in microns.

The failure this prevents is not a crash. It is a chip that comes back from fabrication
with eight identical-looking pads and no record of which one is the current source -- and
a Hall voltage measured across the wrong pair is a plausible number, not an error.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import beamxplorer.electrodes.generate as G
from beamxplorer.electrodes import terminalmap as TM
from beamxplorer.electrodes.gdsexport import px_to_um


class _Src:
    shape = (8000, 8000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), 210, np.uint8)


_KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)
_TRI = np.array([[0., 0.], [600., 0.], [300., 450.]]) + np.array([2500., 2500.])


def _hall():
    d = G.generate_electrode_polys(_Src(), _TRI, pattern="hall", pads=[],
                                   virtual_pads=True, **_KW)
    assert d["leads"], d["msg"]
    return d


# --------------------------------------------------------------------- roles

def test_hall_reports_its_six_terminal_roles_in_order():
    """_gen_hall builds the ends first, then each transverse pair (+ side, then -)."""
    d = _hall()
    assert d["roles"] == ["I-", "I+", "V1+", "V1-", "V2+", "V2-"]
    assert len(d["roles"]) == len(d["contacts"])


def test_etched_shapes_report_current_vs_voltage():
    """The fitters already tag each contact 'current'/'voltage'; that used to be dropped
    before any caller could see it."""
    d = G.generate_electrode_polys(_Src(), _TRI, pattern="hallbar", pads=[],
                                   virtual_pads=True, **_KW)
    assert d["leads"], d["msg"]
    roles = d["roles"]
    assert len(roles) == len(d["contacts"])
    assert roles[:2] == ["I1", "I2"], roles          # bar ends carry the current
    assert all(r and r.startswith("V") for r in roles[2:]), roles


def test_role_names_never_collide_across_kinds():
    """The fitters emit five kinds -- current, voltage, vdp, inner, outer. Only the first
    two get the short I/V names; a first-letter fallback would label corbino's INNER
    electrode "I1", identical to a Hall bar's CURRENT contact, and a cross's van-der-Pauw
    contacts "V1..V4" as if they were voltage probes. Same string, different meaning, read
    at a probe station against an already-fabricated chip."""
    seen = {}
    for pattern in ("hallbar", "corbino", "cross", "rect_bar", "ribbon"):
        d = G.generate_electrode_polys(_Src(), _TRI, pattern=pattern, pads=[],
                                       virtual_pads=True, **_KW)
        if not d.get("leads"):
            continue
        for role in d["roles"]:
            if role:
                seen.setdefault(role, set()).add(pattern)

    assert "I1" in seen, seen
    # corbino's inner/outer must NOT masquerade as current contacts
    d = G.generate_electrode_polys(_Src(), _TRI, pattern="corbino", pads=[],
                                   virtual_pads=True, **_KW)
    if d.get("leads"):
        assert d["roles"] == ["inner1", "outer1"], d["roles"]
    # the cross's contacts stay 'vdp', not 'V' -- in van der Pauw they carry current too
    d = G.generate_electrode_polys(_Src(), _TRI, pattern="cross", pads=[],
                                   virtual_pads=True, **_KW)
    if d.get("leads"):
        assert all(r.startswith("vdp") for r in d["roles"]), d["roles"]


def test_a_plain_fet_reports_no_role_rather_than_inventing_one():
    """Two interchangeable contacts have no S/D distinction to report. A null role is
    honest; a guessed one gets believed at the probe station."""
    d = G.generate_electrode_polys(_Src(), _TRI, pattern="fet2", pads=[],
                                   virtual_pads=True, **_KW)
    assert d["leads"], d["msg"]
    assert d["roles"] == [None] * len(d["contacts"])


# ----------------------------------------------------------------- the sidecar

def test_map_has_one_record_per_terminal_with_roles_and_microns():
    d = _hall()
    doc = TM.build_terminal_map([d], ppu=2.0)
    assert doc["schema"] == TM.SCHEMA
    assert doc["devices"] == 1
    assert len(doc["terminals"]) == 6
    first = doc["terminals"][0]
    assert first["device"] == 1 and first["terminal"] == 1
    assert first["role"] == "I-"
    assert first["contact_um"] is not None and first["pad_um"] is not None
    assert doc["um_per_px"] == pytest.approx(0.5)


def test_microns_match_the_exporters_own_transform():
    """The sidecar must describe the SAME frame as the GDS beside it. gdsexport NEGATES y;
    a plausible 'height - y' would offset every record by the image height."""
    d = _hall()
    ppu = 2.0
    doc = TM.build_terminal_map([d], ppu=ppu, flip_y=True)
    c = np.asarray(d["contacts"][0], float)
    centre = [(c[:, 0].min() + c[:, 0].max()) / 2.0, (c[:, 1].min() + c[:, 1].max()) / 2.0]
    expect = px_to_um(np.asarray([centre], float), ppu, True)[0]
    got = doc["terminals"][0]["contact_um"]
    assert got == pytest.approx([expect[0], expect[1]], abs=1e-3)
    assert got[1] < 0, "flip_y negates y, so a positive-row pixel lands at negative microns"


def test_flip_y_off_keeps_y_positive():
    d = _hall()
    doc = TM.build_terminal_map([d], ppu=2.0, flip_y=False)
    assert doc["flip_y"] is False
    assert doc["terminals"][0]["contact_um"][1] > 0


def test_device_numbering_follows_export_order():
    """Device N here is the device in <stem>_devN.gds there."""
    d = _hall()
    doc = TM.build_terminal_map([d, d], ppu=2.0)
    assert doc["devices"] == 2
    assert {t["device"] for t in doc["terminals"]} == {1, 2}


def test_sidecar_path_sits_next_to_the_gds():
    assert TM.sidecar_path("/tmp/foo.gds") == "/tmp/foo.terminals.json"
    assert TM.sidecar_path("/tmp/foo.GDS") == "/tmp/foo.terminals.json"
    assert TM.sidecar_path("/tmp/foo") == "/tmp/foo.terminals.json"


def test_write_produces_readable_json(tmp_path):
    d = _hall()
    gds = tmp_path / "chip.gds"
    path = TM.write_terminal_map(str(gds), [d], ppu=2.0)
    assert path == str(tmp_path / "chip.terminals.json")
    doc = json.loads(open(path, encoding="utf-8").read())
    assert [t["role"] for t in doc["terminals"]] == ["I-", "I+", "V1+", "V1-", "V2+", "V2-"]
    assert doc["gds"] == str(gds)


def test_nothing_to_map_writes_nothing(tmp_path):
    """An alignment-layer-only export has no terminals; it must not leave an empty file."""
    gds = tmp_path / "align.gds"
    assert TM.write_terminal_map(str(gds), [], ppu=2.0) is None
    assert not (tmp_path / "align.terminals.json").exists()


def test_accepts_the_cockpits_namespace_form(tmp_path):
    """The GUI holds the same geometry on an object with `padrects`, not a dict."""
    from types import SimpleNamespace
    res = SimpleNamespace(contacts=[np.array([[0., 0.], [4., 0.], [4., 4.], [0., 4.]])],
                          leads=[np.array([[9., 9.], [10., 9.], [10., 10.]])],
                          padrects=[(20.0, 20.0, 4.0, 4.0)], roles=["I+"])
    doc = TM.build_terminal_map([{"res": res, "epattern": "hall"}], ppu=2.0)
    t = doc["terminals"][0]
    assert t["role"] == "I+" and t["pattern"] == "hall"
    assert t["pad_um"] == pytest.approx([11.0, -11.0])   # bbox centre 22,22 -> /2, y negated
