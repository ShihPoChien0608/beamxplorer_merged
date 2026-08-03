"""The generator's output must not change by accident.

The 2026-08-03 Hall fix changed the geometry of every Hall device this tool has ever
produced, and the suite was exactly as green before as after. That is the gap: nothing
compared today's output to yesterday's, so a silent change -- regression or fix -- looked
identical to no change at all.

This pins a fixed corpus of (pattern, triangle) cases to fingerprints checked into
``tests/data/golden_geometry.json``. **A failure here is not automatically a bug.** It says
the geometry moved; you decide whether that was intended, and if it was, you re-record it:

    BX_UPDATE_GOLDEN=1 <python> -m pytest tests/test_golden_geometry.py

and commit the diff, which is then a readable record of what the change did.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from beamxplorer.electrodes import golden

GOLDEN = Path(__file__).parent / "data" / "golden_geometry.json"
UPDATE = os.environ.get("BX_UPDATE_GOLDEN")


def _load():
    if not GOLDEN.exists():
        pytest.skip(f"no golden file yet; create it with BX_UPDATE_GOLDEN=1 ({GOLDEN})")
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _write(records):
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")


@pytest.fixture(scope="module")
def built():
    """The whole corpus, generated once (it is the expensive part)."""
    return golden.build_corpus()


def test_geometry_matches_the_golden_record(built):
    if UPDATE:
        _write(built)
        pytest.skip(f"re-recorded {len(built)} golden cases -> {GOLDEN}")
    want = _load()
    changed = [msg for key in sorted(set(want) & set(built))
               if (msg := golden.compare_records(key, want[key], built[key]))]
    assert not changed, (
        "generated geometry changed. If that was intended, re-record with "
        "BX_UPDATE_GOLDEN=1 and commit the diff:\n  " + "\n  ".join(changed))


def test_the_corpus_has_not_silently_shrunk(built):
    """A guard on the guard: a case that disappears stops being checked, and nothing
    else would notice. Same for one that appears without a record."""
    if UPDATE:
        pytest.skip("re-recording")
    want = _load()
    missing = sorted(set(want) - set(built))
    extra = sorted(set(built) - set(want))
    assert not missing, (
        f"golden cases no longer generated (a pattern or triangle was removed): {missing}")
    assert not extra, (
        "new cases with no golden record -- add them with BX_UPDATE_GOLDEN=1: "
        f"{extra}")


def test_every_registered_pattern_is_in_the_corpus():
    """A new etch shape joins the corpus automatically; this fails until it is recorded,
    which is the point -- an unrecorded pattern is an unwatched one."""
    from beamxplorer.electrodes.generate import ETCH_SHAPES
    covered = set(golden.all_patterns())
    assert set(ETCH_SHAPES) <= covered
    assert {"fet2", "fet3", "fetn", "hall"} <= covered


def test_the_fingerprint_is_reproducible():
    """Same input, same fingerprint -- run twice. If this flaps, the corpus is measuring
    something nondeterministic (a routing timeout, an RNG) and every other assertion here
    is worthless."""
    a = golden.build_record("hall", "equilateral")
    b = golden.build_record("hall", "equilateral")
    assert a == b


def test_the_fingerprint_actually_notices_a_moved_vertex():
    """A golden test that cannot fail is worse than none. Perturb one contact by 1 px and
    the record must change."""
    import numpy as np
    from beamxplorer.electrodes import generate as G

    v = np.asarray(golden.CORPUS_TRIANGLES["equilateral"], float) + np.asarray(golden.ORIGIN)
    res = G.generate_electrode_polys(golden._FlatSource(), v, pattern="hall", pads=[],
                                     virtual_pads=True, timeout_s=0, **golden.KW)
    before = golden._digest(res)
    res["contacts"][0] = np.asarray(res["contacts"][0], float) + 1.0
    assert golden._digest(res) != before


def test_a_refusal_is_recorded_as_a_refusal(built):
    """Refusing is a first-class outcome here; a pattern that starts or stops refusing is
    exactly the kind of change this corpus exists to surface."""
    kinds = {k: v["ok"] for k, v in built.items()}
    assert kinds, "empty corpus"
    for key, rec in built.items():
        if not rec["ok"]:
            assert isinstance(rec["msg"], str)


def test_compare_reports_the_readable_field_not_just_the_hash():
    want = {"ok": True, "contacts": 6, "leads": 6, "roles": [], "verts": 10,
            "bbox": [0, 0, 1, 1], "sha": "aaaa"}
    got = dict(want, contacts=4, sha="bbbb")
    msg = golden.compare_records("hall/equilateral", want, got)
    assert "contacts" in msg and "6" in msg and "4" in msg

    moved = dict(want, sha="bbbb")
    msg2 = golden.compare_records("hall/equilateral", want, moved)
    assert "vertices moved" in msg2


def test_compare_is_silent_when_nothing_changed():
    rec = {"ok": True, "contacts": 2, "leads": 2, "roles": [None, None], "verts": 8,
           "bbox": [0, 0, 1, 1], "sha": "abcd"}
    assert golden.compare_records("fet2/right", rec, dict(rec)) is None
