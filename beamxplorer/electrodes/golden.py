"""A fingerprint of what the generator builds, so a geometry change cannot pass unnoticed.

The gap this fills
------------------
``drc.py`` asks "is this device broken?". Nothing asked "is this device DIFFERENT?" -- and
those are not the same question. The 2026-08-03 Hall fix changed the geometry of every Hall
device this tool has ever produced, and the suite was equally green before and after. A
silent change is exactly as likely to be a regression as a fix; the difference is whether
anyone looked.

So: run a FIXED corpus of (pattern, triangle) cases, fingerprint each result, and compare
against fingerprints checked into the repo. A diff is not a failure -- it is a prompt to
confirm the change was intended, and to record it.

Why a fingerprint rather than a bare hash
-----------------------------------------
A hash that changes tells you nothing except that something moved. Each record therefore
carries the cheap, readable facts alongside it -- terminal count, roles, vertex count,
bounding box -- so a failure says *"hall/equilateral: 6 contacts -> 4"* instead of
*"sha mismatch"*. The hash is the backstop that catches what those summaries miss.

Determinism
-----------
Two things would make this flap, and both are handled by the caller
(``build_record``), not by luck:

* **The routing timeout.** ``generate_electrode_polys`` aborts routing at a deadline, so a
  busy machine could legitimately produce a different answer. The corpus runs with the
  timeout disabled.
* **Floating-point noise.** Vertices are rounded to ``NDIGITS`` (1e-3 px) before hashing.
  That is orders of magnitude below any meaningful geometry change -- the Hall fix moved
  contacts by tens of pixels -- but comfortably above cross-platform ULP drift.

The corpus itself is **literal**, never generated from a seeded RNG: a change in numpy's
random stream would silently redefine what is being tested.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

__all__ = ["CORPUS_TRIANGLES", "PATTERNS", "build_record", "build_corpus",
           "compare_records", "NDIGITS"]

#: Vertices are rounded to this many decimals (px) before hashing.
NDIGITS = 3

#: Fixed, literal triangles. Names are stable identities -- rename one and you lose the
#: history of what it used to produce.
CORPUS_TRIANGLES = {
    "equilateral": [[0.0, 0.0], [480.0, 0.0], [240.0, 415.692]],
    "right":       [[0.0, 0.0], [480.0, 0.0], [0.0, 360.0]],
    "elongated":   [[0.0, 0.0], [600.0, 0.0], [300.0, 90.0]],
    "skewed":      [[0.0, 0.0], [500.0, 0.0], [420.0, 140.0]],
    "small":       [[0.0, 0.0], [220.0, 0.0], [110.0, 190.0]],
}

#: The metal patterns; the etched shapes are appended from the live registry so a new shape
#: joins the corpus automatically (it will simply have no golden record until one is added).
PATTERNS = ["fet2", "fet3", "fetn", "hall"]

#: Routing parameters. Fixed here, not defaulted, so a change to a default cannot silently
#: redefine the corpus.
KW = dict(wire_px=6.0, gap_px=6.0, overhang_px=12.0, wide_mult=3.0)

#: Where the corpus triangles are placed. Away from the origin so any accidental
#: absolute/relative coordinate confusion shows up as a large, obvious diff.
ORIGIN = (2500.0, 2500.0)


class _FlatSource:
    """A featureless bright field. The corpus tests the GENERATOR, not the detector: the
    triangle is given explicitly, so the image only has to be uniform and large enough."""

    shape = (8000, 8000)

    def region(self, x0, x1, y0, y1, step=1):
        return np.full((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))),
                       210, np.uint8)


def all_patterns():
    """Metal patterns plus every registered etch shape, in a stable order."""
    from .generate import ETCH_SHAPES
    return list(PATTERNS) + sorted(ETCH_SHAPES)


def _round(polys):
    out = []
    for p in polys or []:
        if p is None:
            continue
        a = np.asarray(p, float)
        if a.ndim == 1 and a.size == 4:          # a bbox (x, y, w, h)
            a = a.reshape(1, 4)
        if a.size:
            out.append(np.round(a, NDIGITS))
    return out


def _digest(result) -> str:
    """A short, stable hash over every polygon the device consists of, in order."""
    h = hashlib.sha256()
    for key in ("contacts", "leads", "pads", "channel", "etch"):
        h.update(b"|" + key.encode())
        for a in _round(result.get(key)):
            h.update(a.astype("<f8").tobytes())
            h.update(b";")
    return h.hexdigest()[:16]


def _bbox(result):
    pts = []
    for key in ("contacts", "leads"):
        for a in _round(result.get(key)):
            if a.shape[-1] >= 2:
                pts.append(a[:, :2])
    if not pts:
        return None
    P = np.vstack(pts)
    return [round(float(P[:, 0].min()), 2), round(float(P[:, 1].min()), 2),
            round(float(P[:, 0].max()), 2), round(float(P[:, 1].max()), 2)]


def build_record(pattern: str, tri_name: str) -> dict:
    """Generate one corpus case and fingerprint it.

    A refusal is a first-class outcome and is recorded as one -- a pattern that starts
    refusing (or stops) is exactly the kind of change worth noticing."""
    from .generate import generate_electrode_polys

    v = np.asarray(CORPUS_TRIANGLES[tri_name], float) + np.asarray(ORIGIN, float)
    res = generate_electrode_polys(_FlatSource(), v, pattern=pattern, pads=[],
                                   virtual_pads=True, timeout_s=0, **KW)
    if not res.get("leads"):
        return {"ok": False, "msg": res.get("msg", "")}
    return {
        "ok": True,
        "contacts": len(res.get("contacts") or []),
        "leads": len(res.get("leads") or []),
        "roles": list(res.get("roles") or []),
        "verts": sum(int(a.shape[0]) for a in _round(res.get("contacts"))
                     ) + sum(int(a.shape[0]) for a in _round(res.get("leads"))),
        "bbox": _bbox(res),
        "sha": _digest(res),
    }


def build_corpus(patterns=None, triangles=None) -> dict:
    """``{"pattern/triangle": record}`` for the whole corpus, in a stable order."""
    out = {}
    for pattern in (patterns if patterns is not None else all_patterns()):
        for tri in (triangles if triangles is not None else CORPUS_TRIANGLES):
            out[f"{pattern}/{tri}"] = build_record(pattern, tri)
    return out


def compare_records(key: str, want: dict, got: dict) -> Optional[str]:
    """A human-readable description of how one case changed, or None if it did not.

    Reports the readable fields before falling back to the hash, so the message says what
    moved rather than only that something did."""
    if want.get("ok") != got.get("ok"):
        if got.get("ok"):
            return (f"{key}: was REFUSED ({want.get('msg', '')!r}), now generates "
                    f"{got.get('contacts')} contacts")
        return (f"{key}: generated {want.get('contacts')} contacts, now REFUSED "
                f"({got.get('msg', '')!r})")
    if not want.get("ok"):
        if want.get("msg") != got.get("msg"):
            return f"{key}: refusal changed: {want.get('msg')!r} -> {got.get('msg')!r}"
        return None
    for field in ("contacts", "leads", "roles", "verts"):
        if want.get(field) != got.get(field):
            return f"{key}: {field} {want.get(field)!r} -> {got.get(field)!r}"
    if want.get("bbox") != got.get("bbox"):
        return f"{key}: bounding box {want.get('bbox')} -> {got.get('bbox')}"
    if want.get("sha") != got.get("sha"):
        return (f"{key}: same counts and extent, but the vertices moved "
                f"({want.get('sha')} -> {got.get('sha')})")
    return None
