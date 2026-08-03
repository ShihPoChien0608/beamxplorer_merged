"""Device-level design-rule check: does this generated device SHORT its own terminals?

Pure geometry over a generator result -- no image, no I/O, no routing. Feed it the dict
``generate_electrode_polys`` returns and it answers the one question nothing else in the
engine asks: **is any pair of terminals galvanically connected that shouldn't be?**

Why this module exists
----------------------
Until 2026-08-03 the only device-level collision check in the project was
``recognize._diagnose_collisions``, and it had two structural blind spots:

1. **It only looked at ``leads``.** Contacts were never compared to anything. That is
   exactly how ``_gen_hall`` shipped a 6-terminal Hall bar whose six contact stripes were
   one connected blob -- every terminal shorted, on every flake, since the initial commit.
   The diagnostic had nothing to say because the short was entirely in the contacts.
2. **It only ran when generation FAILED.** A device that routed successfully was never
   checked, so the check was wired to the one case where you already knew something was
   wrong.

A shorted device is the worst failure mode this codebase has: it routes, it exports, it
fabricates, and the "measurement" you get back is of the metal, not the flake -- discovered
only after the sample is unmounted, when re-finding the device is impossible. CLAUDE.md's
rule is that an honest refusal beats a confident wrong answer; this is the check that lets
a caller refuse.

What counts as a violation
--------------------------
Terminals are **index-aligned** across the result: ``contacts[i]``, ``leads[i]`` and
``pads[i]`` are all parts of terminal ``i``. So same-index pairs are EXEMPT -- a contact
touching its own lead is the electrode being connected, which is the point.

Measured on the eight shipping patterns, same-index contact/lead pairs either overlap or
abut: every pattern but ``corbino`` overlaps outright, and corbino's slotted annulus abuts
its lead across a 0.138 px seam (one piece of metal after lift-off, not an open circuit).
That is why the exemption is by INDEX and not by "they happen to touch" -- a proximity rule
would call corbino's abutment a short and a genuine open a pass, both backwards.

``clearance`` is the process min-gap. The default 0.0 asks only "is this a hard short?";
pass the real min-gap to ask "will this survive lift-off?" -- two metal shapes closer than
the resist can resolve merge even though the polygons are disjoint.
"""
from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from .geometry import polygons_overlap

__all__ = ["Violation", "check_device", "has_shorts", "format_violations",
           "device_field", "pad_rects"]


class Violation(NamedTuple):
    """One rule break. ``i``/``j`` are terminal indices; ``point`` is where to look."""
    kind: str               # 'contact-contact' | 'lead-lead' | 'contact-lead' | 'lead-pad'
    i: int
    j: int
    point: tuple            # (x, y) == (col, row), for marking on a canvas
    desc: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.desc}"


def _poly(p) -> Optional[np.ndarray]:
    """A usable closed polygon, or None. Generators legitimately emit None/short entries
    for a terminal that could not be built; those are a different failure, not a short."""
    if p is None:
        return None
    a = np.asarray(p, float)
    if a.ndim != 2 or a.shape[0] < 3 or a.shape[1] < 2:
        return None
    return a


def _where(a: np.ndarray, b: np.ndarray) -> tuple:
    """Roughly where two polygons meet: the midpoint of their closest vertex pair. Good
    enough to put a marker on -- an exact intersection needs a clipper this repo doesn't
    have, and the operator only needs to know where to look."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    ia, ib = np.unravel_index(int(np.argmin(d)), d.shape)
    m = 0.5 * (a[ia] + b[ib])
    return (float(m[0]), float(m[1]))


def _pairs(polys: Sequence, kind: str, clearance: float, label: str) -> List[Violation]:
    """Every distinct pair within one family (contacts vs contacts, leads vs leads)."""
    out = []
    n = len(polys)
    for i in range(n):
        a = _poly(polys[i])
        if a is None:
            continue
        for j in range(i + 1, n):
            b = _poly(polys[j])
            if b is None:
                continue
            if polygons_overlap(a, b, clearance):
                out.append(Violation(kind, i, j, _where(a, b),
                                     f"{label} {i + 1} and {j + 1} are connected "
                                     f"(terminals {i + 1}/{j + 1} shorted)"))
    return out


def device_field(result, *names):
    """One field of a device, however the caller happens to hold it.

    The engine returns a dict (``pads``); the cockpit keeps the same geometry on a
    SimpleNamespace and calls that field ``padrects``. Accepting both means the GUI can run
    the identical check on the identical data instead of a near-copy that drifts."""
    for name in names:
        if isinstance(result, dict):
            if name in result:
                return result[name]
        elif hasattr(result, name):
            return getattr(result, name)
    return None


def pad_rects(result):
    """The pad LANDING RECTANGLES, whichever form the caller holds.

    ``pads`` is overloaded and the two meanings are not interchangeable: in the engine's
    result dict it is the landing rectangles, but on the cockpit's per-device namespace it
    is the list of detected ``Pad`` OBJECTS and the rectangles live in ``padrects``. So the
    lookup order has to depend on the form -- asking for "pads" first on a namespace hands
    geometry code a ``Pad`` instead of a rectangle, which fails deep inside a float().
    """
    if isinstance(result, dict):
        return device_field(result, "pads", "padrects")
    return device_field(result, "padrects", "pads")


def check_device(result, *, clearance: float = 0.0,
                 check_pads: bool = False) -> List[Violation]:
    """Every way this device shorts itself, worst-first by family. Empty list == clean.

    ``result`` is a ``generate_electrode_polys`` dict, or any object carrying the same
    fields (the cockpit's per-device namespace works, ``padrects`` included).
    A result with no leads (a refusal) has nothing to check and returns ``[]`` -- an honest
    refusal is not a violation.

    ``check_pads`` compares each lead against the pad rectangles of OTHER terminals. It is
    OFF by default because ``result["pads"]`` are the landing rectangles INFLATED by
    ``overhang_px``, so neighbouring entries routinely overlap each other by design; the
    check is meaningful only when the caller knows the inflation is small next to the pad
    pitch. The un-inflated version of this question is answered better by
    ``recognize._diagnose_collisions``, which has the real detected pad boxes.
    """
    contacts = list(device_field(result, "contacts") or [])
    leads = list(device_field(result, "leads") or [])
    if not leads:                       # a refusal, or nothing built -- nothing to short
        return []
    clearance = float(clearance)

    out: List[Violation] = []
    out += _pairs(contacts, "contact-contact", clearance, "contacts")
    out += _pairs(leads, "lead-lead", clearance, "leads")

    # A contact vs ANOTHER terminal's lead. Same index is exempt: that pair is one
    # electrode, and it is supposed to be continuous (see the module docstring).
    for i in range(len(contacts)):
        a = _poly(contacts[i])
        if a is None:
            continue
        for j in range(len(leads)):
            if i == j:
                continue
            b = _poly(leads[j])
            if b is None:
                continue
            if polygons_overlap(a, b, clearance):
                out.append(Violation("contact-lead", i, j, _where(a, b),
                                     f"contact {i + 1} touches lead {j + 1} "
                                     f"(terminals {i + 1}/{j + 1} shorted)"))

    if check_pads:
        pads = list(pad_rects(result) or [])
        for i in range(len(leads)):
            a = _poly(leads[i])
            if a is None:
                continue
            for j in range(len(pads)):
                if i == j:
                    continue
                b = _poly(pads[j])
                if b is None:
                    continue
                if polygons_overlap(a, b, clearance):
                    out.append(Violation("lead-pad", i, j, _where(a, b),
                                         f"lead {i + 1} crosses terminal {j + 1}'s pad"))
    return out


def has_shorts(result, *, clearance: float = 0.0) -> bool:
    """True if this device connects terminals that should be separate."""
    return bool(check_device(result, clearance=clearance))


def format_violations(violations: Sequence[Violation], *, limit: int = 6) -> str:
    """One ASCII line, safe for the cp936 console (CLAUDE.md: no em-dash, no ellipsis)."""
    vs = list(violations)
    if not vs:
        return "no DRC violations"
    head = "; ".join(v.desc for v in vs[:limit])
    if len(vs) > limit:
        head += f"; and {len(vs) - limit} more"
    return f"{len(vs)} DRC violation(s): {head}"
