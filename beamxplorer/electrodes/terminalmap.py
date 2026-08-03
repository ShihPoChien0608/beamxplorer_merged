"""The terminal map: which physical pad is which terminal, in microns, as a JSON sidecar.

Why this exists
---------------
A GDS says where the metal goes. It does not say that *this* pad is the current source and
*that* one is the +transverse Hall probe. Today that mapping lives in the operator's head
between design and measurement -- and the measurement happens days later, on a different
machine, with the chip already fabricated and the micrograph long closed. If it is lost,
re-deriving it means re-finding the device under a probe station and guessing from the
geometry, which is exactly the "confidently wrong" situation `CLAUDE.md` warns about (a
Hall voltage measured across the wrong pair is a number, not an error).

So the exporter writes a sidecar alongside the GDS: one record per terminal, with the
role, the pad it lands on, and absolute micron coordinates you can drive a stage to.

What a role is, and is not
--------------------------
``role`` comes from the generator and is ``null`` wherever the generator does not genuinely
know. The etched fitters tag each contact ``current`` or ``voltage``, which becomes
``I1``/``I2``/``V1``/``V2``...; ``_gen_hall`` knows its own six terminals and reports
``I-``/``I+``/``V1+``/``V1-``/... where the sign is **geometric** (which end, which side),
not a claim about current direction.

A plain FET's two contacts are interchangeable, so they get ``null`` rather than an
invented ``S``/``D``. A null role is honest; a guessed one gets read at the probe station.

Units
-----
Everything in the sidecar is **microns**, absolute, in the same frame the GDS is written
in -- including ``flip_y``, so a coordinate here matches what the litho tool sees. Pixel
values are kept alongside under ``*_px`` for anyone correlating back to the micrograph.
"""
from __future__ import annotations

import json
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["build_terminal_map", "write_terminal_map", "sidecar_path"]

SCHEMA = "beamxplorer.terminalmap/1"


def _centre_px(poly) -> Optional[tuple]:
    if poly is None:
        return None
    a = np.asarray(poly, float)
    if a.ndim == 1 and a.size == 4:              # a bbox (x, y, w, h)
        return (float(a[0] + a[2] / 2.0), float(a[1] + a[3] / 2.0))
    if a.ndim != 2 or a.shape[0] < 1:
        return None
    return (float((a[:, 0].min() + a[:, 0].max()) / 2.0),
            float((a[:, 1].min() + a[:, 1].max()) / 2.0))


def _to_um(pt, ppu, flip_y):
    """Pixels -> microns in the GDS frame, via **the exporter's own transform**.

    Deliberately not reimplemented here. ``gdsexport.px_to_um`` NEGATES y (image y-down to
    GDS y-up); a plausible-looking ``height - y`` gives a frame offset by the image height,
    so every coordinate in the sidecar would be a consistent, confident lie about its own
    GDS. Calling the one function keeps them identical by construction.
    """
    if pt is None or not ppu:
        return None
    from .gdsexport import px_to_um
    p = px_to_um(np.asarray([pt], float), ppu, flip_y)[0]
    return (round(float(p[0]), 4), round(float(p[1]), 4))


def build_terminal_map(devices: Sequence, ppu: float, *, flip_y=True,
                       gds_path=None, site=None) -> dict:
    """One record per terminal of every device.

    ``devices`` are ``generate_electrode_polys`` results (dicts, or objects carrying the
    same fields -- the cockpit's per-device namespace works). ``ppu`` = pixels per micron.
    ``flip_y`` must match the value passed to ``export_gds``, or the sidecar describes a
    different frame from the GDS beside it.

    Devices are numbered from 1 in the order given, which is the order the exporter writes
    them and the order ``slice_devices`` names its files (``_dev1.gds`` ...), so a record
    here points at a file there.
    """
    from .drc import device_field as _field, pad_rects  # dict-or-namespace tolerance

    out = []
    for di, dev in enumerate(devices, start=1):
        res = dev.get("res") if isinstance(dev, dict) and "res" in dev else dev
        contacts = list(_field(res, "contacts") or [])
        pads = list(pad_rects(res) or [])
        roles = list(_field(res, "roles") or [])
        pattern = (_field(dev, "epattern") if isinstance(dev, dict) else None) or \
            _field(res, "pattern")
        for ti in range(len(contacts)):
            c_px = _centre_px(contacts[ti])
            p_px = _centre_px(pads[ti]) if ti < len(pads) else None
            out.append({
                "device": di,
                "terminal": ti + 1,
                "role": roles[ti] if ti < len(roles) else None,
                "pattern": pattern,
                "contact_um": _to_um(c_px, ppu, flip_y),
                "pad_um": _to_um(p_px, ppu, flip_y),
                "contact_px": None if c_px is None else [round(v, 2) for v in c_px],
                "pad_px": None if p_px is None else [round(v, 2) for v in p_px],
                "site": site,
            })
    return {"schema": SCHEMA,
            "gds": gds_path,
            "um_per_px": round(1.0 / float(ppu), 6) if ppu else None,
            "flip_y": bool(flip_y),
            "devices": len(devices),
            "terminals": out}


def sidecar_path(gds_path: str) -> str:
    """``foo.gds`` -> ``foo.terminals.json``. Kept next to the GDS on purpose: the two
    travel together, and a map that goes missing is the whole problem this solves."""
    base = str(gds_path)
    if base.lower().endswith(".gds"):
        base = base[:-4]
    return base + ".terminals.json"


def write_terminal_map(gds_path: str, devices: Sequence, ppu: float, **kw) -> Optional[str]:
    """Write the sidecar next to ``gds_path``. Returns the path, or None if there was
    nothing to write (no terminals -- e.g. an alignment-layer-only export)."""
    doc = build_terminal_map(devices, ppu, gds_path=str(gds_path), **kw)
    if not doc["terminals"]:
        return None
    path = sidecar_path(gds_path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    return path
