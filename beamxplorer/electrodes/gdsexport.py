"""GDSII export for the generated electrode patterns (generalization roadmap #2).

DEPENDENCY-FREE: a minimal pure-Python GDSII writer (no gdstk/gdspy — those need a
compiled extension that doesn't load reliably on Windows/py3.14). Converts the tool's
PIXEL polygons (`[col, row]`, y-down) to microns via the scale (`ppu` = pixels per
micron) and writes per-layer polygons with `(layer, datatype)` + process/polarity
metadata (from ``LAYER_MAP``). Coordinates are stored in nm (µm user unit, nm db unit).

Y is negated on export (image y-down -> GDS y-up) so shape chirality is preserved.
A tiny ``read_gds`` is included for round-tripping / tests.
"""
from __future__ import annotations

import struct

import numpy as np

# Default GDS layer map. Each entry: gds layer/datatype + process + polarity.
# The device metal is ONE single-metal lift-off deposition, so the pad landing rects
# ride the SAME layer (7) as the contacts they extend -- they are one piece of metal on
# the mask, not a separate patterning step. (Was L2; merged into the contact layer.)
# Leads stay on L6 as the widening run between contact and pad.
LAYER_MAP = {
    "material": dict(layer=1, datatype=0, process="reference", polarity="clear"),
    "pad":      dict(layer=7, datatype=0, process="liftoff",   polarity="clear"),
    "lead":     dict(layer=6, datatype=0, process="liftoff",   polarity="clear"),
    "contact":  dict(layer=7, datatype=0, process="liftoff",   polarity="clear"),
    "etch":     dict(layer=10, datatype=0, process="etch",     polarity="dark"),
    # Hall-bar large-area etch EXPOSURE (the region to remove); the keep shape rides on the
    # "etch" datatype 0 as the unexposed hole, so the mask = exposure(dt1) - keep(dt0). Distinct
    # datatype on the same etch layer lets the mask writer boolean-subtract without a clipper.
    "exposure": dict(layer=10, datatype=1, process="etch",     polarity="dark"),
    "align":    dict(layer=63, datatype=0, process="align",    polarity="clear"),
    "label":    dict(layer=64, datatype=0, process="reference", polarity="clear"),
}
_DB_PER_UM = 1000                                   # db unit = 1 nm, user unit = 1 um


def px_to_um(poly, ppu, flip_y=True):
    """Pixel polygon (`[col,row]`) -> micron coordinates."""
    p = np.asarray(poly, float) / float(ppu)
    if flip_y:
        p[:, 1] = -p[:, 1]                          # image y-down -> GDS y-up
    return p


def _gds_real8(x):
    """8-byte GDSII real (sign + 7-bit excess-64 base-16 exponent + 56-bit mantissa)."""
    if x == 0:
        return b"\x00" * 8
    sign = 0x00
    if x < 0:
        sign = 0x80; x = -x
    exp = 0
    while x >= 1.0:
        x /= 16.0; exp += 1
    while x < 1.0 / 16.0:
        x *= 16.0; exp -= 1
    mant = int(round(x * (1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4; exp += 1
    return bytes([sign | ((exp + 64) & 0x7F)]) + mant.to_bytes(7, "big")


def _rec(rtype, dtype, payload=b""):
    return struct.pack(">HBB", 4 + len(payload), rtype, dtype) + payload


def _name(s, default="TOP"):
    b = (str(s) or default).encode("ascii", "replace")[:32]
    return b + (b"\x00" if len(b) % 2 else b"")


def write_gds_polys(path, polys_um, *, layer=6, datatype=0, cell_name="TESTPATTERN"):
    """Write a flat list of already-micron polygons (each an Nx2 array of ``[x_um, y_um]``) to
    one GDS layer -- for designed patterns (e.g. ``testpattern``) that are authored directly in
    microns, not derived from image pixels. Returns the path."""
    recs = [(int(layer), int(datatype), [tuple(map(float, p)) for p in np.asarray(poly, float)])
            for poly in polys_um if poly is not None and len(poly) >= 3]
    _write_gds_file(str(path), cell_name, recs)
    return str(path)


def _write_gds_file(path, cell_name, polys):
    """polys: list of (layer, datatype, list-of-(x_um, y_um)). Closed automatically."""
    ts = (0,) * 12
    out = bytearray()
    out += _rec(0x00, 0x02, struct.pack(">h", 600))                # HEADER v6
    out += _rec(0x01, 0x02, struct.pack(">12h", *ts))              # BGNLIB
    out += _rec(0x02, 0x06, _name("LIB"))                          # LIBNAME
    out += _rec(0x03, 0x05, _gds_real8(1.0 / _DB_PER_UM)           # UNITS: db-in-user,
                            + _gds_real8(1e-6 / _DB_PER_UM))       #        db-in-metres
    out += _rec(0x05, 0x02, struct.pack(">12h", *ts))              # BGNSTR
    out += _rec(0x06, 0x06, _name(cell_name))                      # STRNAME
    for layer, datatype, pts in polys:
        if len(pts) < 3:
            continue
        out += _rec(0x08, 0x00)                                    # BOUNDARY
        out += _rec(0x0D, 0x02, struct.pack(">h", int(layer)))     # LAYER
        out += _rec(0x0E, 0x02, struct.pack(">h", int(datatype)))  # DATATYPE
        coords = []
        for (xu, yu) in pts:
            coords += [int(round(xu * _DB_PER_UM)), int(round(yu * _DB_PER_UM))]
        coords += coords[0:2]                                      # close the ring
        out += _rec(0x10, 0x03, struct.pack(">%di" % len(coords), *coords))  # XY
        out += _rec(0x11, 0x00)                                    # ENDEL
    out += _rec(0x07, 0x00)                                        # ENDSTR
    out += _rec(0x04, 0x00)                                        # ENDLIB
    with open(path, "wb") as f:
        f.write(out)


def read_gds(path):
    """Minimal reader -> list of (layer, datatype, [(x_um, y_um), ...])."""
    with open(path, "rb") as f:
        data = f.read()
    polys = []; cur = None; i = 0
    while i + 4 <= len(data):
        length, rtype, _ = struct.unpack(">HBB", data[i:i + 4])
        if length < 4:
            break
        payload = data[i + 4:i + length]; i += length
        if rtype == 0x08:
            cur = {"layer": 0, "datatype": 0, "xy": []}
        elif rtype == 0x0D and cur is not None:
            cur["layer"] = struct.unpack(">h", payload[:2])[0]
        elif rtype == 0x0E and cur is not None:
            cur["datatype"] = struct.unpack(">h", payload[:2])[0]
        elif rtype == 0x10 and cur is not None:
            n = len(payload) // 4
            vals = struct.unpack(">%di" % n, payload)
            cur["xy"] = [(vals[k] / _DB_PER_UM, vals[k + 1] / _DB_PER_UM)
                         for k in range(0, n, 2)]
        elif rtype == 0x11 and cur is not None:
            polys.append((cur["layer"], cur["datatype"], cur["xy"])); cur = None
    return polys


def _pad_rect(bbox):
    x, y, w, h = bbox
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def cross_mark(cx, cy, size, arm):
    """A plus/cross alignment fiducial centred at ``(cx, cy)``: total span ``size`` on each
    axis, arm half-width ``arm``. One closed 12-vertex polygon (same coord space as the
    input, i.e. PX before ``px_to_um``). A cross is the standard local litho fiducial."""
    s = float(size) / 2.0; a = float(arm)
    return [[cx - a, cy - s], [cx + a, cy - s], [cx + a, cy - a], [cx + s, cy - a],
            [cx + s, cy + a], [cx + a, cy + a], [cx + a, cy + s], [cx - a, cy + s],
            [cx - a, cy + a], [cx - s, cy + a], [cx - s, cy - a], [cx - a, cy - a]]


def _set_bbox_px(s):
    """Bounding box ``[x0, y0, x1, y1]`` (px) over one device's drawn geometry, or None."""
    xs, ys = [], []
    for key in ("contacts", "leads", "channel", "etch"):
        for poly in s.get(key, []) or []:
            if poly is not None and len(poly) >= 2:
                p = np.asarray(poly, float)
                xs += [float(p[:, 0].min()), float(p[:, 0].max())]
                ys += [float(p[:, 1].min()), float(p[:, 1].max())]
    for bbox in s.get("pads", []) or []:
        x, y, w, h = bbox
        xs += [x, x + w]; ys += [y, y + h]
    return [min(xs), min(ys), max(xs), max(ys)] if xs else None


def _core_bbox_px(s):
    """Bbox over the device CORE on the flake -- contacts + Hall-bar channel -- NOT the
    far-reaching leads/pads. Local align fiducials placed off THIS cluster around the actual
    device instead of scattering out at the lead tips (which read as 'random crosses' in the GDS).
    Falls back to the full set bbox when there is no core."""
    xs, ys = [], []
    for key in ("contacts", "channel"):
        for poly in s.get(key, []) or []:
            if poly is not None and len(poly) >= 2:
                p = np.asarray(poly, float)
                xs += [float(p[:, 0].min()), float(p[:, 0].max())]
                ys += [float(p[:, 1].min()), float(p[:, 1].max())]
    return [min(xs), min(ys), max(xs), max(ys)] if xs else _set_bbox_px(s)


def label_polys_px(text, s, ppu, h_um=20.0):
    """Vector-font ``text`` as PX polygons placed just below device ``s``'s core, ``h_um`` um tall
    -- so a sliced GDS is SELF-IDENTIFYING (device number + wafer coordinate) instead of an
    anonymous shape floating at some coordinate. Reuses ``testpattern``'s stroke font. The glyph y
    is pre-reflected around the baseline so the export y-flip renders it UPRIGHT (like the pattern)."""
    from . import testpattern
    bb = _core_bbox_px(s)
    if bb is None or not text:
        return []
    x0, y0, x1, y1 = bb
    h = float(h_um) * float(ppu)
    base = y1 + 0.9 * h                             # just below the device (px, y-down)
    out = []
    for p in testpattern.text_polys(str(text), x0, base, h):
        p = np.asarray(p, float).copy()
        p[:, 1] = 2.0 * base - p[:, 1]             # reflect y so the export flip -> upright
        out.append(p)
    return out


def align_marks_px(s, size_px, offset_px):
    """Four cross fiducials at the corners of device ``s``'s CORE bounding box (flake contacts +
    channel), pushed ``offset_px`` OUTWARD so they cluster LOCALLY around the device (clear of the
    flake) rather than scattering to the lead tips. Four over-determines the local alignment
    (translation + rotation + scale). Returns a list of PX polygons."""
    bb = _core_bbox_px(s)
    if bb is None:
        return []
    x0, y0, x1, y1 = bb
    corners = [(x0 - offset_px, y0 - offset_px), (x1 + offset_px, y0 - offset_px),
               (x1 + offset_px, y1 + offset_px), (x0 - offset_px, y1 + offset_px)]
    arm = max(1.0, 0.15 * size_px)
    return [cross_mark(cx, cy, size_px, arm) for (cx, cy) in corners]


def _device_polys(s, ppu, flip_y, lm, polys, counts):
    """Append one device's contacts/leads/pads/etch/channel polys (converted to um)."""
    def add(kind, poly):
        m = lm[kind]
        polys.append((m["layer"], m["datatype"], [tuple(p) for p in px_to_um(poly, ppu, flip_y)]))
        counts[kind] = counts.get(kind, 0) + 1
    for c in s.get("contacts", []) or []:
        if c is not None and len(c) >= 3:
            add("contact", c)
    for lead in s.get("leads", []) or []:
        if lead is not None and len(lead) >= 3:
            add("lead", lead)
    for bbox in s.get("pads", []) or []:
        add("pad", _pad_rect(bbox))
    for e in s.get("etch", []) or []:               # etch mask (own layer, dark/etch)
        if e is not None and len(e) >= 3:
            add("etch", e)
    for ex in s.get("exposure", []) or []:          # Hall-bar large-area exposure = REMOVE region
        if ex is not None and len(ex) >= 3:
            add("exposure", ex)
    for ch in s.get("channel", []) or []:           # Hall-bar channel (KEEP shape = unexposed hole)
        if ch is not None and len(ch) >= 3:
            add("etch", ch)


def export_gds(out_path, sets, ppu, *, targets=None, align_polys=None, cell_name="DEVICE",
               flip_y=True, layer_map=None, align_marks=False, align_um=20.0,
               align_offset_um=40.0, slice_devices=False, labels=None):
    """Write electrode ``sets`` (list of geom dicts with ``contacts``/``leads``/``pads``
    in pixels, from ``generate_electrode_polys``) to GDSII. ``ppu`` = pixels per micron.
    ``targets`` = optional flake vertex arrays -> reference 'material' layer. ``align_polys`` =
    optional feature outlines thresholded from the image (the substrate grid / pads / marks) ->
    the 'align' layer (63), a registration reference for the maskless-litho tool.

    Local alignment (for maskless litho registration): when ``align_marks`` is on, four
    cross fiducials (``align_um`` across, layer 63) are placed around EACH device, offset
    ``align_offset_um`` outward -- so every small pattern carries its own local alignment
    reference. ``slice_devices`` additionally writes ONE GDS FILE PER DEVICE (each with its
    own marks) as ``<stem>_dev<N>.gds`` -> returns ``([paths], counts)``; otherwise a single
    file -> ``(path, counts)``."""
    from pathlib import Path
    lm = layer_map or LAYER_MAP
    sz = float(align_um) * float(ppu); off = float(align_offset_um) * float(ppu)

    def _add(polys, counts, kind, poly):
        m = lm[kind]
        polys.append((m["layer"], m["datatype"], [tuple(p) for p in px_to_um(poly, ppu, flip_y)]))
        counts[kind] = counts.get(kind, 0) + 1

    labels = list(labels or [])

    def _label_for(idx):                            # per-device identifying text (idx 0-based)
        return labels[idx] if idx < len(labels) else None

    if slice_devices:                               # one small pattern per device + local marks
        base = Path(out_path); paths = []; counts = {}
        for i, s in enumerate(sets or [], 1):
            if not s:
                continue
            fpolys = []
            _device_polys(s, ppu, flip_y, lm, fpolys, counts)
            if align_marks:
                for mk in align_marks_px(s, sz, off):
                    _add(fpolys, counts, "align", mk)
            for lab in label_polys_px(_label_for(i - 1), s, ppu):   # self-identify the slice
                _add(fpolys, counts, "label", lab)
            fp = base.with_name(f"{base.stem}_dev{i}{base.suffix or '.gds'}")
            _write_gds_file(str(fp), f"{cell_name}_{i}", fpolys)
            paths.append(str(fp))
        return paths, counts

    polys = []; counts = {}
    for v in (targets or []):
        if v is not None and len(v) >= 3:
            _add(polys, counts, "material", v)
    for poly in (align_polys or []):                # image-thresholded registration features
        if poly is not None and len(poly) >= 3:
            _add(polys, counts, "align", poly)
    for i, s in enumerate(sets or []):
        if not s:
            continue
        _device_polys(s, ppu, flip_y, lm, polys, counts)
        if align_marks:                             # local fiducials around each device
            for mk in align_marks_px(s, sz, off):
                _add(polys, counts, "align", mk)
        for lab in label_polys_px(_label_for(i), s, ppu):   # per-device identifying text
            _add(polys, counts, "label", lab)
    _write_gds_file(str(out_path), cell_name, polys)
    return str(out_path), counts
