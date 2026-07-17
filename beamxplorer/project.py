"""AutoDraw project files (``.adproj``): save a whole workbench session and
reload it exactly as it was.

A project stores the image path, the µm/px scale, the generator params, the
pattern, and — per device — the triangle, the full geometry (contacts / leads /
pads / detected / channel / etch), and the edit flags. Loading **redraws the
saved geometry rather than re-routing**, which is the only thing that survives
manual vertex edits across sessions: a re-route would regenerate the machine's
answer and silently discard the operator's hand corrections.

Each device also carries a CHIP-RELATIVE id — the fiducial grid site
(``col``/``row`` plus a row-major ``serial``) and the device's local offset
within that site. Stage coordinates are useless for re-finding a device later:
after exposure the sample is unmounted for development and lift-off, so the
stage frame is gone. Re-mounting and re-scanning gives fresh fiducials, and
``site`` + ``offset`` re-derive the device position from them
(``detect_crosses`` → :func:`~beamxplorer.electrodes.coordmap.fit_grid` →
``pixel_of(site)``). That is what makes per-device outcome feedback possible
after the fact.

This module is deliberately GUI-free: it raises on bad input and never pops a
dialog, so the tab owns all user-facing error reporting and it stays testable
headless.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT = "autodraw-project"
VERSION = 1

# Geometry keys stored per device. Each is a list of Nx2 polygons except
# "pads"/"detected", which are [x, y, w, h] rects.
_POLY_KEYS = ("contacts", "leads", "channel", "etch", "exposure")
_RECT_KEYS = ("pads", "detected")


def jsonify(o):
    """Recursively convert numpy arrays / scalars to plain JSON types."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, dict):
        return {k: jsonify(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(x) for x in o]
    return o


def geom_to_numpy(g):
    """A saved (JSON) geometry dict back into the numpy/tuple shapes the
    generator and the overlays expect."""
    out = dict(g or {})
    for k in _POLY_KEYS:
        out[k] = [np.asarray(p, float) for p in (out.get(k) or [])]
    for k in _RECT_KEYS:
        out[k] = [tuple(float(x) for x in b) for b in (out.get(k) or [])]
    return out


def site_of(centre, grid):
    """Chip-relative id for a device at pixel ``centre`` on a fitted ``grid``.

    Returns ``{"col", "row", "serial", "offset_px"}`` — the grid site plus the
    device's offset from that site's node — or ``None`` without a grid. The
    offset is what pins a device to a spot *within* its site, so re-scanning a
    re-mounted chip re-derives the pixel as ``pixel_of(col, row) + offset_px``.
    """
    if grid is None:
        return None
    cx, cy = float(centre[0]), float(centre[1])
    col, row = grid.index_of((cx, cy))
    node = np.asarray(grid.pixel_of(col, row), float).ravel()
    return {"col": int(col), "row": int(row),
            "serial": int(grid.serial(col, row)),
            "offset_px": [cx - float(node[0]), cy - float(node[1])]}


# A real lattice fits its nodes to a small fraction of the pitch; a spurious
# one does not. Measured on the sample chip: the true 2x2 fiducial grid fits at
# residual/pitch ~= 0.001, while a fit over mis-detected peaks lands at ~0.33.
# 5% sits between them with ~50x margin either way.
_MAX_RESIDUAL_FRAC = 0.05


def fit_chip_grid(img, *, arm_px=20.0, width_px=4.0, polarity="auto"):
    """Fit the chip's fiducial lattice from cross marks in ``img``.

    Returns a ``GridMap``, or ``None`` when the image has no usable fiducials
    (fewer than 4 crosses, collinear, or a poor fit). Callers treat ``None`` as
    "no chip-relative id available" rather than an error — plenty of frames are
    imaged off the fiducial grid.

    ``polarity`` defaults to ``"auto"`` because fiducials are bright on some
    chips and dark on others; guessing wrong finds dozens of spurious peaks
    instead of the marks.

    The residual check is the important part. ``fit_grid`` will happily return a
    lattice fitted through mis-detected peaks, and a WRONG site id is worse than
    no id at all: the whole point is re-finding a device on a re-mounted chip,
    where nothing else would reveal that the frame was bogus.
    """
    from .electrodes import coordmap

    try:
        crosses = coordmap.detect_crosses(img, arm_px=arm_px, width_px=width_px,
                                          polarity=polarity)
    except Exception:
        return None
    centres = [np.asarray(c.xy, float).ravel()[:2] for c in (crosses or [])]
    if len(centres) < 4:                       # fit_grid needs >= 4 nodes
        return None
    try:
        grid = coordmap.fit_grid(np.asarray(centres, float))
    except Exception:
        return None
    if grid is None:
        return None
    pitch = min(grid.pitch)
    if pitch <= 0 or grid.residual_px > _MAX_RESIDUAL_FRAC * pitch:
        return None                            # fitted noise, not the chip
    return grid


def build(*, image, scale, params, pattern, devices, grid=None, extra=None):
    """Assemble a project dict.

    ``devices`` is a list of ``{"triangle", "outline", "geom", "eparams",
    "epattern", "forced", "edited", "drawn"}``. Geometry is stored verbatim so
    the load path can redraw it without touching the router.
    """
    out = {
        "format": FORMAT, "version": VERSION,
        "image": str(image) if image else None,
        "scale": scale, "params": jsonify(params or {}),
        "pattern": pattern,
        "devices": [],
    }
    if extra:
        out.update(jsonify(extra))
    for i, d in enumerate(devices):
        tri = d.get("triangle")
        centre = None
        if tri is not None and len(tri) >= 3:
            v = np.asarray(tri, float)
            centre = (float(v[:, 0].mean()), float(v[:, 1].mean()))
        rec = {
            "id": int(d.get("id", i + 1)),
            "triangle": jsonify(tri),
            "outline": jsonify(d.get("outline")),
            "eparams": jsonify(d.get("eparams")),
            "epattern": d.get("epattern"),
            "elec_forced": bool(d.get("forced")),
            "elec_edited": bool(d.get("edited")),
            # This device's triangle was DRAWN by the operator, not detected.
            # Provenance only — nothing reads it yet, but it cannot be
            # recovered from the geometry afterwards, so it is written now.
            # Additive and defaults False, so older projects load unchanged.
            "elec_drawn": bool(d.get("drawn")),
            "geom": jsonify(d.get("geom") or {}),
            "centre_px": list(centre) if centre else None,
            "site": site_of(centre, grid) if centre else None,
        }
        out["devices"].append(rec)
    return out


def save(path, proj) -> str:
    """Write ``proj`` as JSON. Raises OSError/TypeError on failure."""
    path = str(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(proj, f)
    return path


def load(path) -> dict:
    """Read a project file. Raises ValueError if it is not one."""
    with open(path, "r", encoding="utf-8") as f:
        proj = json.load(f)
    if not isinstance(proj, dict) or proj.get("format") != FORMAT:
        raise ValueError("Not an AutoDraw project file")
    if int(proj.get("version", 0)) > VERSION:
        raise ValueError(
            f"Project version {proj.get('version')} is newer than this build "
            f"(supports {VERSION})")
    proj.setdefault("devices", [])
    return proj


def default_path(image_path) -> str:
    """The .adproj path sitting next to ``image_path``."""
    if not image_path:
        return "untitled.adproj"
    return str(Path(image_path).with_suffix(".adproj"))
