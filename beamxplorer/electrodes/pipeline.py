"""AutoDraw orchestrator — port of the ``autodrawElectrodes`` click pipeline.

Ties detection → assignment → routing into one call, with no GUI:

    detect pads  ->  pick triangle at a click  ->  assign 3 pads  ->
    build the centroid-anchored electrode set (Phase A stubs + Phase B routes)

:func:`autodraw_electrodes` returns the full result; :func:`detect_and_route`
is the thin ``img -> polygons`` contract used by the API-driven AutoDraw
starter (``examples/autodraw_starter.py``). The polygons it returns are in
pixel ``[col, row]`` coordinates, ready for ``autodraw.pixels_to_microns``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import _imageops as io
from . import generate
from .assign import Assignment, assign_electrodes
from .pads import Pad, detect_contact_pads
from .route import build_electrode_set
from .triangles_v1 import pick_triangle
from .triangles_v2 import pick_triangle_by_click_v2


class AutodrawError(RuntimeError):
    """Raised by :func:`detect_and_route` when no electrode set can be built."""


@dataclass
class AutodrawResult:
    triangle: Optional[np.ndarray]      # 3x2 [x,y] or None
    pads: List[Pad]
    assignment: Optional[Assignment]
    base_polys: List[np.ndarray] = field(default_factory=list)
    pad_polys: List[np.ndarray] = field(default_factory=list)
    msg: str = ""

    @property
    def ok(self) -> bool:
        return (self.triangle is not None and self.assignment is not None
                and self.msg == "" and len(self.pad_polys) == 3)

    @property
    def polys(self) -> List[np.ndarray]:
        return list(self.base_polys) + list(self.pad_polys)


def autodraw_electrodes(img, click_xy, *, wire_width_px=2.5, spacing_px=6,
                        pad_brightness=0.70, pad_min_area_frac=0.004,
                        method="v1", pads=None) -> AutodrawResult:
    """Run the full AutoDraw pipeline for one click. ``img`` may be a path or
    array; ``method`` selects the V1 grow-box (``'v1'``) or V2 magic-wand
    (``'v2'``) triangle picker.

    Mirrors the per-click flow of ``autodrawElectrodes.onClick``: the returned
    :class:`AutodrawResult` carries the same status strings the MATLAB tool put
    in the figure title (empty ``msg`` == success).
    """
    img_u8, img_d = io.read_gray(img)

    if pads is None:
        pads = detect_contact_pads(img_d, pad_brightness, pad_min_area_frac)

    if method == "v2":
        v = pick_triangle_by_click_v2(img_d, click_xy)
    else:
        v = pick_triangle(img_d, click_xy)

    if v is None:
        return AutodrawResult(None, pads, None,
                              msg="No triangle found at that click — try again")

    if len(pads) < 3:
        return AutodrawResult(v, pads, None,
                              msg=f"Triangle found — only {len(pads)} pads (need 3)")

    a = assign_electrodes(v, pads)
    if a is None:
        return AutodrawResult(v, pads, None,
                              msg="Triangle found — could not pair it with 3 pads")

    es = build_electrode_set(a, wire_width_px, spacing_px)
    return AutodrawResult(v, pads, a, base_polys=es.base_polys,
                          pad_polys=es.pad_polys, msg=es.msg)


#: Device patterns handled by the rich generator (``generate.py``); anything else
#: (``"3term"`` / ``None``) uses the legacy 3-terminal-T ``build_electrode_set``. The etched
#: shapes are taken from the generator's own registry, so a shape added there is routable
#: here immediately instead of silently falling through to the 3-terminal-T path.
RICH_PATTERNS = ("fet2", "fetn", "fet3", "hall") + tuple(generate.ETCH_SHAPES)


def detect_and_route(img, click_xy=None, *, pattern="3term", wire_width_px=2.5,
                     spacing_px=6, pad_brightness=0.70, pad_min_area_frac=0.004,
                     method="v1", **gen_kwargs):
    """``img -> list of Nx2 [col,row] polygons`` (the AutoDraw starter contract).

    Detects pads, picks the triangle at ``click_xy`` (defaults to image centre),
    and routes electrodes, returning the polygons to expose. Raises
    :class:`AutodrawError` if no complete set can be built — never a partial one.

    ``pattern`` selects the device geometry:
      * ``"3term"`` (default) — the classic 2-parallel + 1-perpendicular T
        (3 base stubs + 3 pad routes), via :func:`build_electrode_set`.
      * ``"fet2"`` / ``"fetn"`` / ``"fet3"`` / ``"hall"`` / ``"hallbar"`` — the
        richer library from :mod:`beamxplorer.electrodes.generate` (parallel-FET
        pair / N-terminal / T / Hall / etched Hall-bar). Extra generator
        parameters (``n_terminals``, ``hall_pairs``, ``overhang_px``, ``rot_deg``,
        ``channel_w`` …) pass through as ``**gen_kwargs``.
    """
    img_u8, img_d = io.read_gray(img)
    if click_xy is None:
        h, w = img_d.shape
        click_xy = ((w - 1) / 2.0, (h - 1) / 2.0)
    if pattern in RICH_PATTERNS:
        return _route_rich(img_u8, img_d, click_xy, pattern, wire_width_px,
                           spacing_px, pad_brightness, pad_min_area_frac, method,
                           gen_kwargs)
    res = autodraw_electrodes(img_d, click_xy, wire_width_px=wire_width_px,
                              spacing_px=spacing_px, pad_brightness=pad_brightness,
                              pad_min_area_frac=pad_min_area_frac, method=method)
    if not res.ok:
        raise AutodrawError(res.msg or "AutoDraw failed to build an electrode set")
    return res.polys


def _route_rich(img_u8, img_d, click_xy, pattern, wire_width_px, spacing_px,
                pad_brightness, pad_min_area_frac, method, gen_kwargs):
    """Route one of the rich :mod:`generate` patterns: detect pads, fit the flake
    triangle at the click, then ``generate_electrode_polys``. Returns the metal
    polygons to expose (contacts + tapered leads + generated pads) as Nx2 [col,row]."""
    from . import generate as gen
    pads = detect_contact_pads(img_d, pad_brightness, pad_min_area_frac)
    if len(pads) < 2:
        raise AutodrawError(f"{pattern}: found {len(pads)} pad(s), need at least 2")
    if method == "v2":
        v = pick_triangle_by_click_v2(img_d, click_xy)
    else:
        v = pick_triangle(img_d, click_xy)
    if v is None:
        raise AutodrawError("No triangle found at that click — try again")
    res = gen.generate_electrode_polys(
        gen._ArraySource(img_u8), v, pattern=pattern, pads=pads,
        wire_px=wire_width_px, gap_px=spacing_px, **gen_kwargs)
    if not res.get("leads"):
        raise AutodrawError(res.get("msg") or f"{pattern}: could not route the leads")
    polys = list(res.get("contacts") or []) + list(res.get("leads") or [])
    for rect in (res.get("pads") or []):          # generated pads are [x,y,w,h]
        x, y, w, h = [float(t) for t in rect]
        polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float))
    return [np.asarray(p, float) for p in polys if p is not None and len(p) >= 3]


# ----------------------------------------------------------- overlay

GOLD = (255, 215, 0)
MAGENTA = (255, 51, 255)
CYAN = (77, 204, 255)


def render_overlay(img, result: AutodrawResult, path=None, *, show_pads=True):
    """Render an AutoDraw result onto the frame and (optionally) save a PNG.

    Reproduces the ``autodrawElectrodes`` figure: cyan pad boxes, the magenta
    fitted triangle, and gold electrode polygons (base stubs + pad routes).
    Returns the ``HxWx3`` uint8 overlay (also written to ``path`` if given).
    """
    from PIL import Image, ImageDraw

    img_u8, _ = io.read_gray(img)
    rgb = Image.fromarray(np.repeat(img_u8[:, :, None], 3, axis=2).astype(np.uint8))
    d = ImageDraw.Draw(rgb)

    if show_pads:
        for pad in result.pads:
            x, y, w, h = [float(t) for t in pad.bbox]
            d.rectangle([x, y, x + w, y + h], outline=CYAN, width=1)

    for poly in result.polys:
        if poly is None or len(poly) < 3:
            continue
        d.polygon([(float(x), float(y)) for x, y in poly], fill=GOLD)

    if result.triangle is not None:
        tv = [(float(x), float(y)) for x, y in result.triangle]
        d.line(tv + [tv[0]], fill=MAGENTA, width=1)

    out = np.array(rgb)
    if path is not None:
        rgb.save(str(path))
    return out


# ----------------------------------------------------------- sample data

def bundled_sample_image() -> Optional[str]:
    """Path to the chip image bundled with the package (portable, no repo)."""
    try:
        from importlib.resources import files
        p = files(__package__).joinpath("data", "sample_chip.bmp")
        if p.is_file():
            return str(p)
    except (ModuleNotFoundError, FileNotFoundError, AttributeError, TypeError):
        pass
    # Fallback for an odd layout: resolve next to this file.
    local = Path(__file__).resolve().parent / "data" / "sample_chip.bmp"
    return str(local) if local.is_file() else None


def sample_materials_dir() -> Optional[Path]:
    """The MATLAB ``dev/Autodraw/Materials`` sample set, *if* running inside the
    BeamXplorer repo. Dev convenience only — the package does not depend on it."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "Autodraw" / "Materials"
        if cand.is_dir():
            return cand
    return None


def default_image() -> Optional[str]:
    """The default chip image: the bundled sample (portable), else the repo
    Materials default if present, else ``None``."""
    s = bundled_sample_image()
    if s:
        return s
    mats = sample_materials_dir()
    if mats is None:
        return None
    default = mats / "26.02.25.11.51.03.bmp"
    if default.is_file():
        return str(default)
    bmps = sorted(p for p in mats.glob("*.bmp") if "_detected" not in p.name)
    return str(bmps[0]) if bmps else None


def ask_for_image() -> Optional[str]:
    """Open a file dialog to choose a chip image (MATLAB ``uigetfile`` parity).

    Returns the chosen path, or ``None`` if cancelled or tkinter is unavailable.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a chip image",
        filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff *.gif"),
                   ("All files", "*.*")])
    root.update()
    root.destroy()
    return path or None


def resolve_image(img=None, *, ask: bool = False) -> Optional[str]:
    """Decide which image to use (the ``resolveDefaultImage`` policy).

    Priority: an explicit ``img`` → (a file dialog if ``ask``) → the bundled
    default chip → a file dialog as a last resort.
    """
    if img:
        return str(img)
    if ask:
        chosen = ask_for_image()
        if chosen:
            return chosen
    d = default_image()
    if d:
        return d
    return ask_for_image()
