"""Contact-pad detection — port of ``detectContactPads.m``, rebuilt around cv2
plus the pad lattice.

Locates large, bright, rectangular contact pads in a microscopy image.

Why this is not just a threshold
--------------------------------
The MATLAB original (and this port until now) was a single GLOBAL brightness
threshold (``img_d > bright_thresh``) + fill + disk-open + connected components.
That fails the way global thresholds always fail: real frames are unevenly
illuminated, so one cut-off cannot be right everywhere. Raise it and the dim
corner of the frame loses its pads; lower it and the bright centre floods into
one blob. Pads are then missed in exactly the places where the operator can
still plainly see them, which is what "thresholding doesn't work well" means in
practice.

Three things fix that, in order of increasing leverage:

1. **Illumination normalisation** (CLAHE) before any threshold, so a single
   cut-off is meaningful across the whole frame.
2. **An ensemble of thresholds** rather than one: CLAHE+Otsu, CLAHE+adaptive
   (local mean over a block several pad-pitches wide), and the legacy global
   cut. Each is fused by contour, so a pad only has to survive *one* of them.
   Shape is then judged geometrically — ``minAreaRect`` squareness + rect fill —
   instead of by brightness alone.
3. **Periodicity** — the decisive one. Contact pads are a manufactured regular
   lattice, so the pads that *are* found predict where the missed ones must be.
   :func:`~beamxplorer.electrodes.coordmap.fit_grid` fits the 2-D lattice
   (rotation/aspect robust) to the confident detections, and every unoccupied
   node inside the observed extent is re-examined with a *local, relative*
   contrast test calibrated on the confident pads. A pad too dim for any global
   cut-off is still bright relative to the substrate right next to it, so it is
   recovered — which no pure-threshold method can do, because the evidence that
   it is a pad is partly the fact that its neighbours are pads.

Predicted pads are never invented blind: a node with no local evidence is left
empty (a chip legitimately has gaps), and every Pad carries ``source`` /
``score`` so a caller can tell a measured pad from a recovered one.

cv2 is optional throughout — without it (or if a cv2 call raises) this falls
back to the original global-threshold implementation, which is preserved
verbatim as :func:`_detect_threshold`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _imageops as io

try:                                    # OPTIONAL - see module docstring
    import cv2 as _cv2
except Exception:                       # pragma: no cover - depends on install
    _cv2 = None


@dataclass
class Pad:
    """A detected contact pad.

    Attributes
    ----------
    center : (x, y) centroid
    bbox   : [x, y, w, h] axis-aligned bounding box
    area   : pixel count
    corners: 4x2 axis-aligned bbox corners (clockwise from top-left)
    angle  : ``minAreaRect`` rotation in degrees (0.0 on the fallback path)
    source : ``"threshold"`` (measured, global cut), ``"adaptive"`` (measured,
             cv2 ensemble), ``"grid"`` (recovered from the pad lattice) or
             ``"virtual"`` (not on the chip at all -- synthesized by
             ``generate._virtual_pads`` for a substrate that has no pads)
    score  : detection confidence in [0, 1]. Measured pads score their geometric
             crispness (rect fill x squareness); pads recovered from the lattice
             score their local contrast relative to the confident pads' median.
             1.0 on the cv2-free fallback path, which has no such measure.
    clipped: the pad runs off the frame edge, so only part of it is visible and
             ``center`` is the centroid of that visible part, NOT of the pad.
             Callers routing to a pad already drop these (they need the whole
             pad); the lattice fit excludes them for the same reason.
    """
    center: np.ndarray
    bbox: np.ndarray
    area: float
    corners: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))
    angle: float = 0.0
    source: str = "threshold"
    score: float = 1.0
    clipped: bool = False


def _bbox_corners(x, y, w, h) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


# ------------------------------------------------------ the legacy fallback

def _detect_threshold(img_d, bright_thresh: float, min_area: float):
    """The original global-brightness implementation (``detectContactPads.m``).

    Bright pixels are filled, opened with a disk(3), and connected components
    that are large enough and solid enough (solidity >= 0.80) are kept. Used as
    one member of the cv2 ensemble, and as the whole detector when cv2 is absent.
    """
    bright = img_d > bright_thresh
    bright = io.fill_holes(bright)
    bright = io.binary_open_disk(bright, 3)

    pads = []
    for p in io.regionprops8(bright):
        if p.area < min_area:
            continue
        if p.solidity < 0.80:
            continue
        min_row, min_col, max_row, max_col = p.bbox
        w = max_col - min_col
        h = max_row - min_row
        cen_row, cen_col = p.centroid
        rows, cols = img_d.shape
        clipped = bool(min_col <= 1 or min_row <= 1
                       or max_col >= cols - 1 or max_row >= rows - 1)
        pads.append(Pad(center=np.array([cen_col, cen_row], float),
                        bbox=np.array([min_col, min_row, w, h], float),
                        area=float(p.area),
                        corners=_bbox_corners(min_col, min_row, w, h),
                        source="threshold", clipped=clipped))
    return pads


# --------------------------------------------------- cv2 measured detection

def _odd(v: int) -> int:
    v = int(v)
    return v if v % 2 else v + 1


def _pads_from_mask(mask_u8, min_area: float, max_area: float, source: str, shape):
    """Contours -> pad-shaped Pads, judged by ``minAreaRect`` rather than brightness.

    A pad running off the frame edge is only PARTLY visible, so it is a rectangle
    *fragment* and fails a squareness test through no fault of its own — the edge
    of a chip image is full of them. Border-touching contours therefore get the
    relaxed gate (still rectangular, still big enough) and are flagged
    ``clipped``; only fully-visible contours must be square.
    """
    rows, cols = shape
    cs, _ = _cv2.findContours(mask_u8, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        area = float(_cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        (rcx, rcy), (rw, rh), ang = _cv2.minAreaRect(c)
        if rw < 1 or rh < 1:
            continue
        x, y, w, h = _cv2.boundingRect(c)            # axis-aligned: the contract
        clipped = bool(x <= 1 or y <= 1 or x + w >= cols - 1 or y + h >= rows - 1)
        sq = min(rw, rh) / max(rw, rh)
        if not clipped and sq < 1.0 / 1.6:
            continue                                 # a whole pad is square-ish
        fill = area / max(1.0, rw * rh)
        if fill < 0.75:                              # ...and fills its own rect
            continue
        out.append(Pad(center=np.array([rcx, rcy], float),
                       bbox=np.array([x, y, w, h], float), area=area,
                       corners=_bbox_corners(x, y, w, h),
                       angle=float(ang), source=source, clipped=clipped,
                       score=float(fill if clipped else fill * sq)))
    return out


def _detect_cv2(img_d, bright_thresh: float, min_area: float, max_area: float):
    """CLAHE-normalised threshold ENSEMBLE -> contours -> square-pad geometry."""
    u8 = np.round(np.clip(img_d, 0.0, 1.0) * 255.0).astype(np.uint8)
    eq = _cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)

    masks = []
    # (a) CLAHE + Otsu: with the illumination flattened, one global cut is fair.
    _t, m_otsu = _cv2.threshold(eq, 0, 255, _cv2.THRESH_BINARY | _cv2.THRESH_OTSU)
    masks.append(("adaptive", m_otsu))
    # (b) CLAHE + adaptive mean. The block must span several pads, or the local
    # mean tracks the pad's own interior and hollows it out into a ring.
    blk = _odd(max(31, min(img_d.shape) // 4))
    masks.append(("adaptive", _cv2.adaptiveThreshold(
        eq, 255, _cv2.ADAPTIVE_THRESH_MEAN_C, _cv2.THRESH_BINARY, blk, -5)))
    # (c) the legacy global cut, on the raw frame -- still the sharpest evidence
    # where illumination happens to be even.
    masks.append(("threshold", ((img_d > bright_thresh).astype(np.uint8) * 255)))

    k = io.disk(3).astype(np.uint8)
    pads = []
    for source, m in masks:
        m = _cv2.morphologyEx(m, _cv2.MORPH_CLOSE, k)     # seal pad interiors
        m = _cv2.morphologyEx(m, _cv2.MORPH_OPEN, k)      # drop speckle
        pads.extend(_pads_from_mask(m, min_area, max_area, source, img_d.shape))
    return _dedupe(pads)


def _dedupe(pads, tol_frac: float = 0.5):
    """Fuse detections of the same pad across the ensemble, keeping the CRISPEST.

    Two detections are the same pad when their centres are within ``tol_frac`` of
    the typical pad size -- pads are well separated on the lattice, so this needs
    no IoU.

    Ranking by ``score`` (rect fill x squareness) rather than by area matters:
    the pads carry a bright halo, and the most permissive ensemble member bleeds
    into it and returns a slightly larger, less square, off-centre box. Keeping
    the largest would systematically prefer exactly that box; keeping the
    crispest prefers the member whose threshold landed on the pad edge.
    """
    if not pads:
        return []
    pads = sorted(pads, key=lambda p: (-p.score, -p.area))
    typ = float(np.median([max(p.bbox[2], p.bbox[3]) for p in pads]))
    tol = max(3.0, tol_frac * typ)
    kept: list[Pad] = []
    cen: list[np.ndarray] = []
    for p in pads:
        c = np.asarray(p.center, float)
        if cen and np.min(np.hypot(*(np.asarray(cen) - c).T)) < tol:
            continue
        kept.append(p)
        cen.append(c)
    return kept


# ------------------------------------------------- lattice-based recovery

def _local_contrast(img_d, cx, cy, half, ring):
    """Pad-vs-substrate contrast at ``(cx, cy)``: patch median minus the median of
    the surrounding ring. Local and relative, so it is immune to the illumination
    gradient that defeats a global cut-off. Returns ``None`` off-frame."""
    rows, cols = img_d.shape
    x0, x1 = int(round(cx - half)), int(round(cx + half))
    y0, y1 = int(round(cy - half)), int(round(cy + half))
    if x0 < 0 or y0 < 0 or x1 >= cols or y1 >= rows or x1 <= x0 or y1 <= y0:
        return None
    patch = img_d[y0:y1 + 1, x0:x1 + 1]
    rx0, rx1 = max(0, int(cx - ring)), min(cols - 1, int(cx + ring))
    ry0, ry1 = max(0, int(cy - ring)), min(rows - 1, int(cy + ring))
    outer = img_d[ry0:ry1 + 1, rx0:rx1 + 1]
    if outer.size <= patch.size:
        return None
    m = np.ones(outer.shape, bool)                     # ring = outer box minus patch
    m[y0 - ry0:y1 - ry0 + 1, x0 - rx0:x1 - rx0 + 1] = False
    if not m.any():
        return None
    return float(np.median(patch) - np.median(outer[m]))


def _predict_from_grid(img_d, pads, min_frac: float = 0.35):
    """Recover pads the thresholds missed, from the periodicity of those they found.

    Fits the pad lattice to the confident detections, then re-examines every
    unoccupied node the lattice places on the frame with :func:`_local_contrast`,
    calibrated against the confident pads' own median contrast. Returns the newly
    recovered Pads (possibly empty). The frame bounds the search, and a node with
    no local evidence is left alone, so this never invents pads off the chip or
    in a genuine gap.
    """
    from .coordmap import fit_grid

    if len(pads) < 4:
        return []
    # Fit on WHOLE pads only: a clipped pad's centroid is the centroid of its
    # visible fragment, which is displaced toward the frame edge by up to half a
    # pad and would drag the lattice with it. Fall back to everything if there
    # are too few whole pads to fit (e.g. a frame that is all edge pads).
    whole = [p for p in pads if not p.clipped]
    fit_on = whole if len(whole) >= 4 else pads
    grid = fit_grid(np.array([p.center for p in fit_on], float))
    if grid is None:
        return []

    ws = np.array([p.bbox[2] for p in fit_on], float)
    hs = np.array([p.bbox[3] for p in fit_on], float)
    w_typ, h_typ = float(np.median(ws)), float(np.median(hs))
    if w_typ < 2 or h_typ < 2:
        return []
    half = 0.35 * min(w_typ, h_typ)                   # sample well inside the pad
    pitch = 0.5 * (float(np.hypot(*grid.a)) + float(np.hypot(*grid.b)))
    ring = 0.5 * pitch                                # ...against its own surroundings

    # Calibrate "how bright is a pad, locally" on the pads we are sure about.
    ref = [c for c in (_local_contrast(img_d, p.center[0], p.center[1], half, ring)
                       for p in fit_on) if c is not None]
    if not ref:
        return []
    ref_c = float(np.median(ref))
    if ref_c <= 0:                                    # pads darker than substrate:
        return []                                     # not this detector's job
    need = min_frac * ref_c

    # Occupancy is judged over EVERY pad, not just the fitted subset -- otherwise
    # a clipped pad's node looks free and gets a predicted duplicate on top of it.
    # A clipped centroid is displaced by less than half a pitch, so it still
    # rounds to its own node.
    taken = set()
    for p in pads:
        try:
            taken.add(grid.index_of(p.center))
        except Exception:                             # singular basis: skip
            pass

    # Search every node the lattice puts ON THE FRAME, not just the index span of
    # the pads that were found: a pad missed in a corner is exactly the case worth
    # recovering, and it lies outside the found pads' own span. The frame bounds
    # the search, so this extrapolates across the image but never beyond it.
    rows, cols = img_d.shape
    corners = [(0, 0), (cols - 1, 0), (0, rows - 1), (cols - 1, rows - 1)]
    try:
        ij = np.array([grid.index_of(c) for c in corners], int)
    except Exception:
        return []
    c_lo, r_lo = ij.min(axis=0)
    c_hi, r_hi = ij.max(axis=0)
    if (c_hi - c_lo + 1) * (r_hi - r_lo + 1) > 4096:   # degenerate basis -> bail
        return []

    out = []
    for col in range(int(c_lo), int(c_hi) + 1):
        for row in range(int(r_lo), int(r_hi) + 1):
            if (col, row) in taken:
                continue
            xy = grid.pixel_of(col, row)
            c = _local_contrast(img_d, xy[0], xy[1], half, ring)
            if c is None or c < need:
                continue                              # no evidence -> a real gap
            out.append(Pad(center=np.asarray(xy, float),
                           bbox=np.array([xy[0] - w_typ / 2.0, xy[1] - h_typ / 2.0,
                                          w_typ, h_typ], float),
                           area=float(w_typ * h_typ),
                           corners=_bbox_corners(xy[0] - w_typ / 2.0,
                                                 xy[1] - h_typ / 2.0, w_typ, h_typ),
                           angle=float(np.degrees(np.arctan2(grid.a[1], grid.a[0]))),
                           source="grid",
                           score=float(min(1.0, c / ref_c))))
    return out


# ------------------------------------------------------------ public entry

def detect_contact_pads(img_d, bright_thresh: float = 0.70,
                        min_area_frac: float = 0.004, *,
                        predict_grid: bool = True):
    """Return a list of :class:`Pad`.

    Positional parameters mirror ``detectContactPads(img_d, brightThresh,
    minAreaFrac)``: pads must cover at least ``min_area_frac`` of the image and
    ``bright_thresh`` is the global brightness cut (now one member of an
    ensemble rather than the whole detector -- see the module docstring).

    ``predict_grid`` (default on) recovers pads the thresholds missed by fitting
    the pad lattice; set it False for a purely measured result. Detection falls
    back to the original global-threshold path automatically if cv2 is missing
    or errors.
    """
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    min_area = min_area_frac * rows * cols
    max_area = 0.5 * rows * cols          # a "pad" bigger than half the frame is
    #                                       flooding, not a pad
    pads = []
    if _cv2 is not None:
        try:
            pads = _detect_cv2(img_d, bright_thresh, min_area, max_area)
        except Exception:
            pads = []                     # -> reference path below
    if not pads:
        pads = _detect_threshold(img_d, bright_thresh, min_area)

    if predict_grid and len(pads) >= 4:
        try:
            pads = pads + _predict_from_grid(img_d, pads)
        except Exception:
            pass                          # recovery is a bonus, never a failure
    return pads
