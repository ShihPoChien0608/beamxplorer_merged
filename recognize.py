"""General triangle-recognition entry point.

A single, reusable file that can **load any example/sample image and recognize the
triangular flakes in it**. The core is :func:`load_image`, which turns almost any
reference (a path, a folder, an index into the sample database, a file dialog, or
nothing → the bundled default) into a grayscale numpy array ready for detection —
transparently handling the very large mapping images.

Why loading is non-trivial here
-------------------------------
The mapping images under ``samples/data base/`` are huge (e.g. 11377x11377 ≈ 129
megapixels). Two problems follow:

* PIL refuses images that big by default (decompression-bomb guard) — lifted here.
* The batch detector builds several full-frame masks + a watershed distance
  transform, which peaks at multiple GB and runs out of memory at native size.
  The flakes are small (~30-80 px), so downscaling the whole image shrinks them
  below the detector's ``min_area``.

So :func:`load_image` runs at **native resolution on a center crop** by default
(keeps flakes full-size, memory bounded). You can override with an explicit
``crop`` / ``center``, ask for a ``downscale`` instead, or force ``full=True``.

CLI
---
    python recognize.py --gui                 # file dialog -> click flakes to fit triangles
    python recognize.py --gui --index 4       # open a specific image in the GUI
    python recognize.py                       # batch: default sample, auto-cropped, V2
    python recognize.py --list                # list images in the sample database
    python recognize.py --index 3             # recognize the 4th database image
    python recognize.py --image path/to.bmp   # any image
    python recognize.py --ask                 # pick via a file dialog
    python recognize.py --crop 3000 --center 6000 5500
    python recognize.py --downscale 4         # shrink whole image 4x instead of cropping
    python recognize.py --full                # whole image (RAM-heavy)
    python recognize.py --method v1           # V1 detector (default: v2)

Importable
----------
    from recognize import load_image, recognize
    arr, info = load_image(0, crop=2000)      # 0 = first database image
    result = recognize(arr)                   # DetectResult with .count, .vertices, ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from beamxplorer import electrodes as ad

# Mapping images are far larger than PIL's default decompression-bomb guard.
Image.MAX_IMAGE_PIXELS = None

HERE = Path(__file__).resolve().parent
SAMPLES_DIR = HERE / "samples"
IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif")

# Above this pixel count, loading without an explicit crop/downscale/full auto-
# crops to AUTO_CROP_PX (native res) so detection does not exhaust memory.
AUTO_CROP_THRESHOLD = 30_000_000
AUTO_CROP_PX = 2000


# ----------------------------------------------- low-memory region sources
#
# The GUI never hands the whole image to matplotlib (AGG can't render arrays
# wider than 2**23 px and a full 129 MP frame wastes memory); instead it reads
# only the visible region per zoom level. These "sources" expose a uniform
# ``region(x0, x1, y0, y1, step)`` over different backends. For a raw BMP the
# memmap source reads sub-regions straight off disk (the OS pages in just the
# touched rows), so a crop costs ~its own size in RAM no matter how big the file
# is — the memory-bounded, no-resolution-loss path the research recommends for
# flat BMPs (pyvips/OpenSlide/large_image need a tiled pyramid first; Pillow's
# crop is eager). Anything the memmap can't map falls back to a full decode.

class _ArraySource:
    """Region reader backed by an in-memory 2-D uint8 array."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)
        self.shape = self.arr.shape[:2]

    def region(self, x0, x1, y0, y1, step=1):
        return self.arr[y0:y1:step, x0:x1:step]

    def full(self):
        return self.arr


class _BmpMemmapSource:
    """Region reader for an uncompressed 8-bit BMP via ``numpy.memmap``.

    Honors the BMP pixel-data offset, 4-byte row padding, bottom-up row order,
    and the (grayscale) palette, which is applied as a lookup table. Sets
    ``supported=False`` for anything it can't map (compressed, non-8-bit, OS/2
    header) so callers fall back to a full decode.
    """

    def __init__(self, path):
        import struct
        self.supported = False
        with open(path, "rb") as f:
            if f.read(2) != b"BM":
                return
            f.seek(10); (data_off,) = struct.unpack("<I", f.read(4))
            f.seek(14); (dib,) = struct.unpack("<I", f.read(4))
            if dib < 40:                       # OS/2 BITMAPCOREHEADER, unsupported
                return
            f.seek(18); width, height = struct.unpack("<ii", f.read(8))
            f.seek(28); (bpp,) = struct.unpack("<H", f.read(2))
            (compression,) = struct.unpack("<I", f.read(4))
            if bpp != 8 or compression != 0:   # only flat 8-bit BI_RGB
                return
            n_pal = (data_off - 14 - dib) // 4
            if n_pal <= 0:
                n_pal = 256
            f.seek(14 + dib)
            pal = np.frombuffer(f.read(n_pal * 4), np.uint8)
        pal = pal.reshape(-1, 4)[:, :3].astype(np.float64)        # B, G, R
        lum = np.clip(np.round(0.114 * pal[:, 0] + 0.587 * pal[:, 1]
                               + 0.299 * pal[:, 2]), 0, 255).astype(np.uint8)
        if lum.size < 256:                     # pad with identity just in case
            lum = np.concatenate([lum, np.arange(lum.size, 256, dtype=np.uint8)])
        self._lum = lum
        self._bottom_up = height > 0
        h = abs(height)
        stride = ((width * bpp + 31) // 32) * 4
        self._mm = np.memmap(path, dtype=np.uint8, mode="r",
                             offset=data_off, shape=(h, stride))
        self._w = width
        self.shape = (h, width)
        self.supported = True

    def _rows(self):
        rows = self._mm[:, :self._w]
        return rows[::-1] if self._bottom_up else rows

    def region(self, x0, x1, y0, y1, step=1):
        x0 = max(0, x0); x1 = min(self.shape[1], x1)
        y0 = max(0, y0); y1 = min(self.shape[0], y1)
        sub = self._rows()[y0:y1:step, x0:x1:step]
        return self._lum[sub]                  # LUT -> grayscale uint8 (copies region)

    def full(self):
        return self._lum[self._rows()]


def open_source(path):
    """Best region reader for ``path``: a disk-backed BMP memmap when possible,
    else a full in-memory decode (resolution preserved, bounded by RAM)."""
    if Path(path).suffix.lower() == ".bmp":
        try:
            s = _BmpMemmapSource(path)
            if s.supported:
                return s
        except Exception:
            pass
    im = Image.open(str(path)).convert("L")
    return _ArraySource(np.asarray(im))


# --------------------------------------------------------------- discovery

def list_samples(root: Path = SAMPLES_DIR):
    """Return source images under ``root`` (recursively), excluding the
    ``*_detected*`` overlays this tool writes. Sorted for stable indexing."""
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        if (p.is_file() and p.suffix.lower() in IMAGE_EXTS
                and "_detected" not in p.stem):
            out.append(p)
    return out


def _ask_for_image() -> Optional[Path]:
    chosen = ad.ask_for_image()       # tkinter file dialog (or None)
    return Path(chosen) if chosen else None


def resolve_source(source=None, *, index=None, ask=False) -> Optional[Path]:
    """Decide which file to load.

    Priority: explicit ``index`` into the sample database → explicit ``source``
    (file, or folder → largest image inside) → file dialog if ``ask`` → first
    database image → the bundled default chip.
    """
    if index is not None:
        samples = list_samples()
        if not samples:
            return None
        if not (0 <= index < len(samples)):
            raise IndexError(f"--index {index} out of range (0..{len(samples) - 1})")
        return samples[index]

    if source:
        p = Path(source)
        if p.is_dir():
            imgs = [q for q in sorted(p.rglob("*"))
                    if q.suffix.lower() in IMAGE_EXTS and "_detected" not in q.stem]
            if not imgs:
                return None
            return max(imgs, key=lambda q: q.stat().st_size)   # largest = best bet
        return p

    if ask:
        chosen = _ask_for_image()
        if chosen:
            return chosen

    samples = list_samples()
    if samples:
        return samples[0]

    d = ad.default_image()
    return Path(d) if d else None


# ------------------------------------------------------------------- load

def load_image(source=None, *, index=None, ask=False, crop: int = 0,
               center: Optional[Tuple[int, int]] = None, downscale: float = 0,
               full: bool = False) -> Tuple[np.ndarray, dict]:
    """Load a grayscale image as a uint8 array, ready for triangle recognition.

    Parameters
    ----------
    source   : path to an image, path to a folder (largest image inside), or None.
    index    : index into :func:`list_samples` (overrides ``source``).
    ask      : open a file dialog if nothing else resolves.
    crop     : native-resolution square crop side in px (0 = decide automatically).
    center   : (x, y) crop center in source pixels (default: image center).
    downscale: factor > 1 to shrink the whole image instead of cropping.
    full     : load the whole image at native size (overrides crop/downscale).

    Returns ``(arr_uint8, info)`` where ``info`` records the source path and what
    region/scale was actually loaded.
    """
    path = resolve_source(source, index=index, ask=ask)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Could not resolve an image to load (got {path!r}).")

    im = Image.open(str(path)).convert("L")
    W, H = im.size
    npix = W * H
    info = {"path": path, "source_size": (W, H), "mode": "full"}

    if full:
        arr = np.asarray(im)
        info["mode"] = "full"
        return arr, info

    if downscale and downscale > 1:
        new = (max(1, int(round(W / downscale))), max(1, int(round(H / downscale))))
        im = im.resize(new, Image.BILINEAR)
        info.update(mode="downscale", downscale=float(downscale), loaded_size=im.size)
        return np.asarray(im), info

    # Decide on a crop. Explicit crop wins; otherwise auto-crop only if huge.
    if crop <= 0:
        if npix > AUTO_CROP_THRESHOLD:
            crop = AUTO_CROP_PX
            info["auto_cropped"] = True
        else:
            arr = np.asarray(im)
            info.update(mode="full", loaded_size=(W, H))
            return arr, info

    if crop >= W and crop >= H:
        arr = np.asarray(im)
        info.update(mode="full", loaded_size=(W, H))
        return arr, info

    cx, cy = center if center else (W // 2, H // 2)
    half = crop // 2
    box = (max(0, cx - half), max(0, cy - half),
           min(W, cx + half), min(H, cy + half))
    region = im.crop(box)
    info.update(mode="crop", crop_box=box, loaded_size=region.size)
    return np.asarray(region), info


# ---------------------------------------------------------------- recognize

def recognize(arr, *, method: str = "v2", visualize: bool = False, out_path=None,
              dl_backend=None, drop_contamination=False):
    """Run flake recognition on a loaded array. Returns a ``DetectResult``
    (fields: ``count``, ``vertices`` [N,3,2], ``centroids`` [N,2], ``areas`` [N]).

    ``method`` is ``'v1'``/``'v2'`` (classical triangle detectors) or ``'dl'``
    (deep-learning / prompt segmenter: seeds from the classical candidates, then
    refines each with the segmenter and — when ``drop_contamination`` — discards
    irregular resist remnant). ``dl_backend`` optionally forces a DL backend."""
    if method == "dl":
        from beamxplorer.electrodes import recognizer as _rec
        segs = _rec.detect_flakes(arr, method="dl", backend=dl_backend,
                                  drop_contamination=drop_contamination)
        verts = [s.triangle for s in segs if s.triangle is not None]
        if verts:
            V = np.stack(verts, 0)
            cents = V.mean(1)
            areas = np.array([_tri_area(v) for v in V], float)
            r = ad.DetectResult(count=len(verts), vertices=V, centroids=cents, areas=areas)
        else:
            r = ad.DetectResult(0, np.zeros((0, 3, 2)), np.zeros((0, 2)), np.zeros((0,)))
        if visualize and out_path is not None:
            from beamxplorer.electrodes._overlay import render_triangles_overlay, save_rgb
            from beamxplorer.electrodes import _imageops as _io
            u8, _ = _io.read_gray(arr)
            save_rgb(render_triangles_overlay(u8, list(r.vertices)), out_path)
            print(f"Annotated image saved: {out_path}")     # ASCII-safe
        return r
    detect = (ad.detect_material_triangles_v2 if method == "v2"
              else ad.detect_material_triangles)
    return detect(arr, visualize=visualize, out_path=out_path)


# --------------------------------------------------------------- GUI picker

def _tri_area(v) -> float:
    x = v[:, 0]; y = v[:, 1]
    return 0.5 * abs(x[0] * (y[1] - y[2]) + x[1] * (y[2] - y[0]) + x[2] * (y[0] - y[1]))


def _tri_metrics(v):
    """Return ``(centroid[x,y], mean_side_px, [side01, side12, side20])``."""
    v = np.asarray(v, float)
    c = v.mean(0)
    sides = [float(np.hypot(*(v[i] - v[(i + 1) % 3]))) for i in range(3)]
    return c, float(np.mean(sides)), sides


def _point_in_triangle(p, v) -> bool:
    """True if point ``p=(x,y)`` lies inside triangle ``v`` (3x2). Sign test."""
    (x, y) = p
    (x1, y1), (x2, y2), (x3, y3) = np.asarray(v, float)
    d1 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d2 = (x - x3) * (y2 - y3) - (x2 - x3) * (y - y3)
    d3 = (x - x1) * (y3 - y1) - (x3 - x1) * (y - y1)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


# Electrode pattern types offered in the GUI toolbar selector.
ELECTRODE_PATTERNS = {
    "2-term FET (parallel)": "fet2",       # parallel pair, contacts exceed the flake (default)
    "N-term parallel FET": "fetn",         # N parallel contacts along one edge (n_terminals)
    "3-term FET (1⊥2)": "fet3",            # 2 parallel + 1 perpendicular (autodraw)
    "Hall bar (transverse)": "hall",       # 1 longitudinal + 2 transverse pairs (6)
    "Hall bar + etch": "hallbar",          # etched channel (L/W>=3) + current + Hall arms
}


def detect_pads_in_region(source, x0, x1, y0, y1, *, pad_thresh=0.85,
                          pad_min_area_frac=0.004):
    """All bright square contact pads in an absolute-coord box -> list of autodraw
    ``Pad`` (absolute coords), dropping pads clipped by the box edge. Detect-once
    helper (A1): the GUI / a batch run can detect pads for a whole region and reuse
    them for every flake, instead of re-detecting per flake.

    The min area is kept ABSOLUTE (referenced to a ~1400px window) -- ``detect_contact
    _pads`` uses ``min_area_frac*box_area``, which BALLOONS on a large box and wrongly
    drops real pads; the absolute floor makes the same physical pad detect at any box
    size. (Pads may be shared between flakes; the parallel rule is enforced later.)"""
    from beamxplorer.electrodes import detect_contact_pads
    from beamxplorer.electrodes.pads import Pad
    H, W = source.shape
    x0 = max(0, int(x0)); x1 = min(W, int(x1))
    y0 = max(0, int(y0)); y1 = min(H, int(y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = source.region(x0, x1, y0, y1, 1).astype(np.float64) / 255.0
    ch, cw = crop.shape
    abs_frac = pad_min_area_frac * 1_960_000.0 / max(1.0, cw * ch)
    pads = []
    for p in detect_contact_pads(crop, pad_thresh, abs_frac):
        bx, by, bw, bh = p.bbox
        if bx <= 2 or by <= 2 or bx + bw >= cw - 2 or by + bh >= ch - 2:
            continue                                   # clipped by box edge
        pads.append(Pad(center=p.center + [x0, y0],
                        bbox=np.array([bx + x0, by + y0, bw, bh]), area=p.area,
                        corners=p.corners + [x0, y0],
                        angle=p.angle, source=p.source, score=p.score,
                        clipped=p.clipped))
    return pads


def _detect_pads_near(source, cen, side, *, pad_thresh, pad_min_area_frac, win):
    """Pads within a square ``win`` window centred on a flake (thin wrapper around
    :func:`detect_pads_in_region`)."""
    return detect_pads_in_region(source, cen[0] - win, cen[0] + win,
                                 cen[1] - win, cen[1] + win,
                                 pad_thresh=pad_thresh, pad_min_area_frac=pad_min_area_frac)


def _pad_center(bbox):
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def _count_shared(centers, dev_centers, tol):
    """How many of ``centers`` coincide (within ``tol``) with a pad in one other
    device's ``dev_centers`` (i.e. how many pads the two devices share)."""
    return sum(1 for c in centers
               if any(np.hypot(c[0] - d[0], c[1] - d[1]) < tol for d in dev_centers))


def _bridge_components(source, tri_v, leads, *, min_area=24, grow=2):
    """Stray 2D-material components (NOT the recognized flake) that form a conductive
    bridge between two leads — an accidental PARALLEL CONNECTION through material — as a
    list of **etch polygons** (full-image ``[col,row]``), each grown by ``grow`` px so an
    etch fully clears the shorting material. Empty list = no bridge.

    Material is recognized by greyscale: the flake (triangle) is darker than the lighter
    substrate around it, so anything darker than the midpoint of those two levels is
    'material'. The connected component(s) containing the triangle are the device's own
    channel and are excluded; any OTHER material component (>= ``min_area`` px) touching
    two leads bridges them. Returning the component outline lets the caller EMIT an etch
    mask that removes the short instead of rejecting the route."""
    try:
        from scipy import ndimage as ndi
        from skimage.draw import polygon as sk_poly
        from skimage import measure
    except Exception:
        return []
    polys = [np.asarray(l, float) for l in leads if l is not None and len(l) >= 3]
    if len(polys) < 2:
        return []
    tri = np.asarray(tri_v, float)
    pts = np.vstack([tri] + polys)
    H, W = source.shape
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 2); x1 = min(W, int(np.ceil(pts[:, 0].max())) + 2)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 2); y1 = min(H, int(np.ceil(pts[:, 1].max())) + 2)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = source.region(x0, x1, y0, y1, 1).astype(np.float64)
    h, w = crop.shape

    def mask_of(poly):
        rr, cc = sk_poly(poly[:, 1] - y0, poly[:, 0] - x0, shape=(h, w))
        m = np.zeros((h, w), bool); m[rr, cc] = True
        return m

    tri_mask = mask_of(tri)
    if tri_mask.sum() < 5:
        return []
    mat_level = float(np.median(crop[tri_mask]))
    sub_level = float(np.median(crop[~tri_mask]))
    if sub_level - mat_level < 6:                   # too little contrast to judge
        return []
    material = crop <= 0.5 * (mat_level + sub_level)  # darker than midpoint = material
    lab, n = ndi.label(material)
    if n == 0:
        return []
    tri_lbls = {int(x) for x in np.unique(lab[tri_mask])} - {0}   # device's own material
    lead_lbls = []
    for p in polys:
        lm = ndi.binary_dilation(mask_of(p), iterations=1)
        lead_lbls.append(({int(x) for x in np.unique(lab[lm])} - {0}) - tri_lbls)
    bridging = set()
    for i in range(len(lead_lbls)):
        for j in range(i + 1, len(lead_lbls)):
            for c in lead_lbls[i] & lead_lbls[j]:    # a non-flake component on both leads
                if int((lab == c).sum()) >= min_area:
                    bridging.add(int(c))
    out = []
    for c in sorted(bridging):
        m = (lab == c)
        if grow > 0:
            m = ndi.binary_dilation(m, iterations=int(grow))
        cs = measure.find_contours(m.astype(np.float64), 0.5)
        if cs:
            cnt = max(cs, key=len)                    # (row, col) sub-pixel outline
            poly = np.column_stack([cnt[::2, 1] + x0, cnt[::2, 0] + y0])  # -> [col,row]
        else:
            ys, xs = np.where(m)                      # fallback: component bbox
            poly = np.array([[xs.min() + x0, ys.min() + y0], [xs.max() + x0, ys.min() + y0],
                             [xs.max() + x0, ys.max() + y0], [xs.min() + x0, ys.max() + y0]],
                            float)
        if len(poly) >= 3:
            out.append(poly)
    return out


def _material_bridges(source, tri_v, leads, *, min_area=24):
    """True if stray 2D-material bridges two leads (accidental parallel connection).
    Thin bool wrapper over :func:`_bridge_components` (which also returns the etch
    outlines for the mitigation path)."""
    return bool(_bridge_components(source, tri_v, leads, min_area=min_area))


def _triangle_edges(v):
    """Per-edge geometry: ``mid``, outward unit ``normal``, unit ``dir`` (v1→v2),
    ``length``, ``v1``, ``v2`` — same convention as ``autodraw.assign``."""
    v = np.asarray(v, float); cen = v.mean(0); E = []
    for i in range(3):
        p1 = v[i]; p2 = v[(i + 1) % 3]; d = p2 - p1; L = float(np.hypot(*d))
        dirv = d / L
        n = np.array([-d[1], d[0]], float); n /= np.hypot(*n)
        mid = (p1 + p2) / 2.0
        if np.dot(n, mid - cen) < 0:
            n = -n
        E.append({"mid": mid, "normal": n, "dir": dirv, "length": L, "v1": p1, "v2": p2})
    return E


def _inflate(bbox, oh):
    """Grow a ``[x,y,w,h]`` bbox by ``oh`` px on every side."""
    x, y, w, h = bbox
    return (x - oh, y - oh, w + 2 * oh, h + 2 * oh)


def _rect_poly(bbox):
    x, y, w, h = bbox
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def _rotate(vec, deg):
    """Rotate 2D ``vec`` by ``deg`` degrees. Image coords are [col,row] (y down), so a
    positive angle rotates toward +y (clockwise on screen). Used to tilt the parallel
    contacts/leads off the edge normal (task #4, crystallographic / obstacle alignment)."""
    if not deg:
        return np.asarray(vec, float)
    r = np.radians(float(deg)); c, s = np.cos(r), np.sin(r)
    x, y = float(vec[0]), float(vec[1])
    return np.array([c * x - s * y, s * x + c * y], float)


def _contacts_cross(v, anchors, par_in, wire_px, span):
    """Re-check that each contact (from an edge ``anchor`` heading ``par_in`` into the
    flake) still crosses the material and its far end exceeds it after a rotation tilt.
    True iff a small inward step from every anchor lands inside triangle ``v`` (the
    contact enters material) and the flake's extent along ``par_in`` (``span``) is
    positive (so ``stub = span + margin`` exceeds the flake). With ``rot_deg == 0`` the
    step follows the inward normal, so an interior-edge anchor is always inside -> the
    default (untilted) path is never rejected."""
    if span <= 0:
        return False
    step = max(2.0, 0.5 * float(wire_px))
    pin = np.asarray(par_in, float)
    return all(_point_in_triangle(np.asarray(a, float) + step * pin, v) for a in anchors)


def _parallel_required_width(n, wire_px, gap_px):
    """Total lateral width the N parallel electrodes require = the sum of all line
    widths and the spacings between them = ``N*W + (N-1)*G`` (pitch is ``W+G``). Used to
    report the array footprint and to size the etch keep-clear corridor."""
    n = max(1, int(round(n)))
    return n * float(wire_px) + (n - 1) * float(gap_px)


# Corridor (multi-waypoint) pad-detours in _route_n. On by default; the A/B measurement
# harness flips this off to compare against the pre-corridor router. No production effect.
_ROUTE_N_CORRIDORS = True

# Lift-off gap floor (um): the router never relaxes lead-to-lead clearance below this, so a
# crowded layout FAILS rather than routing two leads closer than the process can lift off (the
# "leads too close" case). Feed the measured process window here after the reliability study.
_LIFTOFF_GAP_UM = 0.6


def _direct_landing(anchor, out_dir, pad, wire_w, wide_w):
    """The (p_out, land) pair ``_direct_route`` builds its polyline between: a short outward
    stub end ``p_out`` and the pad's perpendicular landing ``land``. Exposed so callers can
    compose explicit corridor waypoints that stay consistent with the route ``_direct_route``
    will actually draw."""
    from beamxplorer.electrodes.geometry import pad_perp_entry
    anchor = np.asarray(anchor, float); out_dir = np.asarray(out_dir, float)
    land, _ = pad_perp_entry(pad, anchor, wide_w)
    L = float(np.hypot(*(land - anchor)))
    if L < 1e-6:
        return anchor.copy(), land
    stub = min(2.0 * wire_w, 0.25 * L)
    return anchor + stub * out_dir, land


def _direct_route(anchor, out_dir, pad, wire_w, wide_w, bow=None, waypoints=None):
    """A minimal 'diverging ray' lead: a short outward stub then a straight run to the
    pad's perpendicular landing point, widening wire_w -> wide_w. Unlike
    ``build_pad_route`` (straight-out ``8*wire`` then chamfer, which forces many leads
    parallel and BUNCHES a fan of contacts from a tiny flake into mutual overlap), the
    ray heads for its pad immediately, so N leads diverge instead of colliding.

    ``bow=(lateral_unit, offset[, frac])`` pushes a SINGLE waypoint on the run sideways by
    ``offset`` along ``lateral_unit`` (a triangular dogleg through the free channel space) so
    a lead can (a) separate from a bunched neighbour or (b) step AROUND another terminal's
    big pad. ``frac`` (default 0.5) is where along the run the waypoint sits.

    ``waypoints`` = an explicit list of intermediate points (between ``p_out`` and ``land``)
    for a **multi-segment corridor route** -- e.g. two waypoints that push a whole PORTION of
    the run sideways (a flat-topped detour that runs ALONG a free channel between big pads),
    which a single triangular ``bow`` can't do because its apex still clips a wide pad. When
    given, widths ramp wire_w -> wide_w by cumulative arc length (matching ``_taper_route``,
    so the collision-checked polygon encloses the final tapered lead). Overrides ``bow``.
    Returns an ``autodraw.route.Route`` (``polygon`` None if degenerate)."""
    from beamxplorer.electrodes.route import Route
    from beamxplorer.electrodes.geometry import pad_perp_entry, offset_polyline
    anchor = np.asarray(anchor, float); out_dir = np.asarray(out_dir, float)
    land, _ = pad_perp_entry(pad, anchor, wide_w)
    L = float(np.hypot(*(land - anchor)))
    if L < 1e-6:
        return Route(polyline=np.array([anchor, land]), widths=np.array([wire_w, wire_w]),
                     polygon=None, length=0.0)
    stub = min(2.0 * wire_w, 0.25 * L)                 # leave the edge cleanly, then angle
    p_out = anchor + stub * out_dir
    if waypoints:
        wp = [np.asarray(w, float) for w in waypoints]
        pl = np.vstack([anchor, p_out] + wp + [land])
        seg = np.hypot(*np.diff(pl, axis=0).T)         # ramp width by arc length so the
        s = np.concatenate([[0.0], np.cumsum(seg)])    # checked poly matches the final taper
        tt = s / s[-1] if s[-1] > 0 else np.zeros(len(s))
        widths = wire_w + tt * (wide_w - wire_w)
    elif bow is not None and abs(bow[1]) > 1e-6:
        lat = np.asarray(bow[0], float)
        frac = float(bow[2]) if len(bow) > 2 else 0.5
        mid = p_out + frac * (land - p_out) + float(bow[1]) * lat
        pl = np.vstack([anchor, p_out, mid, land])
        widths = np.array([wire_w, wire_w, 0.5 * (wire_w + wide_w), wide_w])
    else:
        pl = np.vstack([anchor, p_out, land])
        widths = np.array([wire_w, wire_w, wide_w])
    poly = offset_polyline(pl, widths)
    length = float(np.sum(np.hypot(*np.diff(pl, axis=0).T)))
    return Route(polyline=pl, widths=widths, polygon=poly, length=length)


def _route_n(specs, wire_w, wide_mult=3.0, max_bend=45, clearance=None, extra=None,
             obstacles=None, deadline=None, direct=False, force=False, min_clearance=None):
    """Collision-aware router for N leads. It tries to KEEP the target lead width
    (``wide_mult``×wire) by **detouring** (extra turns / tilt) rather than shrinking
    it, only narrowing as a last resort — checked at the wide width so widening can't
    bring two lines (or a line and a pad / another flake's electrode) within
    ``clearance``. Returns ``(routes, wide_half, msg)``: ``wide_half`` is the
    half-width actually achieved (so the gradual taper ramps exactly to it); ``msg``
    empty on success.

    ``direct=True`` (used by fetN) also offers a **direct diverging-ray** plan per width
    tier via ``_direct_route`` — essential when many parallel contacts on a tiny flake
    fan out to widely-spread pads, where the straight-out+chamfer builder always
    self-collides. Chamfer plans are still tried, so nothing regresses for fet2/3/hall."""
    import copy
    import time
    from beamxplorer.electrodes.route import build_pad_route, _base_cfg
    from beamxplorer.electrodes.geometry import polygons_overlap
    n = len(specs)
    if clearance is None:
        clearance = wire_w
    base = _base_cfg(wire_w)
    target = max(wire_w, wide_mult * wire_w)

    _glob_obs = [o for o in (obstacles or []) if o is not None]   # fixed obstacles (filter once)

    _straight_cache = {}
    def _straight(i, ww):
        """The plain straight ``_direct_route`` (no bow/waypoints) for lead ``i`` at width ``ww``,
        memoized. It is rebuilt identically by the fan plan, the greedy pad-clearer (both orders)
        and the detour-option sizer, across every width tier -- a pure function of ``(i, ww)`` (all
        of anchor/outDir/pad/wire_w are fixed per lead), so caching within this ``_route_n`` call is
        exact. Callers only READ the returned Route, so sharing one object across plans is safe."""
        r = _straight_cache.get((i, ww))
        if r is None:
            r = _direct_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"], wire_w, ww)
            _straight_cache[(i, ww)] = r
        return r

    def group_ok(routes):
        grp = [[routes[i].polygon] + (list(extra[i]) if extra else []) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                for a in grp[i]:
                    for b in grp[j]:
                        if polygons_overlap(a, b, clearance):
                            return False
        for i in range(n):                         # avoid other flakes' electrodes / pads
            for a in grp[i]:
                for ob in _glob_obs:
                    if polygons_overlap(a, ob, clearance):
                        return False
        return True

    def evaluate(cfgs):
        routes = []; total = 0.0
        for i in range(n):
            ci = cfgs[i]
            if ci.get("direct"):
                if ci.get("bow") is None and ci.get("waypoints") is None:
                    r = _straight(i, ci["wideW"])       # cached: the plain straight ray
                else:
                    r = _direct_route(specs[i]["anchor"], specs[i]["outDir"],
                                      specs[i]["pad"], wire_w, ci["wideW"], bow=ci.get("bow"),
                                      waypoints=ci.get("waypoints"))
            else:
                r = build_pad_route(specs[i]["anchor"], specs[i]["outDir"],
                                    specs[i]["pad"], wire_w, max_bend, ci)
            if r.polygon is None:
                return None
            routes.append(r); total += r.length
        if not group_ok(routes):
            return None
        return routes, total

    def _obstacles_for(i):
        """Pads/electrodes lead i must clear: the GLOBAL obstacles + every OTHER lead's own
        grouped extras (its target pad). Its own extras are allowed (it terminates there)."""
        obs = [o for o in (obstacles or []) if o is not None]
        if extra:
            for j in range(n):
                if j != i:
                    obs += [p for p in extra[j] if p is not None]
        return obs

    def _lead_detour_options(i, ww):
        """Ordered candidate CORRIDOR waypoint-pairs for lead i -- a flat-topped detour that
        sidesteps into a free channel, runs parallel, then turns in to the pad. A single-apex
        bow can't skirt a wide ~300px pad, and (crucially) the sidestep is often needed EARLY
        (near the flake), NOT bracketed around the obstacle -- so we try several f-windows
        [f1,f2] x a FINE SIGNED offset sweep (steps ~0.13*pad, both sides, smallest first) so
        one lands in a narrow inter-pad channel. Ordered cheapest (smallest detour) first."""
        p_out, land = _direct_landing(specs[i]["anchor"], specs[i]["outDir"],
                                      specs[i]["pad"], wire_w, ww)
        run = land - p_out; Lrun = float(np.hypot(*run))
        if Lrun < 1e-6:
            return []
        diru = run / Lrun; lat = np.array([-diru[1], diru[0]], float)
        straight_poly = _straight(i, ww).polygon                # cached straight ray, reused below
        hits = [o for o in _obstacles_for(i)                    # size the sweep to the pads in
                if polygons_overlap(straight_poly, o, clearance)]
        scale = float(max((np.ptp(np.asarray(o, float), axis=0).max() for o in hits), default=ww))
        base_off = clearance + ww + 2.0
        step = max(6.0, 0.13 * scale); smax = base_off + 2.5 * scale
        mags = np.arange(step, smax, step)
        offs = [0.0]
        for m in mags:                                          # both sides, smallest first
            offs += [-float(m), float(m)]
        windows = [(0.0, 0.6), (0.0, 0.8), (0.12, 0.9), (0.0, 1.0), (0.25, 1.0)]
        opts = []
        for s in offs:
            for (f1, f2) in windows:
                opts.append([p_out + f1 * run + s * lat, p_out + f2 * run + s * lat])
        return opts

    def _greedy_clear(ww, order):
        """Resolve pad crossings one lead at a time: each crossing lead detours around the
        non-target pads AND every already-committed lead route (so leads never short each
        other or a pad). Since the leads are largely independent, greedy per-lead assembly
        is far cheaper than a combinatorial plan search and matches what actually clears these
        layouts. Returns a single assembled cfg-plan, or None if some lead can't be cleared."""
        cfg = [{"direct": True, "wideW": ww} for _ in range(n)]
        committed = []
        for i in range(n):
            committed.append(_straight(i, ww).polygon)          # cached straight ray
        for i in order:
            if committed[i] is None:
                return None
            obs = _obstacles_for(i) + [committed[j] for j in range(n)
                                       if j != i and committed[j] is not None]
            if not any(polygons_overlap(committed[i], o, clearance) for o in obs):
                continue                                        # straight route already clear
            fixed = None
            for wp in _lead_detour_options(i, ww):
                rr = _direct_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"],
                                   wire_w, ww, waypoints=wp)
                if rr.polygon is None:
                    continue
                if not any(polygons_overlap(rr.polygon, o, clearance) for o in obs):
                    fixed = (wp, rr.polygon); break           # smallest feasible detour wins
            if fixed is None:
                return None
            cfg[i] = {"direct": True, "wideW": ww, "waypoints": fixed[0]}
            committed[i] = fixed[1]
        return cfg

    def _clearing_plans(ww):
        """Greedy pad-clearing assembled plans (two orders, so a lead blocked in one order can
        be routed first in the other). Each returned plan is already collision-checked lead by
        lead; ``evaluate`` re-verifies it as a whole."""
        plans = []
        for order in (list(range(n)), list(range(n - 1, -1, -1))):
            p = _greedy_clear(ww, order)
            if p is not None:
                plans.append(p)
        return plans

    # Widest first: at each width try straight tapers, then per-lead lateral detours;
    # take the shortest feasible AT that width. Stop at the widest width that works,
    # so a "wide line that detours" wins over a "narrow straight line". The sweep floors
    # at wire_w (frac 0.15/0.0 -> ww == wire_w) so many tightly-packed parallel leads
    # (fetN) can shed width until they fit rather than failing at 3x wire; because we stop
    # at the FIRST (widest) feasible width, the extra narrow levels never regress a set
    # that already routes wide (fet2/fet3/hall keep their wide leads).
    widths = sorted({max(wire_w, f * target) for f in (1.0, 0.8, 0.6, 0.45, 0.3, 0.15, 0.0)},
                    reverse=True)
    def _eval_all(plans, best):
        """Evaluate every plan, keeping the shortest feasible. Returns (best, timed_out)."""
        for cfgs in plans:
            if deadline is not None and time.time() > deadline:   # cooperative timeout
                return best, True
            res = evaluate(cfgs)
            if res is not None and (best is None or res[1] < best[1]):
                best = res
        return best, False

    def _solve():
        """One full width sweep at the CURRENT ``clearance`` (closed over). Returns
        ``("ok", routes, ww)``, ``("timeout", None, None)``, or ``("none", None, None)``."""
        for ww in widths:
            plans = []
            if direct:                                     # fetN: diverging-ray fan (best for
                plans.append([{"direct": True, "wideW": ww}] * n)   # many contacts, tiny flake)
                # Bowed direct plans use the FREE CHANNEL SPACE the straight fan can't:
                # (a) graduated fan-spread -- bow lead k sideways by (k-mid)*s along the shared
                # lateral so bunched parallel leads pull apart; (b) single-lead doglegs to step
                # one lead around another terminal's big pad. Both keep the target pad entry.
                lateral0 = np.array([-specs[0]["outDir"][1], specs[0]["outDir"][0]], float)
                for s in wire_w * np.array([2.0, 4.0, 7.0, 11.0]):
                    plans.append([{"direct": True, "wideW": ww,
                                   "bow": (lateral0, float((k - (n - 1) / 2.0) * s))}
                                  for k in range(n)])
                for i in range(n):                         # dogleg one lead around an obstacle
                    lat = np.array([-specs[i]["outDir"][1], specs[i]["outDir"][0]], float)
                    for sgn in (-1.0, 1.0):
                        for off in wire_w * np.array([4.0, 8.0, 14.0, 22.0]):
                            plan = [{"direct": True, "wideW": ww} for _ in range(n)]
                            plan[i]["bow"] = (lat, float(sgn * off))
                            plans.append(plan)
            for tf in (0.18, 0.35, 0.55, 0.8, 0.95):
                cfg = copy.deepcopy(base); cfg["wideW"] = ww; cfg["taperFr"] = tf
                plans.append([cfg] * n)
            for i in range(n):                         # detour (turn/tilt) one lead
                side = np.asarray(specs[i]["outDir"], float)
                lateral = np.array([-side[1], side[0]])
                for sgn in (-1, 1):
                    for off in wire_w * np.array([2, 4, 6, 8, 12]):
                        plan = [copy.deepcopy(base) for _ in range(n)]
                        for k in range(n):
                            plan[k]["wideW"] = ww; plan[k]["taperFr"] = 0.55
                        plan[i]["detourOff"] = float(off); plan[i]["detourAdv"] = float(off)
                        plan[i]["detourDir"] = sgn * lateral
                        plans.append(plan)
            best, timed_out = _eval_all(plans, None)
            # Corridor detours around big pads are EXPENSIVE (obstacle-scaled, multi-waypoint) and
            # only ever LONGER than a clean straight/bowed lead, so build+evaluate them LAZILY --
            # only when no cheap plan is feasible at this width. Successful devices never pay for
            # them; the "almost there" pad-blocked cases (T1) get the extra bending they need.
            if best is None and not timed_out and direct and _ROUTE_N_CORRIDORS:
                best, timed_out = _eval_all(_clearing_plans(ww), None)
            if best is not None:
                return "ok", best[0], ww
            if timed_out:
                return "timeout", None, None
        return "none", None, None

    # Clearance sweep: keep the LARGEST metal-to-metal gap that still routes. Try the desired
    # (process) gap first; relax toward wire_w only when the layout is too tight, so a device
    # still generates (== the original single-clearance behaviour) rather than failing -- roomy
    # layouts get the full gap, crowded ones degrade gracefully. `clearance`/`deadline` are closed
    # over by the evaluators, so reassigning them here retargets the sweep. Non-final passes get a
    # fraction of the time budget so the reliable relaxed pass always runs.
    orig_deadline = deadline
    # The clearance never relaxes below `floor`: wire_w by default (engine), or the lift-off gap
    # `min_clearance` the GUI passes -- so a crowded layout FAILS rather than routing leads closer
    # than the process can lift off (the "leads too close" case), instead of shrinking to wire_w.
    floor = wire_w if min_clearance is None else max(wire_w, float(min_clearance))
    desired = max(floor, clearance)
    steps = [desired, floor] if desired > floor + 1e-9 else [floor]
    for si, clearance in enumerate(steps):
        last_step = (si == len(steps) - 1)
        deadline = orig_deadline
        if orig_deadline is not None and not last_step:
            now = time.time()
            deadline = now + 0.6 * max(0.0, orig_deadline - now)   # reserve time for the fallback
        status, routes_out, ww = _solve()
        deadline = orig_deadline
        if status == "ok":
            return routes_out, ww, ""
        if status == "timeout" and last_step:
            return None, target, "generation timed out"
        # "none", or a non-final pass timing out -> relax the gap and retry
    if force:                                          # user chose to ignore the restriction:
        routes = []                                    # emit routes anyway, but STILL widen them
        fcfg = copy.deepcopy(base); fcfg["wideW"] = target   # to the target width toward the pad
        for i in range(n):                             # (they MAY overlap -- the user decides)
            if direct:
                r = _direct_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"],
                                  wire_w, target)       # widen wire_w -> target (was flat wire_w)
            else:
                r = build_pad_route(specs[i]["anchor"], specs[i]["outDir"], specs[i]["pad"],
                                    wire_w, max_bend, fcfg)
            if r.polygon is None:
                return None, target, f"cannot build a lead to pad {i} even when forced"
            routes.append(r)
        return routes, target, ""                      # -> _taper_leads ramps to the full width
    return None, target, f"leads would overlap - no room to route {n} without touching"


def _taper_route(route, wire_w, pad_half):
    """Re-offset a routed centreline so the width ramps **gradually** from
    ``wire_w`` at the flake contact to ``pad_half`` at the pad (no abrupt step)."""
    from beamxplorer.electrodes.geometry import offset_polyline
    pl = np.asarray(route.polyline, float)
    if pl.shape[0] < 2:
        return route.polygon
    seg = np.hypot(*np.diff(pl, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = s / s[-1] if s[-1] > 0 else np.zeros(len(s))
    widths = wire_w + t * (pad_half - wire_w)
    poly = offset_polyline(pl, widths)
    return poly if poly is not None else route.polygon


def _taper_leads(routes, wire_w, wide_half):
    """Gradually taper each routed lead from ``wire_w`` at the contact to
    ``wide_half`` at the pad. ``wide_half`` is the width the router already verified
    collision-free, so the (narrower-or-equal) gradual lead is guaranteed to fit."""
    return [_taper_route(r, wire_w, wide_half) for r in routes]


def _assign_star(anchors, outdirs, pads):
    """Assign N contacts radiating from a flake (Hall bar / T) to N distinct surrounding pads
    by **minimum total lead length** (Hungarian / optimal bipartite matching, not the old
    order-dependent greedy). Cost = anchor->pad distance + a growing penalty for pads BEHIND
    the contact (so leads face outward). Two key properties:
      * the min-total-length matching is PROVABLY NON-CROSSING -- if two leads crossed,
        swapping their pads would shorten the total (triangle inequality), so a crossing can
        never be in the optimum; and
      * it is GLOBAL (picks the best N of the M available pads jointly), so it doesn't tangle
        the way the greedy "each contact grabs its own nearest-aligned pad, in order" did
        (~68%% of irregular pad layouts crossed under greedy; 0%% here).
    Returns a list of pad indices (one per contact), or None if fewer than N pads."""
    from scipy.optimize import linear_sum_assignment
    n = len(anchors); m = len(pads)
    if m < n:
        return None
    cost = np.empty((n, m), float)
    for i in range(n):
        a = np.asarray(anchors[i], float); o = np.asarray(outdirs[i], float)
        for j in range(m):
            dd = np.asarray(pads[j].center, float) - a; dist = float(np.hypot(*dd))
            cosang = float(np.dot(dd / dist, o)) if dist > 1e-6 else -1.0
            # forward pads cost their length; behind pads get a heavy, growing penalty so they
            # are only ever used as a last resort (keeps the fan outward-facing).
            cost[i, j] = dist + (0.0 if cosang > 0.1 else 1e7 * (0.1 - cosang))
    ri, ci = linear_sum_assignment(cost)
    asg = [-1] * n
    for i, j in zip(ri, ci):
        asg[i] = int(j)
    return asg


def _route_avoiding_pads(specs, pads, used, pad_rects, wire_w, wide_mult,
                         obstacles, deadline, hard=False, force=False, clearance=None,
                         min_clearance=None):
    """Route N leads so none crosses a pad it isn't connecting to (a short): each lead's own
    (inflated) pad is grouped WITH it, every OTHER detected pad is an obstacle, and
    ``_route_n``'s obstacle-scaled clearing doglegs steer each lead through the free channels
    BETWEEN pads. ``hard=True`` (Hall bar: a pad short is measurement-fatal) fails honestly
    when no pad-clear route exists; ``hard=False`` (the tight 3-terminal T / transverse
    geometries, where 3 close pads may be impossible to fully clear) falls back to
    lead-vs-lead only so a device still generates. ``clearance`` (px) is the min metal-to-metal
    gap kept between leads (and pads/obstacles) -- defaults to the process gap so leads don't
    crowd below the lift-off limit. Returns ``(routes, wide_half, msg)``."""
    extra = [[_rect_poly(pr)] for pr in pad_rects]
    other = [_rect_poly(pads[k].bbox) for k in range(len(pads)) if k not in used]
    routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                      obstacles=(list(obstacles or []) + other), clearance=clearance,
                                      min_clearance=min_clearance,
                                      deadline=deadline, direct=True, force=(force and not hard))
    if msg and (not hard or force):                 # tight fan (or forced) -> grazing beats none
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, force=force,
                                          obstacles=obstacles, deadline=deadline, direct=True,
                                          clearance=clearance, min_clearance=min_clearance)
    return routes, wide_half, msg


def _gen_fet3(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """3-terminal FET: 2 parallel + 1 perpendicular. Same centroid-anchored geometry
    as autodraw's ``build_electrode_set`` (see spec_3_terminal.md) but routed through
    ``_route_n`` so it also avoids ``obstacles`` (other flakes' electrodes) and uses
    the gradual taper / no-short self-check."""
    from beamxplorer.electrodes import assign_electrodes
    from beamxplorer.electrodes.geometry import offset_polyline, line_segment_intersect
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}
    if len(pads) < 3:
        return fail(f"only {len(pads)} pads near the flake (need 3)")
    a = assign_electrodes(v, pads)
    if a is None:
        return fail("could not pair the flake with 3 pads")
    W = max(0.5, wire_px); wire_w = W / 2.0; G = max(1.0, gap_px); sp = W + G
    e = a.edges[a.par_edge]; e3 = a.edges[a.perp_edge]; cen = a.centroid
    par_in = -e.normal; par_out = e.normal
    perp_axis = np.array([-par_in[1], par_in[0]])
    if np.dot(perp_axis, cen - e3.mid) < 0:
        perp_axis = -perp_axis
    lead_out = -perp_axis
    uC = float(np.dot(cen - e.v1, e.dir)); wC = float(np.dot(cen - e.v1, par_in))
    sign_pa = np.sign(np.dot(perp_axis, e.dir)) or 1
    u_near = uC - sign_pa * sp / 2; u_far = uC + sign_pa * sp / 2
    u_tip = uC + sign_pa * (W + G / 2)
    margin = wire_w + G / 2
    if min(u_near, u_far) < margin or max(u_near, u_far) > e.length - margin:
        return fail(f"triangle too narrow on parEdge (len={e.length:.0f}px)")
    stub_par = wC - G / 2
    if stub_par < W:
        return fail("triangle too shallow for the parallel stubs")
    p0 = e.v1 + (wC + sp / 2) * par_in
    x3 = line_segment_intersect(p0, e.dir, e3.v1, e3.v2)
    if x3 is None:
        return fail("perpendicular line misses perpEdge")
    u_land = float(np.dot(x3 - e.v1, e.dir))
    if sign_pa * (u_tip - u_land) <= 0:
        return fail("perpendicular landing on wrong side")
    stub_perp = abs(u_land - u_tip)
    if stub_perp < W:
        return fail("perpendicular stub too short")
    x_near = e.v1 + u_near * e.dir; x_far = e.v1 + u_far * e.dir
    p1, p2 = pads[a.par_pads[0]], pads[a.par_pads[1]]
    pr1 = float(np.dot(np.asarray(p1.center) - e.mid, e.dir))
    pr2 = float(np.dot(np.asarray(p2.center) - e.mid, e.dir))
    if (pr1 > pr2) == (u_near > u_far):
        pad_near, pad_far, i_near, i_far = p1, p2, a.par_pads[0], a.par_pads[1]
    else:
        pad_near, pad_far, i_near, i_far = p2, p1, a.par_pads[1], a.par_pads[0]
    pad_perp = pads[a.perp_pad]

    def base(ec, indir, stub):
        return offset_polyline(np.vstack([ec + stub * indir, ec]), wire_w)
    contacts = [base(x_near, par_in, stub_par), base(x_far, par_in, stub_par),
                base(x3, perp_axis, stub_perp)]
    used = [i_near, i_far, a.perp_pad]
    pad_rects = [_inflate(pad_near.bbox, overhang_px), _inflate(pad_far.bbox, overhang_px),
                 _inflate(pad_perp.bbox, overhang_px)]
    specs = [{"anchor": x_near, "outDir": par_out, "pad": pad_near},
             {"anchor": x_far, "outDir": par_out, "pad": pad_far},
             {"anchor": x3, "outDir": lead_out, "pad": pad_perp}]
    # Route each lead AROUND every pad it isn't connecting to (no short); the 3 fixed T-pads
    # can be very close, so if a fully pad-clear route is impossible, fall back to lead-vs-lead
    # (a routed device beats none) -- hard=False.
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline, hard=False,
                                                  force=force, clearance=max(wire_w, G),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    return {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
            "etch": [], "msg": ""}


def _gen_fet2(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """2-terminal FET (default): the 3-terminal parallel pair without the
    perpendicular, contacts extended to **exceed the triangle**, leads gradually
    widening to the pad. Tries pad pairs **nearest-first** and falls back to
    **further pads** when a nearer pair would make a lead overlap a pad / another
    flake's electrodes, or would **share 2 pads with another device** (a parallel
    connection — at most one shared pad is allowed).

    ``bridge_check(leads)`` returns etch polygons for any stray material shorting the
    leads. If ``etch_bridges`` is on, such a route is KEPT with the etch mask attached
    (the short is removed by etching); otherwise it is rejected (tries further pads)."""
    from beamxplorer.electrodes.geometry import offset_polyline
    v = np.asarray(v, float); cen = v.mean(0)
    W = wire_px; wire_w = W / 2.0; G = gap_px; sp = W + G
    edges = _triangle_edges(v)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}

    def _tr(pa, pb, reason, contacts=None):        # record one trial for the diagnosis view
        if trace is not None:
            trace.append({"pattern": "fet2", "pads": [int(pa), int(pb)], "reason": reason,
                          "ok": reason == "ok",
                          "contacts": [np.asarray(c, float) for c in (contacts or [])]})

    cands = []                                    # (total dist, edge, pad_a, pad_b)
    for ei, e in enumerate(edges):
        out = sorted(((j, float(np.hypot(*(np.asarray(pads[j].center) - e["mid"]))))
                      for j in range(len(pads))
                      if np.dot(np.asarray(pads[j].center) - e["mid"], e["normal"]) > 0),
                     key=lambda t: t[1])
        for ia in range(len(out)):
            for ib in range(ia + 1, len(out)):
                cands.append((out[ia][1] + out[ib][1], ei, out[ia][0], out[ib][0]))
    if not cands:
        return fail("no edge has 2 pads outward (need 2)")
    cands.sort(key=lambda c: c[0])
    last = "could not route 2 leads to any pad pair without overlap"
    fallback = None                                # nearest bridging route -> etch if no
    #                                                clean pair exists (etch is a fallback)
    import time
    for _, ei, pa, pb in cands:
        if deadline is not None and time.time() > deadline:
            return fail("generation timed out")
        if device_pads and not force:              # at most 1 pad shared with a device
            tol = 0.5 * max(pads[pa].bbox[2], pads[pa].bbox[3])
            pair_c = [tuple(pads[pa].center), tuple(pads[pb].center)]
            if any(_count_shared(pair_c, dev, tol) >= 2 for dev in device_pads):
                last = "every nearby pad pair would parallel-connect another device"
                _tr(pa, pb, "would parallel-connect another device"); continue
        # par_out is the outward (edge normal) direction; par_in points into the flake.
        # rot_deg tilts BOTH off the normal (they stay antiparallel); the anchor spacing
        # below stays along e["dir"], so only the contact/lead angle changes.
        e = edges[ei]; par_out = _rotate(e["normal"], rot_deg); par_in = -par_out
        uC = float(np.dot(cen - e["v1"], e["dir"]))
        u_near = uC - sp / 2.0; u_far = uC + sp / 2.0
        margin = wire_w + G / 2.0
        if min(u_near, u_far) < margin or max(u_near, u_far) > e["length"] - margin:
            last = f"triangle too narrow on edge (len={e['length']:.0f}px)"
            _tr(pa, pb, "edge too narrow for the contacts"); continue
        x_near = e["v1"] + u_near * e["dir"]; x_far = e["v1"] + u_far * e["dir"]

        span = max(float(np.dot(vv - x_near, par_in)) for vv in v)
        if not _contacts_cross(v, [x_near, x_far], par_in, W, span):
            last = f"rotation {rot_deg:g}deg pushes a contact off the flake"
            _tr(pa, pb, "rotation pushes a contact off the flake"); continue

        def proj(j):
            return float(np.dot(np.asarray(pads[j].center) - e["mid"], e["dir"]))
        if (proj(pa) > proj(pb)) == (u_near > u_far):
            pad_near, pad_far, used = pads[pa], pads[pb], [pa, pb]
        else:
            pad_near, pad_far, used = pads[pb], pads[pa], [pb, pa]

        stub = span + max(2 * W, 0.15 * span)     # parallel terminal: cross the flake + EXCEED it
        contacts = [offset_polyline(np.vstack([x_near + stub * par_in, x_near]), wire_w),
                    offset_polyline(np.vstack([x_far + stub * par_in, x_far]), wire_w)]
        pad_rects = [_inflate(pad_near.bbox, overhang_px), _inflate(pad_far.bbox, overhang_px)]
        extra = [[_rect_poly(pad_rects[0])], [_rect_poly(pad_rects[1])]]
        # A lead may only TERMINATE at its own pad — forbid it crossing any OTHER
        # detected pad (would short to it). The two target pads stay grouped with
        # their own lead via ``extra``; every other detected square is an obstacle.
        other_pad_obs = [_rect_poly(pads[k].bbox)
                         for k in range(len(pads)) if k not in (pa, pb)]
        specs = [{"anchor": x_near, "outDir": par_out, "pad": pad_near},
                 {"anchor": x_far, "outDir": par_out, "pad": pad_far}]
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                          obstacles=(list(obstacles or []) + other_pad_obs),
                                          clearance=max(wire_w, G), min_clearance=min_clearance,
                                          deadline=deadline, force=force)
        if msg:
            last = msg; _tr(pa, pb, msg, contacts); continue   # this pair fails -> try further pads
        leads = _taper_leads(routes, wire_w, wide_half)
        etch = bridge_check(leads) if bridge_check else []   # stray shorting material
        result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                  "etch": etch, "required_width": _parallel_required_width(2, W, G), "msg": ""}
        if not etch:
            _tr(pa, pb, "ok", contacts); return result   # bridge-free route -> always preferred
        if not etch_bridges:                       # etching off: reject, try further pads
            last = "stray material bridges the leads (parallel)"; continue
        if fallback is None:
            fallback = result                      # etch this short only if no clean pair
    if fallback is not None:                        #   turns up in a further pad pair
        return fallback
    return fail(last)


def _assign_monotonic(anchors, cand_us, cand_pts):
    """Order-preserving (non-crossing) assignment of N ordered contacts to N of the
    M >= N candidate pads. ``anchors`` are the N contact points (already ordered along
    the edge); ``cand_us`` is each candidate pad's edge-projection (used only to sort
    them left->right); ``cand_pts`` are the candidate pad centres. Returns the chosen
    candidate index per anchor (``len == N``) minimizing total anchor->pad distance
    **subject to the pads' edge-projections being non-decreasing** — a monotonic match
    between two sequences ordered on the same axis cannot cross, so the N leads fan out
    without crossing each other (leaving only WIDTH for ``_route_n`` to resolve). O(N*M)
    DP (sequence-alignment style). Returns ``None`` if fewer than N candidates."""
    N = len(anchors); M = len(cand_us)
    if M < N:
        return None
    order = sorted(range(M), key=lambda k: cand_us[k])       # pads left->right on edge
    pts = [np.asarray(cand_pts[k], float) for k in order]
    anc = [np.asarray(a, float) for a in anchors]
    INF = float("inf")
    dp = [[INF] * M for _ in range(N)]                       # dp[i][k]: anchor i -> sorted pad k
    par = [[-1] * M for _ in range(N)]
    for k in range(M):
        dp[0][k] = float(np.hypot(*(pts[k] - anc[0])))
    for i in range(1, N):
        best_prev = INF; best_j = -1
        for k in range(i, M):                                # need >= i pads before k
            if dp[i - 1][k - 1] < best_prev:                 # fold newest valid j = k-1
                best_prev = dp[i - 1][k - 1]; best_j = k - 1
            if best_prev < INF:
                dp[i][k] = best_prev + float(np.hypot(*(pts[k] - anc[i])))
                par[i][k] = best_j
    endk = min(range(N - 1, M), key=lambda k: dp[N - 1][k], default=-1)
    if endk < 0 or dp[N - 1][endk] == INF:
        return None
    chosen = [0] * N; k = endk
    for i in range(N - 1, -1, -1):
        chosen[i] = order[k]; k = par[i][k]
    return chosen


# Extra contact-pitch multipliers (beyond the base G+W) tried by ``_gen_fetn``'s
# spread-contacts fallback, widest capped to what the edge allows. Module-level so tests
# can ablate the lever (set to () to force base pitch only).
_FETN_PITCH_FACTORS = (1.6, 2.4, 3.5)


def _fetn_channel_rect(v, e, anchors, channel_w):
    """Rectangular ETCH-protect channel for the parallel FET: etch the triangular flake into
    a fixed-width bar so the channel width (perpendicular to current flow) is UNIFORM under
    all N contacts. The bar's long axis is the contact edge ``e``; it spans the N contacts
    (from the first to the last, + a half-pitch margin) and extends ``channel_w`` px inward
    (the fixed width). ``channel_w`` is clamped to what the triangle actually offers at the
    two ends (the flake is concave, so the ends bind), so the kept rectangle always fits
    inside the flake. Returns the 4-corner poly (``[col,row]``) or None if nothing usable
    fits. Everything else in the flake footprint is etched away."""
    from beamxplorer.electrodes.geometry import line_segment_intersect
    v = np.asarray(v, float)
    d = np.asarray(e["dir"], float); v1 = np.asarray(e["v1"], float)
    n_in = -np.asarray(e["normal"], float)          # edge-aligned inward (not the tilt)
    us = sorted(float(np.dot(np.asarray(a, float) - v1, d)) for a in anchors)
    pitch = (us[-1] - us[0]) / max(1, len(us) - 1)
    m = 0.5 * pitch                                 # extend a half-pitch past the end contacts
    u_lo = max(0.0, us[0] - m); u_hi = min(e["length"], us[-1] + m)

    def depth(u):                                   # inward extent of the flake at edge-pos u
        P = v1 + u * d; best = None
        for i in range(3):
            x = line_segment_intersect(P, n_in, v[i], v[(i + 1) % 3])
            if x is None:
                continue
            t = float(np.dot(x - P, n_in))
            if t > 1e-6 and (best is None or t < best):
                best = t
        return best if best is not None else 0.0

    cw = min(float(channel_w), depth(u_lo), depth(u_hi))
    if cw < max(2.0, 0.25 * float(channel_w)):      # too little material to form a bar here
        return None
    p_lo = v1 + u_lo * d; p_hi = v1 + u_hi * d
    return np.array([p_lo, p_hi, p_hi + cw * n_in, p_lo + cw * n_in], float)


def _assign_candidates(anchors, cand_us, cand_pts, n):
    """Yield several non-crossing (monotonic) pad-subset assignments for the N ordered
    contacts, best-first, so ``_gen_fetn`` can try more than the single min-length match:
      1. **min total lead length** (the optimal non-crossing DP, ``_assign_monotonic``);
      2. **maximally spread** -- N pads evenly spaced among the M sorted outward pads, so
         the target directions DIVERGE and the leads bunch less near a tiny flake (the
         min-length subset tends to cluster the nearest pads, forcing an acute fan);
      3. left- and right-shifted contiguous windows of N adjacent pads (alternate spreads).
    Each item is a list of N candidate indices (into ``cand_us``/``cand_pts``), monotonic
    in edge-projection (=> the leads can't cross). De-duped, so a degenerate case that
    collapses to the same pick isn't retried."""
    out, seen = [], set()

    def emit(pick):
        if pick is not None and len(pick) == n:
            key = tuple(pick)
            if len(set(pick)) == n and key not in seen:
                seen.add(key); out.append(list(pick))

    emit(_assign_monotonic(anchors, cand_us, cand_pts))
    M = len(cand_us)
    if M >= n:
        order = sorted(range(M), key=lambda k: cand_us[k])         # pads left->right
        idx = sorted(set(np.linspace(0, M - 1, n).round().astype(int)))
        if len(idx) == n:
            emit([order[k] for k in idx])                          # maximally spread
        for start in (0, M - n):                                   # extreme contiguous windows
            emit([order[start + k] for k in range(n)])
    return out


def _gen_fetn(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
             device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
             rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """N-terminal PARALLEL FET / TLM ladder (generalises `_gen_fet2` to N): N equally-
    spaced parallel contacts along ONE edge (spacing G, centred on the flake), each
    routed to a distinct outward pad via a **non-crossing (monotonic) assignment** that
    minimizes total lead length. Needs >= N pads outward of an edge. ``etch_bridges``:
    keep a route whose leads are shorted by stray material and emit an etch mask instead
    of rejecting it (see ``_gen_fet2``)."""
    from beamxplorer.electrodes.geometry import offset_polyline
    import time
    v = np.asarray(v, float); cen = v.mean(0)
    W = wire_px; wire_w = W / 2.0; G = gap_px; sp = W + G
    n = max(2, int(round(n_terminals)))
    edges = _triangle_edges(v)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "channel": [], "msg": m}

    edge_opts = []                                 # edges with >= n outward pads
    for ei, e in enumerate(edges):
        out = sorted(((j, float(np.hypot(*(np.asarray(pads[j].center) - e["mid"]))))
                      for j in range(len(pads))
                      if np.dot(np.asarray(pads[j].center) - e["mid"], e["normal"]) > 0),
                     key=lambda t: t[1])
        if len(out) >= n:
            edge_opts.append((sum(d for _, d in out[:n]), ei, [j for j, _ in out]))
    if not edge_opts:
        return fail(f"no edge has {n} pads outward (need {n})")
    edge_opts.sort(key=lambda t: t[0])
    last = f"could not route {n} parallel leads without overlap"
    fallback = [None]                              # nearest bridging route -> etch if none clean
    margin = wire_w + G / 2.0

    def _try(anchors, used, e, par_out, par_in, span):
        """Build + route one N-lead candidate. Returns (result_or_None, msg). A material
        bridge is not fatal -- it's stashed as the etch fallback (see ``_gen_fet2``)."""
        if device_pads and not force:
            tol = 0.5 * max(pads[used[0]].bbox[2], pads[used[0]].bbox[3])
            uc_c = [tuple(pads[j].center) for j in used]
            if any(_count_shared(uc_c, dev, tol) >= 2 for dev in device_pads):
                return None, "would parallel-connect another device (shares 2+ pads)"
        # Etch channel first so the contacts can be CONFINED to it: when we etch the flake
        # into a fixed-width bar, the contacts must stay ON the kept material (not overhang
        # into the etched-away region). Build the bar, then shorten each contact to the bar's
        # (clamped) width; with no etch, contacts cross + exceed the flake as before.
        channel = []
        stub = span + max(2 * W, 0.15 * span)      # parallel terminals cross the flake + EXCEED it
        if channel_w and channel_w > 0:            # (unless etching to a fixed-width bar -> span it)
            ch = _fetn_channel_rect(v, e, anchors, channel_w)   # then span the KEPT bar instead
            if ch is not None:
                channel = [ch]
                stub = float(np.hypot(*(np.asarray(ch)[3] - np.asarray(ch)[0])))  # bar width
        contacts = [offset_polyline(np.vstack([a + stub * par_in, a]), wire_w) for a in anchors]
        pad_rects = [_inflate(pads[j].bbox, overhang_px) for j in used]
        extra = [[_rect_poly(pr)] for pr in pad_rects]
        other_pad_obs = [_rect_poly(pads[k].bbox)
                         for k in range(len(pads)) if k not in used]
        specs = [{"anchor": a, "outDir": par_out, "pad": pads[j]}
                 for a, j in zip(anchors, used)]
        routes, wide_half, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                          obstacles=(list(obstacles or []) + other_pad_obs),
                                          clearance=max(wire_w, G), min_clearance=min_clearance,
                                          deadline=deadline, direct=True, force=force)
        if msg:
            return None, msg
        leads = _taper_leads(routes, wire_w, wide_half)
        etch = bridge_check(leads) if bridge_check else []
        result = {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
                  "etch": etch, "channel": channel,
                  "required_width": _parallel_required_width(n, W, G), "msg": ""}
        if not etch:
            return result, ""                      # bridge-free route -> preferred
        if not etch_bridges:
            return None, "stray material bridges parallel leads"
        if fallback[0] is None:
            fallback[0] = result                   # etch only if no clean edge/assignment
        return None, "stray material bridges parallel leads"

    # Per-edge routing context, best edge first. SPREAD-CONTACTS: the base pitch is G+W
    # (contacts packed on a tiny flake -> leads emanate from ~one point and must fan >90deg
    # -> mutual overlap); widening the pitch spreads the anchors along the edge so leads
    # start further apart and diverge more easily. Pitch is capped so all N contacts still
    # fit the edge (with margin).
    ctxs = []
    for _, ei, out_pads in edge_opts:
        e = edges[ei]; par_out = _rotate(e["normal"], rot_deg); par_in = -par_out
        max_pitch = (e["length"] - 2.0 * margin) / (n - 1) if n > 1 else e["length"]
        if max_pitch < sp:
            last = f"triangle too narrow on edge for {n} contacts (len={e['length']:.0f}px)"
            continue
        pitches = [sp]
        for pf in _FETN_PITCH_FACTORS:
            p = sp * pf
            if p <= max_pitch and p > pitches[-1] * 1.05:
                pitches.append(p)
        if max_pitch > pitches[-1] * 1.05:
            pitches.append(max_pitch)              # the widest the edge allows
        ctxs.append(dict(
            e=e, par_out=par_out, par_in=par_in, out_pads=out_pads, pitches=pitches,
            uC=float(np.dot(cen - e["v1"], e["dir"])),
            cand_us=[float(np.dot(np.asarray(pads[j].center) - e["v1"], e["dir"])) for j in out_pads],
            cand_pts=[np.asarray(pads[j].center, float) for j in out_pads]))
    if not ctxs:
        return fail(last)

    def _attempt(ctx, sp_eff, pick_slice):
        """Route this edge at pitch ``sp_eff`` trying the assignments in ``pick_slice``
        (indices into the candidate list). Returns a result dict or None; sets ``last``.
        rot_deg tilts contacts/leads off the edge normal (both stay antiparallel); the
        anchor spacing stays along e["dir"]."""
        nonlocal last
        e = ctx["e"]
        us = [ctx["uC"] + (i - (n - 1) / 2.0) * sp_eff for i in range(n)]
        if min(us) < margin or max(us) > e["length"] - margin:
            return None
        anchors = [e["v1"] + u * e["dir"] for u in us]
        span = max(max(float(np.dot(vv - a, ctx["par_in"])) for vv in v) for a in anchors)
        if not _contacts_cross(v, anchors, ctx["par_in"], W, span):
            last = f"rotation {rot_deg:g}deg pushes a contact off the flake"; return None
        picks = _assign_candidates(anchors, ctx["cand_us"], ctx["cand_pts"], n)
        if not picks:
            last = f"not enough distinct pads for {n} contacts on this edge"; return None
        for pi in pick_slice:
            if pi >= len(picks):
                continue
            used = [ctx["out_pads"][c] for c in picks[pi]]   # pad per anchor, in anchor order
            result, msg = _try(anchors, used, e, ctx["par_out"], ctx["par_in"], span)
            if result is not None:
                return result
            last = msg
        return None

    # Phase 1 (CHEAP, fast path == the old behaviour): every edge's base pitch + the
    # min-length assignment. Kept as a separate first pass so a flake solvable by ANY edge's
    # cheap plan is solved before we spend the (bounded) time budget escalating a hopeless
    # edge -- otherwise fully escalating edge 0 could exhaust a deadline before reaching the
    # edge that routes.
    for ctx in ctxs:
        if deadline is not None and time.time() > deadline:
            return fail("generation timed out")
        r = _attempt(ctx, ctx["pitches"][0], range(0, 1))
        if r is not None:
            return r
    # Phase 2 (ESCALATE): only when no cheap plan worked. Base pitch with the alternate
    # (spread) assignments, then each wider pitch with all assignments.
    for ctx in ctxs:
        if deadline is not None and time.time() > deadline:
            break
        for idx, sp_eff in enumerate(ctx["pitches"]):
            if deadline is not None and time.time() > deadline:
                break
            r = _attempt(ctx, sp_eff, range(1, 99) if idx == 0 else range(0, 99))
            if r is not None:
                return r
    if fallback[0] is not None:
        return fallback[0]
    return fail(last)


def _gen_hall(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
              device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
              rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
              hall_spacing=None, force=False, min_clearance=None, trace=None, frac=(0.30, 0.70)):
    """Hall bar: 1 longitudinal pair (current) + 2 transverse pairs (Hall voltage)
    = 6 electrodes along the flake's longest-edge axis; each greedily routed to its
    nearest unused outward pad, gradually widening, guaranteed not to touch."""
    from beamxplorer.electrodes.geometry import offset_polyline
    v = np.asarray(v, float); cen = v.mean(0); W = wire_px; wire_w = W / 2.0
    edges = _triangle_edges(v)
    le = max(edges, key=lambda e: e["length"])
    axis = le["dir"]; trans = np.array([-axis[1], axis[0]])
    us = [float(np.dot(vv - cen, axis)) for vv in v]
    ws = [float(np.dot(vv - cen, trans)) for vv in v]
    umin, umax = min(us), max(us); wmin, wmax = min(ws), max(ws)
    L = umax - umin; Wd = max(wmax - wmin, W * 3)
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "msg": m}

    specs0, contacts = [], []

    def add(anchor, outdir, depth):
        specs0.append((np.asarray(anchor, float), np.asarray(outdir, float)))
        inner = anchor - depth * np.asarray(outdir, float)
        contacts.append(offset_polyline(np.vstack([inner, anchor]), wire_w))

    add(cen + umin * axis, -axis, Wd * 0.6)      # longitudinal ends (current)
    add(cen + umax * axis, axis, Wd * 0.6)
    for f in frac:                               # transverse probes (Hall voltage)
        base = cen + (umin + f * L) * axis
        add(base + wmax * trans, trans, Wd * 0.8)
        add(base + wmin * trans, -trans, Wd * 0.8)

    # GLOBAL min-length matching (non-crossing) instead of the old per-contact nearest greedy.
    asg = _assign_star([a for a, _ in specs0], [o for _, o in specs0], pads)
    if asg is None:
        return fail("not enough well-placed pads for a 6-terminal Hall bar")
    used, specs, pad_rects = [], [], []
    for (anchor, outdir), j in zip(specs0, asg):
        used.append(j)
        specs.append({"anchor": anchor, "outDir": outdir, "pad": pads[j]})
        pad_rects.append(_inflate(pads[j].bbox, overhang_px))
    # Route each of the 6 leads AROUND any pad it isn't connecting to (no short); fall back to
    # lead-vs-lead only if the transverse pads are too close to fully clear.
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline, hard=False,
                                                  force=force, clearance=max(wire_w, gap_px),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    return {"contacts": contacts, "leads": leads, "pads": pad_rects,
            "used": used, "etch": [], "msg": ""}


def _hallbar_exposure(v, extra=(), margin=8.0):
    """The large-area etch EXPOSURE region for a Hall bar: the bounding box of the flake ``v``
    (plus any ``extra`` polys, e.g. stray shorting components) grown by ``margin`` px. Etching
    this region **minus** the Hall-bar keep shape (``channel``) in ONE exposure both SHAPES the
    bar (removes the flake material outside the bar) and clears the parallel-connecting stray
    material -- the Hall-bar shape is left UNEXPOSED as a keep-out hole (handled by the etch
    layer's dark/inverse polarity + the keep polys; no polygon clipper needed here). Returns a
    single closed ``[col,row]`` rectangle."""
    pts = [np.asarray(v, float)]
    for p in extra:
        if p is not None and len(p) >= 2:
            pts.append(np.asarray(p, float))
    P = np.vstack(pts)
    x0 = float(P[:, 0].min()) - margin; x1 = float(P[:, 0].max()) + margin
    y0 = float(P[:, 1].min()) - margin; y1 = float(P[:, 1].max()) + margin
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _exposure_pathpatch(outer, holes, **kw):
    """A matplotlib ``PathPatch`` for a large-area etch EXPOSURE ``outer`` (red) with each keep
    shape in ``holes`` (the green Hall-bar channel) punched out as a real HOLE -- so the bar reads
    as UNEXPOSED, not tinted red (the render bug where the mask covered the keep region). The
    outer ring is wound CCW and each hole CW so the fill (winding) rule leaves the holes empty;
    only holes whose centroid lies INSIDE ``outer`` are cut (a hole outside would fill spuriously).
    The plotted artist is purely visual -- ``elec_geom['exposure']`` stays the plain rectangle, so
    GDS/hit-test/edit geometry are unchanged."""
    from matplotlib.path import Path as _MPath
    from matplotlib.patches import PathPatch as _PathPatch
    from beamxplorer.electrodes._imageops import inpolygon
    outer = np.asarray(outer, float)

    def _ring(poly, ccw):
        pts = np.asarray(poly, float)
        sa = 0.5 * (np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
                    - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))       # shoelace: >0 == CCW
        if (sa > 0) != ccw:
            pts = pts[::-1]
        return (np.vstack([pts, pts[:1]]),
                [_MPath.MOVETO] + [_MPath.LINETO] * (len(pts) - 1) + [_MPath.CLOSEPOLY])

    ov, oc = _ring(outer, True)
    verts = [ov]; codes = list(oc)
    for h in holes or []:
        h = np.asarray(h, float)
        if len(h) < 3:
            continue
        c = h.mean(0)
        if not inpolygon(c[0], c[1], outer[:, 0], outer[:, 1])[0]:
            continue                                                   # hole not inside this region
        hv, hc = _ring(h, False)
        verts.append(hv); codes += hc
    return _PathPatch(_MPath(np.vstack(verts), codes), **kw)


def _gen_hallbar(v, pads, wire_px, gap_px, overhang_px, wide_mult, obstacles=None,
                 device_pads=None, bridge_check=None, deadline=None, n_terminals=2,
                 rot_deg=0.0, etch_bridges=True, hall_pairs=None, channel_w=0.0,
                 hall_spacing=None, force=False, min_clearance=None, trace=None):
    """Hall bar = an ETCH-shaped channel + electrodes. Fits the largest proper Hall bar
    (channel L/W>=3, current pair at the ends + ``hall_pairs`` transverse arm pairs = N
    crosses along the bar; see ``hallbar.py``) inside the flake, emits its **channel**
    (bar+arms = the 2D material to KEEP; everything else in the flake is etched away), and
    routes each of its 2+2*hall_pairs contacts out to a distinct pad. Unlike ``_gen_hall``
    (electrodes only, no etch), this reshapes the material.

    ``hall_pairs`` (>=1) sets the number of transverse voltage-probe pairs directly (2+2N
    terminals; more probes want a larger flake + more surrounding pads). When it is None
    (unset), it falls back to the legacy ``n_terminals``-derived count (>=6 -> 2 pairs, else
    1) so old callers are unchanged. ``hall_spacing`` (px) sets the transverse-pair
    centre-to-centre spacing (clamped to fit the bar; None = fill the central 60%). The two
    **current** contacts span the FULL channel width at the ends (real-Hall-bar geometry);
    the voltage contacts are narrow at the arm tips. Restrictions mirror the parallel FET
    (lead-vs-lead via ``_route_n``)."""
    from beamxplorer.electrodes import hallbar
    from beamxplorer.electrodes.geometry import offset_polyline
    v = np.asarray(v, float); W = max(0.5, wire_px); wire_w = W / 2.0
    fail = lambda m: {"contacts": [], "leads": [], "pads": [], "used": [], "etch": [],
                      "channel": [], "exposure": [], "msg": m}
    if hall_pairs is not None:
        n_pairs = max(1, int(round(hall_pairs)))    # N transverse voltage-probe pairs
    else:
        n_pairs = 2 if int(round(n_terminals)) >= 6 else 1   # legacy fallback
    g = hallbar.fit_hall_bar_in_triangle(v, n_pairs=n_pairs, aspect=3.0,
                                         margin=max(3.0, 1.5 * W), arm_spacing=hall_spacing)
    if g is None:
        return fail("flake too small/narrow for a Hall bar (needs a large area)")
    # Assign the terminals to pads by GLOBAL min-length matching (non-crossing, best pad
    # subset) instead of the old order-dependent greedy that tangled ~68% of irregular layouts.
    anchors = [np.asarray(cs["anchor"], float) for cs in g["contacts"]]
    outdirs = [np.asarray(cs["outDir"], float) for cs in g["contacts"]]
    asg = _assign_star(anchors, outdirs, pads)
    if asg is None:
        return fail("not enough well-placed pads for the Hall-bar terminals")
    used, specs, pad_rects, contacts = [], [], [], []
    for cspec, anchor, outdir, j in zip(g["contacts"], anchors, outdirs, asg):
        used.append(j)
        specs.append({"anchor": anchor, "outDir": outdir, "pad": pads[j]})
        pad_rects.append(_inflate(pads[j].bbox, overhang_px))
        # Contact pad localized at the terminal: spans its ``width`` (FULL channel width for
        # the two current contacts, arm-width for the voltage arms) PERPENDICULAR to outDir,
        # and only ~0.7*width along outDir -- so a current contact covers the bar end without
        # running down the channel into the transverse-arm region.
        cw = max(2.0 * wire_w, float(cspec.get("width", 2.0 * wire_w)))
        contacts.append(offset_polyline(
            np.vstack([anchor - 0.4 * cw * outdir, anchor + 0.3 * cw * outdir]), cw / 2.0))
    # A lead may only TERMINATE at its own pad -- route each AROUND every other pad through the
    # free channels between them. A Hall-bar pad short is measurement-fatal, so this is HARD
    # (honest failure if no pad-clear route exists) rather than falling back to grazing.
    routes, wide_half, msg = _route_avoiding_pads(specs, pads, used, pad_rects, wire_w,
                                                  wide_mult, obstacles, deadline, hard=True,
                                                  force=force, clearance=max(wire_w, gap_px),
                                                  min_clearance=min_clearance)
    if msg:
        return fail(msg)
    leads = _taper_leads(routes, wire_w, wide_half)
    # Large-area exposure: the flake neighbourhood to etch, with the Hall-bar keep shape
    # (channel) as the unexposed hole. generate_electrode_polys extends it with detected stray
    # shorting material so ONE exposure shapes the bar AND clears the parallel connection.
    channel = [np.asarray(pp, float) for pp in g["protect"]]
    exposure = [_hallbar_exposure(v, margin=max(8.0, 1.5 * W))]
    return {"contacts": contacts, "leads": leads, "pads": pad_rects, "used": used,
            "channel": channel, "exposure": exposure, "etch": [], "msg": ""}


# ----------------------------------------------------- generation DIAGNOSTICS
def _seg_cross_pt(a1, a2, b1, b2):
    """Intersection point of segments ``a1a2`` and ``b1b2`` (or None if they don't cross)."""
    r = a2 - a1; s = b2 - b1
    rxs = float(r[0] * s[1] - r[1] * s[0])
    if abs(rxs) < 1e-12:
        return None
    qp = b1 - a1
    t = float(qp[0] * s[1] - qp[1] * s[0]) / rxs
    u = float(qp[0] * r[1] - qp[1] * r[0]) / rxs
    return a1 + t * r if (-1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9) else None


def _overlap_point(a, b):
    """A representative point where polygons ``a`` and ``b`` overlap -- the mean of their edge
    crossings, else a vertex of one that lies inside the other, else the closest-vertex midpoint.
    Used to MARK where a failed route collides."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    na, nb = len(a), len(b)
    hits = []
    for i in range(na):
        for j in range(nb):
            p = _seg_cross_pt(a[i], a[(i + 1) % na], b[j], b[(j + 1) % nb])
            if p is not None:
                hits.append(p)
    if hits:
        return np.mean(hits, axis=0)
    for pa in a:                                   # containment: a vertex inside the other polygon
        if _point_in_poly(pa, b):
            return pa
    for pb in b:
        if _point_in_poly(pb, a):
            return pb
    best = None                                    # fallback: closest vertex pair midpoint
    for pa in a:
        for pb in b:
            d = float(np.hypot(*(pa - pb)))
            if best is None or d < best[0]:
                best = (d, 0.5 * (pa + pb))
    return best[1] if best else a.mean(0)


def _point_in_poly(pt, poly):
    from matplotlib.path import Path as _MP
    return bool(_MP(np.asarray(poly, float)).contains_point((float(pt[0]), float(pt[1]))))


def _diagnose_collisions(result, *, obstacles=None, all_pads=None, source=None, v=None):
    """Given a (forced / best-effort) electrode ``result``, list WHERE and WHY its leads collide,
    so a failed generation can be shown with the exact problems marked. Kinds: ``lead-lead`` (two
    leads overlap -> would short / not lift off), ``lead-pad`` (a lead crosses a pad it isn't
    connecting to), ``lead-device`` (crosses another flake's electrode), ``material-bridge`` (stray
    material shorts the leads = parallel connection). Each entry: ``{kind, point, desc}``."""
    from beamxplorer.electrodes.geometry import polygons_overlap
    leads = [np.asarray(l, float) for l in result.get("leads", []) if l is not None and len(l) >= 3]
    used_bboxes = {tuple(round(x, 2) for x in b) for b in result.get("detected", [])}
    out = []
    for i in range(len(leads)):
        for j in range(i + 1, len(leads)):
            if polygons_overlap(leads[i], leads[j], 0.0):
                out.append({"kind": "lead-lead", "point": _overlap_point(leads[i], leads[j]),
                            "desc": f"leads {i + 1} & {j + 1} overlap (would short / not lift off)"})
    for i, lead in enumerate(leads):
        for ob in (obstacles or []):
            ob = np.asarray(ob, float) if ob is not None else None
            if ob is not None and len(ob) >= 3 and polygons_overlap(lead, ob, 0.0):
                out.append({"kind": "lead-device", "point": _overlap_point(lead, ob),
                            "desc": f"lead {i + 1} crosses another device's electrode"})
                break
    for i, lead in enumerate(leads):
        for pad in (all_pads or []):
            if tuple(round(x, 2) for x in pad.bbox) in used_bboxes:
                continue
            pr = _rect_poly(pad.bbox)
            if polygons_overlap(lead, pr, 0.0):
                out.append({"kind": "lead-pad", "point": _overlap_point(lead, pr),
                            "desc": f"lead {i + 1} crosses a pad it isn't connecting to"})
                break
    if source is not None and v is not None and len(leads) >= 2:
        try:
            for s in (_bridge_components(source, v, leads) or []):
                sp = np.asarray(s, float)
                if len(sp) >= 1:
                    out.append({"kind": "material-bridge", "point": sp.mean(0),
                                "desc": "stray material bridges the leads (parallel connection)"})
        except Exception:
            pass
    return out


def _summarize_diagnosis(trials, result, collisions):
    """Categorize the trials + collisions into a short report with actionable suggestions."""
    from collections import Counter
    reasons = Counter(t["reason"] for t in trials if not t.get("ok"))
    kinds = Counter(c["kind"] for c in collisions)
    msg = result.get("msg") or ""
    lines = ["routed OK" if result.get("leads") else (msg or "generation failed")]
    if trials:
        lines.append("%d trial(s): %s" % (len(trials),
                     ", ".join(f"{n}x {r}" for r, n in reasons.most_common()) or "all ok"))
    if collisions:
        lines.append("collisions: " + ", ".join(f"{n}x {k}" for k, n in kinds.most_common()))
    sugg = []
    if any("parallel-connect" in (r or "") for r in reasons):
        sugg.append("shares 2 pads with a neighbour device -> use other pads / move it")
    if kinds.get("lead-lead"):
        sugg.append("leads overlap -> lower widen factor, raise spacing, or use fewer terminals")
    if kinds.get("lead-pad"):
        sugg.append("a lead crosses a wrong pad -> pick farther pads or hand-route")
    if kinds.get("lead-device"):
        sugg.append("crosses a neighbour's lead -> Re-route all, or generate it first")
    if kinds.get("material-bridge"):
        sugg.append("stray material shorts the leads -> turn Etch stray shorts on")
    if "no contact pads" in msg:
        sugg.append("no pads found -> lower the Pad-detect threshold")
    if "too narrow" in msg or "too small" in msg:
        sugg.append("flake too small for this pattern -> use fewer terminals / a simpler pattern")
    if "timed out" in msg:
        sugg.append("timed out -> raise Gen timeout")
    return {"lines": lines, "suggestions": sugg}


def diagnose_generation(source, v, *, pattern="fet2", obstacles=None, **kw):
    """Run electrode generation with DIAGNOSTICS so a failure can be observed. Returns a report:
      ``trials``    -- per-candidate log (which pads were tried + why each failed), for fet2/fetn.
      ``result``    -- the normal result (empty ``leads`` == it failed).
      ``forced``    -- the FORCED best-effort geometry (leads drawn even where they collide), so the
                       user can SEE the attempt (only computed on failure).
      ``collisions``-- WHERE the forced leads collide + why (from ``_diagnose_collisions``).
      ``summary``   -- categorized reasons + actionable suggestions.
    Non-destructive. Feed the reasons/collisions back to tune params + the router (the feedback loop)."""
    kw.pop("trace", None); kw.pop("force", None)
    trials = []
    result = generate_electrode_polys(source, v, pattern=pattern, obstacles=obstacles,
                                      trace=trials, **kw)
    forced, collisions = None, []
    if not result.get("leads"):
        forced = generate_electrode_polys(source, v, pattern=pattern, obstacles=obstacles,
                                          force=True, **kw)
        all_pads = None
        try:
            vv = np.asarray(v, float); cen = vv.mean(0)
            side = float(np.mean([np.hypot(*(vv[i] - vv[(i + 1) % 3])) for i in range(3)]))
            all_pads = _detect_pads_near(source, cen, side, pad_thresh=kw.get("pad_thresh", 0.85),
                                         pad_min_area_frac=kw.get("pad_min_area_frac", 0.004),
                                         win=int(max(700, 6 * side)))
        except Exception:
            all_pads = None
        collisions = _diagnose_collisions(forced, obstacles=obstacles, all_pads=all_pads,
                                          source=source, v=v)
    return {"trials": trials, "result": result, "forced": forced, "collisions": collisions,
            "summary": _summarize_diagnosis(trials, result, collisions),
            "ok": bool(result.get("leads"))}


def generate_electrode_polys(source, v, *, pattern="fet2", pad_thresh=0.85,
                             pad_min_area_frac=0.004, overhang_px=14.0,
                             wire_px=2.6, gap_px=6.0, wide_mult=3.0, win=None,
                             obstacles=None, device_pads=None, pads=None, timeout_s=None,
                             n_terminals=2, rot_deg=0.0, etch_bridges=True,
                             avoid_particles=False, hall_pairs=None, channel_w=0.0,
                             hall_spacing=None, force=False, min_clearance=None, trace=None):
    """Generate an electrode set for flake ``v`` (3x2 px) using the autodraw engine.

    Routes to the **real** bright square contact pads detected in the image
    (``pad_thresh`` ~0.85 for these maps; 0.70 merges the array). Leads run **narrow
    at the flake contact and gradually widen toward the pad** (``wide_mult``×wire) so
    they don't break, with ≤45° chamfered bends. Each generated pad is the detected
    square grown by ``overhang_px`` on each side (so it overlaps + slightly exceeds
    it). No two terminals (contact+lead+pad) are allowed to touch (short).

    Sizes are pixels — the GUI converts µm parameters via the scale calibration.
    ``pattern``: ``fet2`` (parallel pair, default), ``fet3`` (2 ∥ + 1 ⊥), ``hall``
    (1 longitudinal + 2 transverse pairs). ``rot_deg`` tilts the parallel
    contacts/leads (``fet2``/``fetn``) off the edge normal by that many degrees, keeping
    the anchor spacing along the edge (crystallographic / obstacle alignment); a tilt that
    pushes a contact off the flake is rejected. Returns ``contacts``, ``leads``, ``pads``
    (inflated ``[x,y,w,h]``), ``detected`` (the underlying squares used), ``msg``.

    For the parallel patterns (``fet2``/``fetn``) the result also carries
    ``required_width`` (px = ``N*wire + (N-1)*gap``, the array footprint) and ``etch``:
    when ``etch_bridges`` is on and stray nearby material would short two leads (an
    accidental parallel connection), that material is emitted as an **etch mask** (its
    own layer) instead of rejecting the route — the etch removes the short.
    """
    v = np.asarray(v, float); cen = v.mean(0)
    side = float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))
    empty = {"contacts": [], "leads": [], "pads": [], "detected": [], "etch": [], "channel": [],
             "exposure": []}
    if side < 1:
        return {**empty, "msg": "degenerate triangle"}
    gen = {"fet3": _gen_fet3, "fet2": _gen_fet2, "hall": _gen_hall,
           "fetn": _gen_fetn, "hallbar": _gen_hallbar}.get(pattern)
    if gen is None:
        return {**empty, "msg": f"unknown pattern '{pattern}'"}
    base = win if win else int(max(1000, 10 * side) if pattern == "hall"
                              else max(700, 6 * side))
    bridge = (lambda leads: _bridge_components(source, v, leads))  # etch polys (empty=clear)
    deadline = None
    if timeout_s and timeout_s > 0:
        import time
        deadline = time.time() + float(timeout_s)   # abort routing after timeout_s
    span = max(source.shape)
    max_win = min(span, 2000)                       # cap: huge crops are slow (detection
    #                                                 stays correct thanks to abs min area)
    obstacles = list(obstacles or [])
    if avoid_particles:                             # R9 (OPT-IN, default off): leads bypass
        try:                                        # dust / substrate fragments (can't be
            from beamxplorer.electrodes import census                           # etched). Tight `detect_particles`
            pwin = min(max_win, max(base, 1200))    # defaults; on dense triangle maps it
            obstacles = obstacles + census.detect_particles(source, cen[0], cen[1], pwin,
                                                            exclude_tri=v)  # can cost coverage
        except Exception:
            pass
    NO_PADS = ("no contact pads detected near the flake "
               "(lower the Pad-detect threshold, or it's not near pads)")

    def _route_with(pad_set):
        """Route to a candidate pad set and apply the parallel backstops. Returns
        ``(result_or_None, fail_msg)``."""
        if len(pad_set) < 2:
            return None, NO_PADS
        res = gen(v, pad_set, wire_px, gap_px, overhang_px, wide_mult,
                  obstacles=obstacles, device_pads=device_pads, bridge_check=bridge,
                  deadline=deadline, n_terminals=n_terminals, rot_deg=rot_deg,
                  etch_bridges=etch_bridges, hall_pairs=hall_pairs, channel_w=channel_w,
                  hall_spacing=hall_spacing, force=force, min_clearance=min_clearance, trace=trace)
        if not res["leads"]:
            return None, (res["msg"] or "could not route the leads")
        blocked = ""                                # backstop guards (gen avoids these too)
        if device_pads and not force:               # force=user chose to ignore restrictions
            uc = [_pad_center(b) for b in res["pads"]]
            tol = 0.5 * max((max(a, b) for (x, y, a, b) in res["pads"]), default=80.0)
            if any(_count_shared(uc, dev, tol) >= 2 for dev in device_pads):
                blocked = "would parallel-connect another device (shares both pads)"
        etch = list(res.get("etch") or [])
        if not blocked and not etch_bridges and not force:   # only reject a material short when
            try:                                    # NOT etching it away / NOT forcing
                if len(res["leads"]) >= 2 and _material_bridges(source, v, res["leads"]):
                    blocked = "parallel connection: stray material bridges the leads"
            except Exception:
                pass
        if blocked:
            return None, blocked
        detected = [tuple(pad_set[i].bbox) for i in res["used"]]
        # Hall-bar large-area exposure (T2): the flake-neighbourhood etch region with the bar
        # shape as a keep-out hole. EXTEND it with any stray material bridging the leads (the
        # parallel connection) + grow the region bbox to include them, so one exposure shapes
        # the bar AND clears the short. Other patterns keep their own per-short `etch` masks.
        exposure = list(res.get("exposure") or [])
        if exposure and len(res["leads"]) >= 2:
            try:
                stray = _bridge_components(source, v, res["leads"])
            except Exception:
                stray = []
            if stray:
                exposure = [_hallbar_exposure(v, extra=stray, margin=max(8.0, wire_px))] + stray
        return {"contacts": res["contacts"], "leads": res["leads"], "pads": res["pads"],
                "detected": detected, "etch": etch, "channel": res.get("channel", []),
                "exposure": exposure,
                "required_width": res.get("required_width"), "msg": res["msg"]}, ""

    # A1 fast path: caller supplied pre-detected pads (detect-once, reuse) -> filter to
    # a generous radius and route once. No per-flake pad detection (much faster).
    if pads is not None:
        near = [p for p in pads
                if float(np.hypot(*(np.asarray(p.center, float) - cen))) <= max_win]
        out, fail = _route_with(near)
        return out if out is not None else {**empty, "msg": fail}

    # Detection path: try nearby pads first; if EVERY pad pair in the window is blocked
    # (parallel / overlap / crossing / material bridge), widen the search radius and
    # retry so a farther, unshared/clear pad is reached instead of just failing.
    route_fail = ""
    for factor in (1.0, 2.0, 4.0):
        if deadline is not None and time.time() > deadline:
            route_fail = route_fail or "generation timed out"; break
        w = int(min(base * factor, max_win))
        out, fail = _route_with(_detect_pads_near(source, cen, side, pad_thresh=pad_thresh,
                                                  pad_min_area_frac=pad_min_area_frac, win=w))
        if out is not None:
            return out
        if fail != NO_PADS:                         # pads existed but routing was blocked
            route_fail = fail
        if w >= max_win:                            # window already maxed -> stop expanding
            break
    return {**empty, "msg": route_fail or NO_PADS}


def build_electrode_layout(source, flakes, *, pads=None, pattern="fet2", passes=4,
                           pad_thresh=0.85, pad_min_area_frac=0.004, overhang_px=14.0,
                           wire_px=2.6, gap_px=6.0, wide_mult=3.0,
                           params_per_flake=None, obstacles=None, device_pads=None,
                           workers=None, timeout_s=None):
    """Route electrodes for MANY flakes JOINTLY (B1 + B5). A single greedy pass lets
    each placed flake permanently block the rest; instead iterate up to ``passes``
    times, each flake RE-routing to avoid the OTHERS' routes, so a congested layout
    relaxes and more flakes fit with no crossing / no shared-both-pads / no material
    bridge. Most-constrained flakes (fewest reachable pads, then smallest) go first.
    ``params_per_flake`` is an optional list of per-flake param overrides
    (overhang_px/wire_px/gap_px/wide_mult); ``obstacles``/``device_pads`` are FIXED
    externals. Returns a result dict per flake (aligned to ``flakes``); empty 'leads' =
    couldn't place.

    PARALLEL: each pass routes all flakes CONCURRENTLY against a SNAPSHOT of the previous
    pass (routing is pure compute + read-only memmap reads, so it's thread-safe) -- this
    uses every spare core instead of one, so batch re-routing is much faster. ``workers``
    defaults to the CPU count."""
    import concurrent.futures as _cf
    import os
    flakes = [np.asarray(f, float) for f in flakes]
    n = len(flakes)
    if n == 0:
        return []
    ext_obs = list(obstacles or []); ext_dev = list(device_pads or [])
    max_workers = max(1, min(int(workers) if workers else (os.cpu_count() or 4), 32, n))

    def _params(i):
        d = dict(overhang_px=overhang_px, wire_px=wire_px, gap_px=gap_px, wide_mult=wide_mult)
        if params_per_flake and params_per_flake[i]:
            d.update(params_per_flake[i])
        return d

    def _side(v):
        return float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))

    def _n_near(v):                                 # reachable pads -> how constrained
        if pads is None:
            return 0
        cen = v.mean(0); r = min(max(source.shape), 2000)
        return sum(1 for p in pads
                   if float(np.hypot(*(np.asarray(p.center, float) - cen))) <= r)

    order = sorted(range(n), key=lambda i: (_n_near(flakes[i]), _side(flakes[i])))
    results = [None] * n
    best, best_cnt = None, -1

    def _route_one(i, snapshot):
        obs = list(ext_obs); dev = list(ext_dev)
        for j in range(n):                          # avoid every OTHER flake's snapshot route
            g = snapshot[j]
            if j == i or not g or not g.get("leads"):
                continue
            obs += [np.asarray(c) for c in g["contacts"] if c is not None and len(c) >= 3]
            obs += [np.asarray(l) for l in g["leads"] if l is not None and len(l) >= 3]
            dev.append([(x + w / 2.0, y + h / 2.0) for (x, y, w, h) in g["detected"]])
        return generate_electrode_polys(
            source, flakes[i], pattern=pattern, pad_thresh=pad_thresh,
            pad_min_area_frac=pad_min_area_frac, pads=pads, timeout_s=timeout_s,
            obstacles=obs, device_pads=dev, **_params(i))

    for p in range(passes):
        snap = list(results)                        # all flakes route against last pass
        if max_workers > 1 and n > 1:
            with _cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
                for i, r in zip(order, ex.map(lambda i: _route_one(i, snap), order)):
                    results[i] = r
        else:
            for i in order:
                results[i] = _route_one(i, snap)
        cnt = sum(1 for r in results if r and r.get("leads"))
        if cnt > best_cnt:
            best_cnt, best = cnt, list(results)
        elif p >= 1:                                # no improvement after a relax pass -> stop
            break
        if cnt == n:
            break
    return best if best is not None else [r or {"contacts": [], "leads": [], "pads": [],
                                                 "detected": [], "msg": "not placed"}
                                          for r in results]


def draw_param_schematic(ax, pat):
    """Draw a small LABELLED schematic of electrode pattern ``pat`` on matplotlib axes ``ax``, so
    the parameter panel shows WHICH knob is WHICH (contact-line width, spacing/gap, lead widen,
    pad overhang, rotation, N terminals, Hall probe pairs / transverse spacing, channel). GUI-free
    (takes an axes) so it renders equally to the GUI preview or a standalone PNG. Not to scale --
    it's a legend, not a layout."""
    import numpy as np
    from matplotlib.patches import Polygon as _P, Rectangle as _R, Arc as _Arc

    EL = "#ffcc00"; ED = "#ff8c00"; GR = "#9a9a9a"; TX = "#e8e8e8"
    DIM = "#00e5ff"; CH = "#00c853"; DET = "#00b8d4"
    ax.clear()
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_aspect("equal"); ax.axis("off")
    anchors = {}                                     # param_key -> (data_x, data_y) for on-diagram
    #                                                  input placement (returned to the GUI panel)

    def lead(p0, p1, w0, w1):                        # tapered gold lead p0(w0) -> p1(w1)
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        d = p1 - p0; L = float(np.hypot(*d)) or 1.0; n = np.array([-d[1], d[0]]) / L
        quad = [p0 + n * w0 / 2, p1 + n * w1 / 2, p1 - n * w1 / 2, p0 - n * w0 / 2]
        ax.add_patch(_P(quad, closed=True, facecolor=EL, edgecolor=ED, lw=0.6))

    def pad(cx, cy, w=1.7, h=1.3, oh=0.22):          # generated pad (solid) over detected (dashed)
        ax.add_patch(_R((cx - w / 2, cy - h / 2), w, h, facecolor=EL, edgecolor=ED, lw=0.7, alpha=0.9))
        ax.add_patch(_R((cx - w / 2 + oh, cy - h / 2 + oh), w - 2 * oh, h - 2 * oh,
                        fill=False, edgecolor=DET, lw=0.8, ls="--"))

    def note(xy, xytext, s, col=TX):
        ax.annotate(s, xy=xy, xytext=xytext, color=col, fontsize=7, ha="center", va="center",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.8))

    def txt(x, y, s, col=TX, size=7, weight="normal"):
        ax.text(x, y, s, color=col, fontsize=size, ha="center", va="center", fontweight=weight)

    if pat in ("fet2", "fetn"):
        n = 3 if pat == "fetn" else 2
        tri = [(2.3, 0.8), (2.3, 5.2), (0.7, 3.0)]  # flake, vertical right edge at x=2.3
        ax.add_patch(_P(tri, closed=True, facecolor="#3a3a3a", edgecolor=GR, lw=1.5))
        ys = np.linspace(4.3, 1.7, n)               # n contacts down the edge
        py = np.linspace(4.6, 1.4, n)
        for cy, pcy in zip(ys, py):
            # parallel TERMINAL: a bar that crosses the flake AND EXCEEDS it (past the left tip),
            # then the lead runs OUT to the pad, widening -- mirrors the real geometry.
            ax.add_patch(_R((0.2, cy - 0.09), 2.1, 0.18, facecolor=EL, edgecolor=ED, lw=0.5))
            lead((2.3, cy), (7.6, pcy), 0.18, 0.7)  # narrow at flake -> wide at pad
            pad(8.4, pcy)
        note((2.0, ys[0]), (2.1, 5.6), "wire", DIM); anchors["wire_um"] = (2.1, 4.9)
        if n >= 2:                                   # spacing = gap between adjacent contacts
            ax.annotate("", xy=(2.55, ys[0]), xytext=(2.55, ys[1]),
                        arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0))
            txt(3.6, 5.6, "gap", DIM); anchors["gap_um"] = (3.6, 4.9)
            ax.annotate("", xy=(2.7, (ys[0] + ys[1]) / 2), xytext=(3.6, 5.35),
                        arrowprops=dict(arrowstyle="->", color=DIM, lw=0.8))
        note((5.3, (py[1] + ys[1]) / 2 - 0.1), (5.5, 5.6), "widen", DIM)
        anchors["wide_mult"] = (5.5, 4.9)
        note((8.4 - 0.85, py[0]), (8.4, 5.6), "overhang", DET); anchors["overhang_um"] = (8.4, 4.9)
        if pat == "fetn":
            txt(5.0, 0.9, "N parallel terminals", EL, 6, "bold"); anchors["n_terminals"] = (5.0, 0.35)
        else:
            ax.add_patch(_Arc((2.3, ys[1]), 1.5, 1.5, angle=0, theta1=-16, theta2=14,
                              edgecolor="#ff5252", lw=1.1))
            txt(4.3, 0.9, "rotation", "#ff8a80", 6); anchors["elec_rot_deg"] = (4.3, 0.35)
    elif pat == "fet3":
        tri = [(1.2, 1.2), (4.8, 1.2), (3.0, 4.6)]  # flake, base at bottom
        ax.add_patch(_P(tri, closed=True, facecolor="#3a3a3a", edgecolor=GR, lw=1.5))
        lead((2.2, 2.4), (7.6, 4.6), 0.18, 0.7); pad(8.4, 4.6)      # 2 parallel
        lead((3.8, 2.4), (7.6, 2.0), 0.18, 0.7); pad(8.4, 2.0)
        lead((3.0, 1.2), (3.0, -0.2), 0.18, 0.7)                    # 1 perpendicular (down)
        pad(3.0, -1.0, w=1.7, h=1.0)
        note((2.2, 2.4), (2.6, 5.4), "wire", DIM); anchors["wire_um"] = (2.2, 5.4)
        ax.annotate("", xy=(2.6, 2.4), xytext=(3.4, 2.4),
                    arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0))
        txt(3.9, 5.4, "gap", DIM); anchors["gap_um"] = (3.9, 4.75)
        ax.annotate("", xy=(3.0, 2.6), xytext=(3.9, 5.15),
                    arrowprops=dict(arrowstyle="->", color=DIM, lw=0.8))
        note((8.4 - 0.85, 4.6), (6.6, 5.4), "overhang", DET); anchors["overhang_um"] = (6.6, 4.75)
        txt(5.0, 0.15, "2 parallel + 1 perpendicular (T)", EL, 7, "bold")
    else:                                            # hall / hallbar
        bx0, bx1, by, bh = 2.6, 7.4, 3.0, 0.9        # the bar (channel)
        if pat == "hallbar":                         # etch channel outline (keep region)
            ax.add_patch(_R((bx0 - 0.15, by - bh / 2 - 0.15), (bx1 - bx0) + 0.3, bh + 0.3,
                            fill=False, edgecolor=CH, lw=1.2))
        ax.add_patch(_R((bx0, by - bh / 2), bx1 - bx0, bh, facecolor="#3a3a3a", edgecolor=GR, lw=1.3))
        lead((bx0, by), (0.9, by), 0.5, 0.7); pad(0.2, by, w=1.0, h=1.1)      # current L
        lead((bx1, by), (9.1, by), 0.5, 0.7); pad(9.8, by, w=1.0, h=1.1)      # current R
        for ax0 in (4.0, 6.0):                       # 2 transverse probe pairs (arms)
            lead((ax0, by + bh / 2), (ax0, 5.4), 0.16, 0.5); pad(ax0, 5.9, w=1.0, h=0.8)
            lead((ax0, by - bh / 2), (ax0, 0.6), 0.16, 0.5); pad(ax0, 0.1, w=1.0, h=0.8)
        ax.annotate("", xy=(4.0, 4.9), xytext=(6.0, 4.9),
                    arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0))
        txt(5.0, 5.4, "transverse spacing", DIM, 6); anchors["hall_spacing_um"] = (5.0, 4.85)
        txt(5.0, by, "channel" if pat == "hallbar" else "bar", CH if pat == "hallbar" else GR, 6)
        txt(2.4, 5.4, "wire", DIM, 6); anchors["wire_um"] = (2.4, 4.85)
        ax.annotate("", xy=(2.6, 3.35), xytext=(2.4, 5.15),
                    arrowprops=dict(arrowstyle="->", color=DIM, lw=0.8))
        txt(7.6, 5.4, "overhang", DET, 6); anchors["overhang_um"] = (7.6, 4.85)
        ax.annotate("", xy=(9.4, 3.4), xytext=(7.6, 5.15),
                    arrowprops=dict(arrowstyle="->", color=DET, lw=0.8))
        txt(5.0, 2.15, "Hall probe pairs (arms)  |  current at the ends", EL, 6, "bold")
        anchors["hall_pairs"] = (5.0, 1.6)
    # A labelled parameter GUIDE, not a layout preview: the real routing fans each lead to whichever
    # detected pad is nearest/clear, in any direction -- so it won't look like this neat fan.
    ax.text(0.05, 5.9, "parameter guide - not a layout (leads route to the real pads)",
            color="#8a8a8a", fontsize=5.5, ha="left", va="center", style="italic")
    return anchors


def _autogen_overlay(arr, flakes, results, out, clean_flags=None):
    """Headless overlay PNG for ``autogen``: the image + detected flakes (red) + routed leads.
    CLEAN devices (leads cross no other device) draw GREEN; devices whose leads overlap another
    draw ORANGE -- so the honest coverage is visible at a glance. matplotlib is imported lazily."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Rectangle
    H, W = arr.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10.0 * H / max(1, W)))
    ax.imshow(arr, cmap="gray"); ax.set_axis_off()
    for v in flakes:
        ax.add_patch(MplPolygon(np.asarray(v, float), closed=True, fill=False,
                                edgecolor="#ff3b30", lw=1.0))
    for i, g in enumerate(results):
        if not g or not g.get("leads"):
            continue
        is_clean = clean_flags[i] if clean_flags is not None else True
        col = ("#00e676", "#00a152") if is_clean else ("#ff9100", "#e65100")
        for lead in g["leads"]:
            if lead is not None and len(lead) >= 3:
                ax.add_patch(MplPolygon(np.asarray(lead, float), closed=True, facecolor=col[0],
                                        edgecolor=col[1], lw=0.4, alpha=0.75))
        for (x, y, w, h) in g.get("pads", []):
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#ffee58", lw=0.6))
    fig.savefig(str(out), dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def _clean_flags(results):
    """Per-device bool: True if the device is routed AND its leads cross NO other device's leads
    in the FINAL layout. The raw 'placed' count (a device that merely HAS leads) over-reports
    coverage on dense maps, because ``build_electrode_layout`` routes each pass against the
    PREVIOUS pass's snapshot, so two devices routing in the same pass can still overlap."""
    from beamxplorer.electrodes.geometry import polygons_overlap as _ov
    leadsets = []
    for g in results:
        ls = ([np.asarray(l, float) for l in (g.get("leads") or [])
               if l is not None and len(l) >= 3] if g else [])
        leadsets.append(ls)
    flags = [False] * len(results)
    for i, li in enumerate(leadsets):
        if not li:
            continue
        flags[i] = not any(j != i and lj and any(_ov(a, b, 0.0) for a in li for b in lj)
                           for j, lj in enumerate(leadsets))
    return flags


def _autogen_pass_worker(payload):
    """Process-pool entry: run ONE full sequential ordering-pass. Module-level (picklable) so it
    can run in a spawned worker on Windows. ``payload`` = (source, flakes, pads, route_kw, order,
    target); ``source`` is the picklable in-memory ``_ArraySource`` autogen always builds."""
    source, flakes, pads, route_kw, order, target = payload
    return _autogen_sequential(source, flakes, pads, route_kw, order, target=target)


def _autogen_passes_parallel(source, flakes, pads, route_kw, orders_to_run, workers, target=None):
    """Run autogen's INDEPENDENT ordering-passes concurrently across PROCESSES (each pass is a
    serial greedy commit and the generation hot path is GIL-bound, so threads wouldn't scale --
    processes do). Falls back to serial on any spawn/pickle failure. Returns one result-list per
    pass, in ``orders_to_run`` order."""
    import concurrent.futures as _cf
    import os
    payloads = [(source, flakes, pads, route_kw, o, target) for o in orders_to_run]
    mw = min(len(payloads), int(workers) if workers else (os.cpu_count() or 3))
    # Cap each spawned worker's BLAS/OpenMP thread pool to 1: the routing hot path is tiny-polygon
    # Python, not BLAS, so per-worker multithreading gives nothing but OVERSUBSCRIBES the cores
    # (mw workers x cpu_count BLAS threads -> contention, and an OpenBLAS OOM on Windows). Children
    # inherit these env vars at spawn/import time, when the thread pools are sized.
    prev = {k: os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    for k in prev:
        os.environ[k] = "1"
    try:
        with _cf.ProcessPoolExecutor(max_workers=mw) as ex:
            return list(ex.map(_autogen_pass_worker, payloads))
    except Exception:                                  # spawn / pickling failed -> serial fallback
        return [_autogen_sequential(source, flakes, pads, route_kw, o, target=target)
                for o in orders_to_run]
    finally:
        for k, v in prev.items():                      # restore the parent's env
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _autogen_explore(source, flakes, pads, route_kw, orders_to_run, *,
                     target=None, parallel=False, workers=None, budget_s=150.0):
    """Run autogen's ordering-passes and return one committed-result-list per pass. Serial path is
    time-bounded (``budget_s``) and TARGET-N aware (stop exploring orders once a pass reaches N);
    parallel path runs all orders across processes. Factored out of ``autogen`` so the target-N /
    max-coverage exploration is unit-testable without an image + detection."""
    import time as _t
    if parallel and len(orders_to_run) > 1:            # all orders across processes
        return _autogen_passes_parallel(source, flakes, pads, route_kw, orders_to_run,
                                        workers, target=target)
    pass_results = []; t0 = _t.time()
    for k, order in enumerate(orders_to_run):
        if k > 0 and _t.time() - t0 > budget_s:        # time-bounded exploration
            break
        res = _autogen_sequential(source, flakes, pads, route_kw, order, target=target)
        pass_results.append(res)
        if target and sum(1 for g in res if g and g.get("leads")) >= int(target):
            break                                      # TARGET-N reached -> stop exploring orders
    return pass_results


def _autogen_sequential(source, flakes, pads, route_kw, order, obs_radius=1600.0, target=None):
    """Route flakes ONE AT A TIME in ``order``, COMMITTING each so later flakes avoid its leads /
    contacts / pads. The result is a CLEAN layout by construction (no cross-device lead overlap,
    no shared-both-pads) -- unlike ``build_electrode_layout``'s snapshot passes, whose 'most
    devices with leads' pass is the fully-overlapping one. Only committed obstacles within
    ``obs_radius`` px of a flake are passed to its router (a lead can't reach farther), so the
    per-flake cost stays bounded as the committed set grows. Returns a result dict per flake.

    ``target``: TARGET-N stop -- return as soon as this many devices are placed (each committed
    device is clean by construction, so placed == clean within a pass). Routes only as many flakes
    as needed to hit N, which is much faster than covering the whole frame when you only need N."""
    committed = [None] * len(flakes)
    obs_items = []                                      # (centroid, polygon) per committed lead/contact
    dev_items = []                                      # (centroid, [pad centres]) per committed device
    placed = 0
    for i in order:
        cen = flakes[i].mean(0)
        near_obs = [p for (c, p) in obs_items if float(np.hypot(*(c - cen))) < obs_radius]
        near_dev = [d for (c, d) in dev_items if float(np.hypot(*(c - cen))) < obs_radius]
        res = generate_electrode_polys(source, flakes[i], pads=pads, obstacles=near_obs,
                                       device_pads=near_dev, **route_kw)
        committed[i] = res
        if res.get("leads"):
            for seq in (res["contacts"], res["leads"]):
                for poly in seq:
                    if poly is not None and len(poly) >= 3:
                        P = np.asarray(poly, float); obs_items.append((P.mean(0), P))
            dev_items.append((cen, [(x + w / 2.0, y + h / 2.0)
                                    for (x, y, w, h) in res.get("detected", [])]))
            placed += 1
            if target and placed >= int(target):       # TARGET-N reached -> stop early
                break
    return committed


def autogen(image=None, *, index=None, method="v2", pattern="fet2", passes=4, scale_ppu=1.97,
            wire_um=1.0, gap_um=1.0, overhang_um=7.0, wide_mult=10.0, n_terminals=2,
            pad_thresh=0.85,
            min_side_px=0.0, crop=0, center=None, downscale=0.0, full=False, out=None,
            workers=None, timeout_s=5.0, budget_s=150.0, verbose=True, parallel=False,
            target=None, optimize=False, dl_backend=None, drop_contamination=False,
            include_classes=None):
    """Headless AUTO-GENERATION (minimal settings): load an image -> detect flakes -> detect the
    contact pads ONCE -> route electrodes on ALL flakes with a SEQUENTIAL commit (each device
    avoids all previously-committed ones, so the layout is CLEAN by construction: no cross-device
    lead overlap, no shared-both-pads). It ITERATES over a few flake ORDERINGS (the "several
    passes") within ``budget_s`` and keeps the highest-placed layout. ``min_side_px`` drops tiny
    spurious detections. Point it at any wafer map to batch-test coverage; with ``out`` set it
    writes an overlay PNG (green = clean device, orange = overlapping). Returns ``(stats,
    results)``; ``stats`` has flakes / pads / placed / coverage AND clean / clean_coverage (the
    honest number -- 'placed' can still include the rare residual overlap).

    Two headless-optimization modes (the phase-2 goal -- see PROJECT_SUMMARY North Star):
      * ``target=N`` -- TARGET-N: stop as soon as N clean devices are placed. Each pass stops early
        at N (routes only as many flakes as needed), and the ordering search stops at the first pass
        that reaches N. Much faster than full coverage when you only need N devices. ``stats`` gains
        ``target`` and ``target_met``.
      * ``optimize=True`` -- MAX-COVERAGE: explore MANY flake orderings (the 3 heuristics + seeded
        random shuffles, ``max(passes, 8)`` total) and keep the highest-coverage clean layout, within
        ``budget_s`` (use ``parallel=True`` to run the orderings across CPU processes). Coverage is
        pad-limited (~pads/2), so this squeezes the best packing out of that ceiling.
    Defaults (``target=None, optimize=False``) preserve the original 3-heuristic-pass behaviour."""
    arr, info = load_image(image, index=index, crop=crop, center=center,
                           downscale=downscale, full=full)
    if arr.ndim == 3:                                   # detection + pads want grayscale
        arr = arr[..., :3].mean(axis=2).astype(arr.dtype)
    source = _ArraySource(arr)
    H, W = source.shape
    r = recognize(arr, method=method, dl_backend=dl_backend,
                  drop_contamination=drop_contamination)
    flakes = [np.asarray(v, float) for v in r.vertices]
    if min_side_px and min_side_px > 0:                # drop tiny spurious detections (noise /
        flakes = [v for v in flakes                    # particles the triangle fitter over-fits)
                  if float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))
                  >= float(min_side_px)]
    class_filtered = 0
    if include_classes is not None:                    # ML target gate: keep only
        from beamxplorer.electrodes import flake_classifier as _fc   # crystalline_flake
        allowed = {"crystalline_flake"} | {str(c) for c in include_classes}  # (+ opted-in)
        _model = _fc.get_model()
        _kept = [v for v in flakes
                 if _fc.classify_triangle(arr, v, _model)[0] in allowed]
        class_filtered = len(flakes) - len(_kept)
        flakes = _kept
        if verbose and class_filtered:
            print(f"class gate ({'/'.join(sorted(allowed))}): dropped "
                  f"{class_filtered} off-target flake(s)")
    ppu = float(scale_ppu)
    pads = detect_pads_in_region(source, 0, W, 0, H, pad_thresh=pad_thresh)
    route_kw = dict(pattern=pattern, pad_thresh=pad_thresh, wire_px=max(0.5, wire_um * ppu),
                    gap_px=max(1.0, gap_um * ppu), overhang_px=overhang_um * ppu,
                    wide_mult=wide_mult, n_terminals=n_terminals, timeout_s=timeout_s)
    # SEQUENTIAL commit (clean by construction). ITERATE over a few flake ORDERINGS (this is the
    # "several passes to optimize coverage") within a time budget, keeping the highest-placed
    # clean layout. Sequential beats build_electrode_layout's snapshot passes, which keep the
    # all-overlapping pass (it maximizes 'has leads', not CLEAN coverage).
    n = len(flakes)

    def _side_of(v):
        return float(np.mean([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)]))

    def _n_near(v):
        cen = v.mean(0); rr = min(max(source.shape), 2000)
        return sum(1 for p in pads
                   if float(np.hypot(*(np.asarray(p.center, float) - cen))) <= rr)
    n_near = [_n_near(v) for v in flakes]; sides = [_side_of(v) for v in flakes]
    orders = [sorted(range(n), key=lambda i: (n_near[i], -sides[i])),   # constrained + large first
              sorted(range(n), key=lambda i: -sides[i]),                # largest first
              sorted(range(n), key=lambda i: (n_near[i], sides[i]))]    # constrained + small first
    if optimize:                                       # MAX-COVERAGE: explore more orderings
        n_orders = max(int(passes), 8)                 # 3 heuristics + seeded random shuffles
        rng = np.random.default_rng(12345)             # deterministic -> reproducible coverage
        while len(orders) < n_orders:
            orders.append([int(x) for x in rng.permutation(n)])
        orders_to_run = orders
    else:                                              # original behaviour: up to 3 heuristics
        orders_to_run = orders[:max(1, min(int(passes), 3))]
    results = [{"contacts": [], "leads": [], "pads": [], "detected": [], "msg": "not placed"}
               for _ in range(n)]
    best_cnt = -1
    pass_results = _autogen_explore(source, flakes, pads, route_kw, orders_to_run, target=target,
                                    parallel=parallel, workers=workers, budget_s=budget_s)
    for res in pass_results:
        cnt = sum(1 for g in res if g and g.get("leads"))
        if cnt > best_cnt:
            best_cnt = cnt; results = res
    placed = sum(1 for g in results if g and g.get("leads"))
    clean_flags = _clean_flags(results)                # devices whose leads cross NO other device
    clean = sum(clean_flags)
    stats = {"image": info["path"].name, "flakes": len(flakes), "pads": len(pads),
             "placed": placed, "coverage": (placed / len(flakes) if flakes else 0.0),
             "clean": clean, "clean_coverage": (clean / len(flakes) if flakes else 0.0),
             "pattern": pattern, "passes": passes,
             "target": (int(target) if target else None),
             "target_met": (bool(target) and clean >= int(target)),
             "orders_tried": len(pass_results), "optimize": bool(optimize),
             "class_filtered": class_filtered,
             "include_classes": (list(include_classes) if include_classes else None)}
    if verbose:
        mode = ("target %d" % int(target)) if target else ("optimize" if optimize else "coverage")
        print("autogen [%s, %s]: %d flakes, %d pads -> %d routed (%.0f%%), %d CLEAN (%.0f%%, no "
              "cross-device overlap) over %d ordering(s)"
              % (pattern, mode, stats["flakes"], stats["pads"], placed, 100.0 * stats["coverage"],
                 clean, 100.0 * stats["clean_coverage"], stats["orders_tried"]))
        if target:
            print("  target %d: %s (%d clean device(s) placed)"
                  % (int(target), "MET" if stats["target_met"] else "NOT met", clean))
    if out:
        try:
            _autogen_overlay(arr, flakes, results, out, clean_flags=clean_flags)
            if verbose:
                print("overlay -> %s" % out)
        except Exception as e:                          # matplotlib optional / headless issues
            if verbose:
                print("overlay skipped: %s" % e)
    return stats, results


NORMAL_COLOR = "#ff3b30"        # unselected triangle
HILITE_COLOR = "#00e5ff"        # row-selected triangle
LABEL_COLOR = "#ffd400"         # triangle number
MARK_COLOR = "#ff00ff"          # fallback marker colour (no layer)
ELEC_ALPHA = 0.55               # electrode (leads/contacts/pads) transparency
MARK_SHAPES = ("circle", "rect")                 # annotation shapes (toolbar)
LAYER_PALETTE = ["#ff00ff", "#00e5ff", "#ffd400", "#39ff14", "#ff8c00",
                 "#ff3b30", "#00ff9d", "#ff77ff"]            # ByLayer colours
DEFAULT_LAYER_NAMES = ["particle-overlap", "parallel-conn", "notes"]
# Built-in, non-deletable layers that group the scene's OBJECTS by kind (visibility +
# colour swatch). Mark layers (kind "mark") are user-managed on top of these.
BUILTIN_LAYERS = [("Targets", "#ff3b30", "target"),
                  ("Electrodes", "#ffcc00", "electrode"),
                  ("Pads", "#00ffe0", "pad"),
                  ("Etch", "#d500f9", "etch"),
                  ("Alignment", "#40c4ff", "align")]


def _default_layers():
    """Built-in Targets/Electrodes/Pads layers + the default mark layers."""
    layers = []; nid = 1
    for name, color, kind in BUILTIN_LAYERS:
        layers.append({"id": nid, "name": name, "color": color, "visible": True,
                       "kind": kind}); nid += 1
    for i, nm in enumerate(DEFAULT_LAYER_NAMES):
        layers.append({"id": nid, "name": nm, "color": LAYER_PALETTE[i % len(LAYER_PALETTE)],
                       "visible": True, "kind": "mark"}); nid += 1
    return layers


def gui_pick(source=None, *, index=None, method: str = "v2", win: int = 700,
             dl_backend=None, _return_app: bool = False):
    """Open the interactive picker: an image view (left) + a side panel (right).

    Controls
    --------
    * **double-click** a flake to fit/select a triangle; **double-click an
      existing triangle again to deselect** (remove) it;
    * **hold left-click and drag** to pan; **W/A/S/D or arrow keys** to pan;
    * **mouse wheel** to zoom on the cursor (true native resolution at any zoom);
    * side panel lists each triangle (no., centroid X/Y, side length); **double-click
      a row to navigate** to that triangle; **Edit** its vertices or **Delete** it;
      plus Clear / Save PNG;
    * **Draw △** (toolbar): click three corners to add a triangle manually when one
      isn't auto-recognizable;
    * **Set scale** (toolbar): drag a line of known length, enter the real distance +
      unit (ImageJ-style) — side lengths then display in that unit instead of px.

    Memory-safe on huge maps: only the visible region is resampled per view (with a
    margin so panning is smooth), and each fit runs on a native-resolution window
    cropped around the click — the whole image is never converted to float at once.
    """
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)

    if method == "dl":
        # Deep-learning / prompt segmenter: segment a mask under the click, fit a
        # triangle to it (handles dense/overlapping/broken/irregular flakes the
        # three-line fit mis-fits). Picks the best available backend, falling back
        # to the classical grabcut prompt reference when no neural model is set.
        from beamxplorer.electrodes import recognizer as _rec

        def picker(crop, click):
            return _rec.pick_triangle(crop, click, method="dl", backend=dl_backend)
    else:
        picker = (ad.pick_triangle_by_click_v2 if method == "v2" else ad.pick_triangle)

    root = tk.Tk()
    root.withdraw()

    # 1. Resolve the image — file dialog when nothing explicit was passed.
    if source or index is not None:
        path = resolve_source(source, index=index)
    else:
        chosen = filedialog.askopenfilename(
            title="Select a chip image",
            filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff *.gif"),
                       ("All files", "*.*")])
        path = Path(chosen) if chosen else None
    if path is None or not Path(path).is_file():
        print("No image selected.", file=sys.stderr)
        root.destroy()
        return 2
    path = Path(path)

    source = open_source(path)                     # disk-backed for raw BMP
    H, W = source.shape

    root.title(f"recognize — {path.name}")
    root.configure(bg="black")
    root.geometry("1200x820")

    # ---- far left: vertical mode bar (tools stacked, not a horizontal strip) ----
    modebar = tk.Frame(root, bg="#1e1e1e"); modebar.pack(side=tk.LEFT, fill=tk.Y)

    # ---- resizable split: canvas | side panel. Drag the sash to adjust the panel
    # width (Blender-style); the canvas re-renders to fill via its <Configure> binding.
    paned = tk.PanedWindow(root, orient=tk.HORIZONTAL, sashwidth=7, sashrelief=tk.RAISED,
                           bg="#3a3a3a", bd=0, opaqueresize=False)
    paned.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ---- left: figure + matplotlib toolbar --------------------------------
    left = tk.Frame(paned, bg="black")
    fig = Figure(facecolor="black")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor("black"); ax.set_axis_off(); ax.set_aspect("equal")
    canvas = FigureCanvasTkAgg(fig, master=left)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    toolbar = NavigationToolbar2Tk(canvas, left)
    toolbar.update()
    paned.add(left, stretch="always", minsize=260)

    # ---- right: side panel (list + actions) -- draggable width via the sash -----
    panel = tk.Frame(paned, width=330, bg="#1e1e1e")
    paned.add(panel, stretch="never", minsize=200, width=330)

    # Floating panels: a pop-out button (upper-right) detaches a section into its OWN window
    # (Tk `wm manage`); closing that window re-docks it where it was. `_poppable(title, ...)`
    # returns a BODY frame to build a section into; `_pop_out_panel` floats the whole panel.
    _repack_fns = {}

    def _pop_out(w, title, repack):
        _repack_fns[str(w)] = repack

        def _dock():
            try:
                root.tk.call("wm", "forget", w._w)
            except Exception:
                pass
            repack()
        try:
            root.tk.call("wm", "manage", w._w)
            root.tk.call("wm", "title", w._w, f"recognize - {title}")
            root.tk.call("wm", "protocol", w._w, "WM_DELETE_WINDOW", w.register(_dock))
        except Exception as ex:
            _status(f"pop-out failed: {ex}")

    def _poppable(title, **packopts):
        """A collapsible/detachable section in the side panel. Returns the body frame."""
        cont = tk.Frame(panel, bg="#1e1e1e")

        def _repack():
            cont.pack(**(packopts or {"fill": tk.X}))
        hdr = tk.Frame(cont, bg="#1e1e1e"); hdr.pack(fill=tk.X)
        tk.Label(hdr, text=title, bg="#1e1e1e", fg="white",
                 font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(4, 0), pady=(4, 2))
        tk.Button(hdr, text="⇱", command=lambda: _pop_out(cont, title, _repack), bd=0,
                  bg="#2a2a2a", fg="#cccccc", activebackground="#0a84ff", padx=4).pack(
            side=tk.RIGHT, padx=4)
        body = tk.Frame(cont, bg="#1e1e1e"); body.pack(fill=tk.BOTH, expand=True)
        _repack()
        return body

    def _pop_out_panel():                          # pop out the WHOLE side panel
        def _dock():
            try:
                root.tk.call("wm", "forget", panel._w)
            except Exception:
                pass
            paned.add(panel, stretch="never", minsize=200, width=330)
        try:
            paned.forget(panel)
            root.tk.call("wm", "manage", panel._w)
            root.tk.call("wm", "title", panel._w, "recognize - controls")
            root.tk.call("wm", "geometry", panel._w, "350x820")
            root.tk.call("wm", "protocol", panel._w, "WM_DELETE_WINDOW", panel.register(_dock))
        except Exception as ex:
            _status(f"pop-out failed: {ex}")

    _phdr = tk.Frame(panel, bg="#1e1e1e"); _phdr.pack(fill=tk.X, side=tk.TOP)
    tk.Button(_phdr, text="⇱ pop out panel", command=_pop_out_panel, bd=0, bg="#2a2a2a",
              fg="#cccccc", activebackground="#0a84ff", padx=6).pack(side=tk.RIGHT, padx=4, pady=2)

    _tri_body = _poppable("Selected triangles", fill=tk.BOTH, expand=True)

    tree_wrap = tk.Frame(_tri_body, bg="#1e1e1e")
    tree_wrap.pack(fill=tk.BOTH, expand=True, padx=8)
    cols = ("num", "x", "y", "side")
    tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", selectmode="extended")
    for cid, text, wd in (("num", "No.", 44), ("x", "X", 90), ("y", "Y", 90),
                          ("side", "side(px)", 80)):
        tree.heading(cid, text=text)
        tree.column(cid, width=wd, anchor="center", stretch=True)
    vsb = ttk.Scrollbar(tree_wrap, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    vsb.pack(side=tk.RIGHT, fill=tk.Y); tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    btns = tk.Frame(_tri_body, bg="#1e1e1e"); btns.pack(fill=tk.X, padx=8, pady=8)
    status_var = tk.StringVar(value="double-click a flake to select")
    tk.Label(panel, textvariable=status_var, bg="#1e1e1e", fg="#9cdcfe",
             anchor="w", justify="left", wraplength=310).pack(side=tk.BOTTOM, fill=tk.X,
                                                               padx=8, pady=(0, 8))

    def _status(msg):
        status_var.set(f"{msg}   ({len(state['tris'])} total)")
        try:                                       # console may be non-UTF8 (e.g. GBK)
            print(msg)
        except UnicodeEncodeError:
            enc = sys.stdout.encoding or "ascii"
            print(msg.encode(enc, "replace").decode(enc, "replace"))

    # ---- smooth dynamic-resolution display --------------------------------
    # A static low-res overview sits behind a high-res detail layer that covers
    # only the current viewport. On pan/zoom we repaint immediately (the base
    # shows through any gap) and re-read the detail at SCREEN resolution shortly
    # after motion settles (debounced) — so interaction stays fluid and snaps
    # sharp when you stop.
    OVERSAMPLE = 1.5                   # detail rendered above screen res (sharper; the read is
    #                                    threaded now, so a bigger read doesn't stall the UI)
    MARGIN = 0.6                       # detail buffer covers viewport +/- 60%
    RESAMPLE_MS = 45                   # debounce before the (background) sharpening re-read
    NAV_SETTLE_MS = 90                 # after pan/zoom stops -> one crisp full redraw
    base_step = max(1, int(np.ceil(max(W, H) / 1000)))
    base_data = source.region(0, W, 0, H, base_step)
    ax.imshow(base_data, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0),
              interpolation="bilinear", zorder=0)
    im_artist = ax.imshow(base_data, cmap="gray", vmin=0, vmax=255,
                          extent=(0, W, H, 0), interpolation="nearest", zorder=1)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)

    def _make_nav_full(src, w, h):
        """Whole-image RGBA bitmap (~2200 px on the long side) that the fast pan/zoom blit
        NEAREST-resamples. Higher-res than the matplotlib base so the moving preview stays
        reasonably sharp; the resample cost is output-bound so this doesn't slow blitting."""
        st_ = max(1, int(np.ceil(max(w, h) / 2200)))
        g = src.region(0, w, 0, h, st_)
        return np.dstack([g, g, g, np.full(g.shape, 255, np.uint8)]).astype(np.uint8)

    state = {"tris": [], "next": 1, "buf": None, "rendering": False, "suspend": False,
             "vdrag": None, "edrag": None, "elec_handles": None, "elec_route": None,
             "nav_after": None, "nav_full": _make_nav_full(source, W, H),
             "pan": None, "mpan": None, "mode": None, "draw_pts": [], "draw_art": None,
             "connect": None, "connect_art": None,
             "marks": [], "mark_art": [], "mdrag": None, "scalebar": None,
             "pad_art": [], "ss_art": [], "ss_result": None, "ss_mode": "uniform",
             "align_polys": [], "align_art": [],
             "mark_shape": "circle",
             "active_layer": len(BUILTIN_LAYERS) + 1,          # first mark layer
             "layer_next": len(BUILTIN_LAYERS) + len(DEFAULT_LAYER_NAMES) + 1,
             "layers": _default_layers(),
             "scale_pts": [], "scale_end": None, "scale_art": None, "after_id": None,
             "scale": {"ppu": 1.97, "unit": "µm"},        # default test calibration
             "elec_params": {"overhang_um": 7.0, "wire_um": 1.0, "gap_um": 1.0,
                             "wide_mult": 10.0, "pad_thresh": 0.85, "timeout_s": 10.0,
                             "n_terminals": 4, "elec_rot_deg": 0.0, "etch_shorts": 1.0,
                             "avoid_particles": 0.0, "hall_pairs": 2,
                             "chan_w_um": 0.0, "hall_spacing_um": 5.0}}

    def _screen_target():
        try:
            bb = ax.get_window_extent(); s = max(bb.width, bb.height)
        except Exception:
            s = 0
        return s * OVERSAMPLE if s > 50 else 1200.0

    def _view_px():
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        x0 = max(0, int(np.floor(x0))); x1 = min(W, int(np.ceil(x1)))
        y0 = max(0, int(np.floor(y0))); y1 = min(H, int(np.ceil(y1)))
        return x0, x1, y0, y1

    def _need_step(x0, x1, y0, y1):
        return max(1, int(np.ceil(max(x1 - x0, y1 - y0) / _screen_target())))

    def _do_resample(sync=True):
        """Read the detail layer for the current viewport (+margin) at screen resolution.
        The expensive step (disk read + downscale). ``sync=True`` reads on the calling
        (main) thread -- used for the first paint and headless tests. ``sync=False`` reads in
        a BACKGROUND THREAD and applies the result on the main thread via ``root.after`` so
        interactive pan/zoom never blocks the UI (smoother, and uses a spare core); a
        staleness token discards a read the view has already moved past."""
        import threading
        state["after_id"] = None
        x0, x1, y0, y1 = _view_px()
        if x1 <= x0 or y1 <= y0:
            return
        step = _need_step(x0, x1, y0, y1)
        mx = int((x1 - x0) * MARGIN); my = int((y1 - y0) * MARGIN)
        bx0 = max(0, x0 - mx); bx1 = min(W, x1 + mx)
        by0 = max(0, y0 - my); by1 = min(H, y1 + my)
        src = source                               # capture (load_source may swap it)
        token = state.get("rs_token", 0) + 1
        state["rs_token"] = token

        def _apply(sub):
            if not sync and state.get("rs_token") != token:
                return                             # a newer resample superseded this one
            state["suspend"] = True                # set_extent must not refire callbacks
            im_artist.set_data(sub)
            im_artist.set_extent((bx0, bx0 + sub.shape[1] * step,
                                  by0 + sub.shape[0] * step, by0))
            state["suspend"] = False
            state["buf"] = {"x0": bx0, "x1": bx1, "y0": by0, "y1": by1, "step": step}
            canvas.draw_idle()

        if sync:
            _apply(src.region(bx0, bx1, by0, by1, step))
            return

        def _worker():
            try:
                sub = src.region(bx0, bx1, by0, by1, step)
            except Exception:
                return
            try:
                root.after(0, lambda: _apply(sub))   # apply on the Tk main thread
            except Exception:
                pass
        threading.Thread(target=_worker, daemon=True, name="resample").start()

    def _schedule_resample():
        if state["after_id"] is not None:
            try:
                root.after_cancel(state["after_id"])
            except Exception:
                pass
        state["after_id"] = root.after(RESAMPLE_MS, lambda: _do_resample(sync=False))

    # ---- Google-Maps-style scalebar (lower-right, rescales with zoom) ------
    def _nice_round(v):
        """Round a distance to the nearest 1/2/5 x 10^k (scalebar 'nice' length)."""
        if not np.isfinite(v) or v <= 0:
            return 1.0
        exp = np.floor(np.log10(v)); base = v / (10.0 ** exp)
        nb = 1 if base < 1.5 else 2 if base < 3.5 else 5 if base < 7.5 else 10
        return nb * (10.0 ** exp)

    def _fmt_scale(v, unit):
        if unit == "µm" and v >= 1000:
            return f"{v / 1000:g} mm"
        return f"{v:g} {unit}"

    def _update_scalebar():
        """Redraw the lower-right scalebar for the current zoom: pick a 'nice'
        round distance ~1/5 of the view wide, draw the bar in axes-fraction coords
        (so it stays put) and label it in the calibrated unit."""
        sc = state.get("scale")
        ppu = sc["ppu"] if sc else 1.0             # pixels per unit
        unit = sc["unit"] if sc else "px"
        x0, x1 = sorted(ax.get_xlim())
        view_w = x1 - x0
        if view_w <= 0:
            return
        nice = _nice_round(0.18 * view_w / ppu)    # round distance, in units
        frac = (nice * ppu) / view_w               # bar length / axes width
        if not np.isfinite(frac) or frac <= 0:
            return
        frac = min(frac, 0.6)
        xr = 0.975; xl = xr - frac; yb = 0.05; cap = 0.014
        bx = [xl, xr, np.nan, xl, xl, np.nan, xr, xr]   # bar + two end caps
        by = [yb, yb, np.nan, yb, yb + cap, np.nan, yb, yb + cap]
        label = _fmt_scale(nice, unit)
        sb = state.get("scalebar")
        if sb is None:
            shadow = Line2D(bx, by, transform=ax.transAxes, color="black",
                            lw=4.5, solid_capstyle="round", zorder=30, clip_on=False)
            main = Line2D(bx, by, transform=ax.transAxes, color="white",
                          lw=2.2, solid_capstyle="round", zorder=31, clip_on=False)
            ax.add_artist(shadow); ax.add_artist(main)   # add_artist: no datalim change
            txt = ax.text((xl + xr) / 2, yb + cap + 0.012, label,
                          transform=ax.transAxes, color="white", fontsize=9,
                          ha="center", va="bottom", zorder=31, clip_on=False)
            txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="black")])
            state["scalebar"] = {"shadow": shadow, "main": main, "text": txt}
        else:
            sb["shadow"].set_data(bx, by); sb["main"].set_data(bx, by)
            sb["text"].set_position(((xl + xr) / 2, yb + cap + 0.012))
            sb["text"].set_text(label)
        canvas.draw_idle()

    def render_view(*_):
        """Cheap on every view change: repaint immediately; re-read the detail
        only when the viewport needs finer/uncached pixels, debounced so bursts
        of pan/zoom events coalesce into a single read (→ smooth)."""
        if state["suspend"]:
            return
        _update_scalebar()                         # keep the scalebar in sync w/ zoom
        b = state["buf"]
        if b is None:
            _do_resample(); return
        x0, x1, y0, y1 = _view_px()
        if x1 <= x0 or y1 <= y0:
            return
        step = _need_step(x0, x1, y0, y1)
        covered = (x0 >= b["x0"] and x1 <= b["x1"]
                   and y0 >= b["y0"] and y1 <= b["y1"])
        if covered and step >= b["step"]:
            canvas.draw_idle()                     # buffer already sharp enough
            return
        canvas.draw_idle()                         # show base + current detail now
        _schedule_resample()                       # ...sharpen once motion settles

    ax.callbacks.connect("xlim_changed", render_view)
    ax.callbacks.connect("ylim_changed", render_view)

    # ---- 60fps interactive pan/zoom: resample the whole-image bitmap ourselves ----
    # A full matplotlib redraw of the two imshow layers is ~70 ms (~14 fps) -- too slow. Instead,
    # while the user pans/zooms we NEAREST-resample the always-available whole-image low-res
    # bitmap (``nav_full``) straight into the Agg buffer with pure numpy (a few ms), draw the
    # vector overlays on top, and blit -- then one crisp full redraw when motion settles.
    # This ALWAYS shows real image content (no black holes; the only black is the correct
    # aspect='equal' letterbox) and moves the overlays with it. Robust + fast at any window size.
    def _nav_blit():
        full = state.get("nav_full")
        if full is None:
            return False
        cx0, cx1 = ax.get_xlim(); cy0, cy1 = ax.get_ylim()
        vw = abs(cx1 - cx0); vh = abs(cy0 - cy1)
        if vw < 1e-9 or vh < 1e-9:
            return False
        try:
            buf = np.asarray(canvas.get_renderer().buffer_rgba())
            Hc, Wc = buf.shape[:2]
            Hs, Ws = full.shape[:2]
            # aspect='equal' box: the data is drawn in a centred sub-box (letterboxed). Compute
            # it directly so the blit lands EXACTLY where the real render does.
            scale = min(Wc / vw, Hc / vh)
            bw = max(1, int(round(vw * scale))); bh = max(1, int(round(vh * scale)))
            c0 = max(0, (Wc - bw) // 2); r0 = max(0, (Hc - bh) // 2)
            c1 = min(Wc, c0 + bw); r1 = min(Hc, r0 + bh)
            bw = c1 - c0; bh = r1 - r0
            if bw <= 0 or bh <= 0:
                return False
            # NEAREST source indices for each box pixel (pure numpy -> fast). col c of the box
            # -> data_x = cx0 + c/bw*(cx1-cx0) -> nav_full col = data_x/W*Ws.
            cols = ((cx0 + (np.arange(bw) + 0.5) / bw * (cx1 - cx0)) / float(W) * Ws).astype(np.intp)
            rows = ((cy1 + (np.arange(bh) + 0.5) / bh * (cy0 - cy1)) / float(H) * Hs).astype(np.intp)
            vc = (cols >= 0) & (cols < Ws); vr = (rows >= 0) & (rows < Hs)
            tile = full[np.clip(rows, 0, Hs - 1)[:, None], np.clip(cols, 0, Ws - 1)[None, :]]
            if not vr.all() or not vc.all():           # blacken pixels off the image
                tile = tile.copy()
                tile[~vr, :] = (0, 0, 0, 255); tile[:, ~vc] = (0, 0, 0, 255)
            buf[r0:r1, c0:c1] = tile                    # image in the aspect box
            if r0 > 0:                                  # black ONLY the letterbox margins
                buf[:r0] = (0, 0, 0, 255)
            if r1 < Hc:
                buf[r1:] = (0, 0, 0, 255)
            if c0 > 0:
                buf[r0:r1, :c0] = (0, 0, 0, 255)
            if c1 < Wc:
                buf[r0:r1, c1:] = (0, 0, 0, 255)
            # overlays (triangles / electrodes / marks / scalebar) on top, at the current view
            try:
                rnd = canvas.get_renderer()
                for art in (list(ax.lines) + list(ax.texts) + list(ax.patches)
                            + list(ax.collections)):
                    if art.get_visible():
                        art.draw(rnd)
            except Exception:
                pass
            canvas.blit(ax.bbox)
            return True
        except Exception:
            return False

    def _nav_settle():
        state["nav_after"] = None
        render_view()                              # crisp full redraw + detail re-sample

    def _schedule_settle():
        aid = state.get("nav_after")
        if aid is not None:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
        state["nav_after"] = root.after(NAV_SETTLE_MS, _nav_settle)

    def apply_view(nx0, nx1, ny0, ny1, fast=False):
        """Set new limits, ignoring moves fully off the image. ``fast=True`` (interactive
        pan/zoom) previews via an affine-blit of the cached frame + a debounced crisp
        settle; otherwise it does a normal full redraw."""
        if min(nx0, nx1) >= W or max(nx0, nx1) <= 0:
            nx0, nx1 = ax.get_xlim()
        if min(ny0, ny1) >= H or max(ny0, ny1) <= 0:
            ny0, ny1 = ax.get_ylim()
        state["suspend"] = True                    # coalesce x+y into one render
        ax.set_xlim(nx0, nx1); ax.set_ylim(ny0, ny1)
        state["suspend"] = False
        if fast and _nav_blit():                   # fast preview + sharpen when motion stops
            _schedule_settle()
        else:
            render_view()

    _do_resample()                                 # initial sharp render
    _update_scalebar()                             # paint the scalebar once up front

    # ---- triangle model (image artists <-> side-panel rows) ---------------
    def _find(tid):
        return next((t for t in state["tris"] if t["id"] == tid), None)

    def _row_values(t):
        c, side, _ = _tri_metrics(t["v"])
        sc = state["scale"]
        side_disp = round(side / sc["ppu"], 2) if sc else int(round(side))
        return (t["id"], int(round(c[0])), int(round(c[1])), side_disp)

    def _draw_artists(t):
        v = t["v"]; vc = np.vstack([v, v[0]])
        (t["line"],) = ax.plot(vc[:, 0], vc[:, 1], color=NORMAL_COLOR, lw=1.5, zorder=5)
        (t["pts"],) = ax.plot(v[:, 0], v[:, 1], color=NORMAL_COLOR, marker=".",
                              ls="", ms=8, zorder=6)
        c = v.mean(0)
        t["label"] = ax.text(c[0], c[1], str(t["id"]), color=LABEL_COLOR, fontsize=8,
                             ha="center", va="center", zorder=7)
        vis = _kind_visible("target")              # respect the Targets layer
        for k in ("line", "pts", "label"):
            t[k].set_visible(vis)

    def add_triangle(v):
        tid = state["next"]; state["next"] += 1
        t = {"id": tid, "v": np.asarray(v, float), "elec": [],
             "eparams": None, "epattern": None}      # None -> use global defaults
        _draw_artists(t)
        state["tris"].append(t)
        tree.insert("", "end", iid=str(tid), values=_row_values(t))
        tree.selection_set(str(tid)); on_tree_select()   # auto-select for convenience
        _refresh_layers()                                # Targets count
        canvas.draw_idle(); _status(f"selected #{tid}")
        return t

    def remove_triangle(tid):
        t = _find(tid)
        if t is None:
            return
        for art in t.get("elec") or []:
            art.remove()
        for k in ("line", "pts", "label"):
            if t.get(k) is not None:
                t[k].remove()
        state["tris"].remove(t)
        if tree.exists(str(tid)):
            tree.delete(str(tid))
        _refresh_layers()                                # Targets/Electrodes counts
        canvas.draw_idle(); _status(f"deleted #{tid}")

    def set_vertices(tid, new_v, quiet=False):
        """Replace a triangle's vertices (Edit dialog or live vertex drag)."""
        t = _find(tid)
        if t is None:
            return
        t["v"] = np.asarray(new_v, float).reshape(3, 2)
        v = t["v"]; vc = np.vstack([v, v[0]])
        t["line"].set_data(vc[:, 0], vc[:, 1])
        t["pts"].set_data(v[:, 0], v[:, 1])
        t["label"].set_position(tuple(v.mean(0)))
        tree.item(str(tid), values=_row_values(t))
        canvas.draw_idle()
        if not quiet:
            _status(f"edited #{tid}")

    def clear_all():
        for t in list(state["tris"]):
            for art in t.get("elec") or []:
                art.remove()
            for k in ("line", "pts", "label"):
                if t.get(k) is not None:
                    t[k].remove()
        state["tris"].clear()
        for iid in tree.get_children():
            tree.delete(iid)
        canvas.draw_idle(); _status("cleared all")

    def load_source(new_path):
        """Load a DIFFERENT image into the same window: clears the scene, swaps the source
        + all its closures (nonlocal), rebuilds the base/detail layers, and resets the view
        to the new image. Returns True on success."""
        nonlocal source, path, H, W, im_artist
        try:
            new_src = open_source(new_path)
        except Exception as ex:                        # noqa: BLE001
            messagebox.showerror("Load image", f"Could not open:\n{new_path}\n\n{ex}")
            return False
        clear_all()                                    # triangles + electrodes + tree
        _clear_pads(); _clear_ss()
        for a in state.get("mark_art", []):
            try:
                a.remove()
            except Exception:
                pass
        state["marks"] = []; state["mark_art"] = []
        state["buf"] = None; state["vdrag"] = None; state["edrag"] = None
        state["elec_handles"] = None; state["elec_route"] = None   # ax.clear() drops them
        ax.clear(); ax.set_facecolor("black"); ax.set_axis_off(); ax.set_aspect("equal")
        source = new_src; path = Path(new_path); H, W = source.shape
        bstep = max(1, int(np.ceil(max(W, H) / 1000)))
        bdata = source.region(0, W, 0, H, bstep)
        state["nav_full"] = _make_nav_full(source, W, H)   # whole-image RGBA for the fast blit
        ax.imshow(bdata, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0),
                  interpolation="bilinear", zorder=0)
        im_artist = ax.imshow(bdata, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0),
                              interpolation="nearest", zorder=1)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        root.title(f"recognize — {path.name}")
        _refresh_layers()
        _do_resample()
        try:
            _update_scalebar()
        except Exception:
            pass
        canvas.draw_idle()
        _status(f"loaded {path.name}  ({W}x{H})")
        return True

    def load_image_dialog(_=None):
        """Toolbar 'Load image' / Ctrl+O: pick an image file and load it into the window."""
        from tkinter import filedialog
        chosen = filedialog.askopenfilename(
            title="Load image", initialdir=str(path.parent) if path else ".",
            filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff"),
                       ("All files", "*.*")])
        if chosen:
            load_source(chosen)

    def on_tree_select(_e=None):
        sel = {int(i) for i in tree.selection()}
        for t in state["tris"]:
            on = t["id"] in sel
            t["line"].set_color(HILITE_COLOR if on else NORMAL_COLOR)
            t["line"].set_linewidth(2.6 if on else 1.5)
            t["pts"].set_color(HILITE_COLOR if on else NORMAL_COLOR)
        canvas.draw_idle()

    tree.bind("<<TreeviewSelect>>", on_tree_select)

    def navigate_to(tid):
        """Center + zoom the view on triangle ``tid`` (double-click a row)."""
        t = _find(tid)
        if t is None:
            return
        v = t["v"]; c = v.mean(0)
        span = max(float(np.ptp(v[:, 0])), float(np.ptp(v[:, 1])), 50.0)
        half = span * 2.0
        apply_view(c[0] - half, c[0] + half, c[1] + half, c[1] - half)
        tree.selection_set(str(tid)); on_tree_select()
        _status(f"navigated to #{tid}")

    def navigate_from_tree(_e=None):
        sel = tree.selection()
        if sel:
            navigate_to(int(sel[0]))

    # ---- selection / deselection on the image -----------------------------
    def fit_or_toggle(cx, cy):
        cx = int(round(cx)); cy = int(round(cy))
        if not (0 <= cx < W and 0 <= cy < H):
            return ("oob", None)
        for t in reversed(state["tris"]):          # already selected? -> deselect
            if _point_in_triangle((cx, cy), t["v"]):
                rid = t["id"]; remove_triangle(rid)
                return ("removed", rid)
        c1 = max(0, cx - win); c2 = min(W, cx + win)
        r1 = max(0, cy - win); r2 = min(H, cy + win)
        crop = source.region(c1, c2, r1, r2, 1).astype(np.float64) / 255.0
        t0 = time.time()
        v_local = picker(crop, (cx - c1, cy - r1))
        dt = time.time() - t0
        if v_local is None:
            _status(f"no triangle here ({dt:.2f}s)")
            return ("miss", None)
        v = np.asarray(v_local, float) + np.array([c1, r1], float)
        t = add_triangle(v)
        return ("added", t["id"])

    # ---- scale calibration (ImageJ-style "Set Scale") ---------------------
    def _refresh_scale_display():
        sc = state["scale"]
        unit = sc["unit"] if sc else "px"
        tree.heading("side", text=f"side({unit})")
        for t in state["tris"]:
            tree.item(str(t["id"]), values=_row_values(t))

    _refresh_scale_display()                        # show the default-scale unit (µm)

    _UNIT_ALIASES = {"um": "µm", "micron": "µm", "microns": "µm",
                     "micrometer": "µm", "micrometre": "µm", "micrometers": "µm"}

    def apply_scale(dist_px, known, unit):
        """Calibrate pixels->unit from a reference line ``dist_px`` px long that the
        user says is ``known`` ``unit`` long. Matches ImageJ "Set Scale": stored
        units/pixel = known / dist_px, so length_in_unit = length_px * known / dist_px
        (kept here as ppu = dist_px / known, the dialog's pixels-per-unit readout).
        Assumes square pixels (aspect ratio 1). ``known`` <= 0 resets to pixels."""
        unit = (unit or "").strip()
        unit = _UNIT_ALIASES.get(unit.lower(), unit or "unit")
        if known and known > 0:
            state["scale"] = {"ppu": dist_px / known, "unit": unit}
            _status(f"scale: {dist_px:.1f}px = {known:g} {unit} "
                    f"({state['scale']['ppu']:.4g} px/{unit})")
        else:
            state["scale"] = None
            _status("scale reset to pixels")
        _refresh_scale_display()
        _update_scalebar()                         # bar reflects the new calibration

    # ---- manual-draw + scale-line preview helpers -------------------------
    def _clear_draw():
        state["draw_pts"] = []
        if state["draw_art"] is not None:
            state["draw_art"].remove(); state["draw_art"] = None
        canvas.draw_idle()

    def _draw_preview(x, y):
        pts = state["draw_pts"]
        if not pts:
            return
        seq = pts + ([(x, y)] if x is not None else [])
        xs = [p[0] for p in seq]; ys = [p[1] for p in seq]
        if state["draw_art"] is None:
            (state["draw_art"],) = ax.plot(xs, ys, color=HILITE_COLOR, lw=1.2,
                                           marker="+", zorder=8)
        else:
            state["draw_art"].set_data(xs, ys)
        canvas.draw_idle()

    def _draw_add_point(x, y):
        if x is None:
            return
        state["draw_pts"].append((float(x), float(y)))
        n = len(state["draw_pts"])
        if n >= 3:
            v = np.array(state["draw_pts"][:3], float)
            _clear_draw(); set_mode(None); add_triangle(v)
        else:
            _draw_preview(x, y)
            _status(f"draw: click corner {n + 1} of 3")

    def _clear_scale():
        state["scale_pts"] = []; state["scale_end"] = None
        if state["scale_art"] is not None:
            state["scale_art"].remove(); state["scale_art"] = None
        canvas.draw_idle()

    def _scale_preview(x, y):
        if not state["scale_pts"] or x is None:
            return
        state["scale_end"] = (float(x), float(y))
        p0 = state["scale_pts"][0]
        if state["scale_art"] is None:
            (state["scale_art"],) = ax.plot([p0[0], x], [p0[1], y], color="#39ff14",
                                            lw=1.5, marker="o", ms=4, zorder=8)
        else:
            state["scale_art"].set_data([p0[0], x], [p0[1], y])
        canvas.draw_idle()

    def _scale_finalize():
        pts = state["scale_pts"]; end = state["scale_end"]
        if not pts or end is None:
            _clear_scale(); return
        p0 = np.array(pts[0], float); p1 = np.array(end, float)
        dist_px = float(np.hypot(*(p1 - p0)))
        _clear_scale(); set_mode(None)
        if dist_px < 2:
            _status("scale line too short — drag a longer reference line")
            return
        dlg = tk.Toplevel(root); dlg.title("Set scale")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        tk.Label(dlg, text=f"Distance in pixels:  {dist_px:.2f}", bg="#1e1e1e",
                 fg="white").grid(row=0, column=0, columnspan=2, padx=8, pady=(8, 4))
        tk.Label(dlg, text="Known distance:", bg="#1e1e1e", fg="white").grid(
            row=1, column=0, sticky="e", padx=6, pady=3)
        e_known = tk.Entry(dlg, width=12); e_known.insert(0, "1.0")
        e_known.grid(row=1, column=1, padx=6)
        tk.Label(dlg, text="Unit of length:", bg="#1e1e1e", fg="white").grid(
            row=2, column=0, sticky="e", padx=6, pady=3)
        e_unit = tk.Entry(dlg, width=12); e_unit.insert(0, "um")
        e_unit.grid(row=2, column=1, padx=6)

        def ok():
            try:
                known = float(e_known.get())
            except ValueError:
                messagebox.showerror("Set scale", "Known distance must be a number.")
                return
            apply_scale(dist_px, known, e_unit.get().strip())
            dlg.destroy()

        tk.Button(dlg, text="OK", command=ok).grid(row=3, column=0, pady=8)
        tk.Button(dlg, text="Cancel", command=dlg.destroy).grid(row=3, column=1, pady=8)
        e_known.focus_set()

    # ---- layers (AutoCAD-style) + annotation markers (Mark tool) ----------
    # A marker is a dashed, UNFILLED object {shape,...} classed into a LAYER. The
    # layer carries colour + visibility; a marker draws ByLayer and hides when its
    # layer is hidden. Shapes: circle | rect (toolbar "Shape"). Click empty space
    # to create + drag out the size; drag the body to move, an edge to resize,
    # right-click to remove. Markers scale with zoom and export with "Save view".
    def _layer(lid):
        return next((L for L in state["layers"] if L["id"] == lid), None)

    def _active_layer():                           # for MARKS: fall back to a mark layer
        lay = _layer(state["active_layer"])
        if lay is not None and lay.get("kind", "mark") == "mark":
            return lay
        return next((L for L in state["layers"] if L.get("kind", "mark") == "mark"), None)

    def _kind_layer(kind):
        return next((L for L in state["layers"] if L.get("kind") == kind), None)

    def _kind_visible(kind):                       # visibility for a NEW artist of this kind
        L = _kind_layer(kind)
        return L["visible"] if L else True

    def _apply_layer_vis():
        """Push the built-in layer visibilities onto the existing triangle / electrode /
        pad artists (marks are handled by _redraw_marks)."""
        tv, ev, pv = _kind_visible("target"), _kind_visible("electrode"), _kind_visible("pad")
        xv = _kind_visible("etch"); av = _kind_visible("align")
        for t in state["tris"]:
            for k in ("line", "pts", "label"):
                if t.get(k) is not None:
                    t[k].set_visible(tv)
            for a in (t.get("elec") or []):
                a.set_visible(ev)
            for a in (t.get("etch_art") or []):
                a.set_visible(xv)
        for a in state.get("pad_art", []):
            a.set_visible(pv)
        for a in state.get("align_art", []):
            a.set_visible(av)
        canvas.draw_idle()

    def _layer_count(L):
        k = L.get("kind", "mark")
        if k == "target":
            return len(state["tris"])
        if k == "electrode":
            return sum(1 for t in state["tris"] if t.get("elec_geom"))
        if k == "pad":
            return len(state.get("pad_art", []))
        if k == "etch":
            return sum(len((t.get("elec_geom") or {}).get("etch") or [])
                       for t in state["tris"])
        if k == "align":
            return len(state.get("align_polys", []))
        return sum(1 for m in state["marks"] if m.get("layer") == L["id"])

    def _default_mark_r():
        x0, x1 = ax.get_xlim()
        return max(1.0, 0.04 * abs(x1 - x0))       # ~4% of the current view width

    def _refresh_layers():
        lt = state.get("layer_tree")
        if lt is None:
            return
        for iid in lt.get_children():
            lt.delete(iid)
        for L in state["layers"]:
            tag = f"col{L['id']}"
            lt.tag_configure(tag, foreground=L["color"])
            lt.insert("", "end", iid=str(L["id"]), tags=(tag,),
                      values=(L["name"], "shown" if L["visible"] else "hidden", _layer_count(L)))
        if _layer(state["active_layer"]) is not None:
            lt.selection_set(str(state["active_layer"])); lt.see(str(state["active_layer"]))

    def _redraw_marks():
        for art in state["mark_art"]:
            art.remove()
        state["mark_art"] = []
        for i, m in enumerate(state["marks"], 1):
            lay = _layer(m.get("layer"))
            if lay is not None and not lay["visible"]:
                continue                           # hidden layer -> don't draw
            col = lay["color"] if lay else MARK_COLOR
            if m["shape"] == "rect":
                patch = Rectangle((m["x"], m["y"]), m["w"], m["h"], fill=False,
                                  edgecolor=col, lw=1.8, ls="--", zorder=20)
                lx, ly = m["x"], m["y"]
            else:
                patch = Circle((m["x"], m["y"]), m["r"], fill=False,
                               edgecolor=col, lw=1.8, ls="--", zorder=20)
                lx, ly = m["x"], m["y"] - m["r"]
            ax.add_patch(patch)
            txt = ax.text(lx, ly, str(i), color=col, fontsize=8, fontweight="bold",
                          ha="left", va="bottom", zorder=21)
            state["mark_art"] += [patch, txt]
        canvas.draw_idle()

    def _mark_zone(m, x, y, tol):
        """'edge' (resize band), 'body' (inside), or None for one marker."""
        if m["shape"] == "rect":
            X, Y, Wd, Ht = m["x"], m["y"], m["w"], m["h"]
            if not (X - tol <= x <= X + Wd + tol and Y - tol <= y <= Y + Ht + tol):
                return None
            inner = (X + tol <= x <= X + Wd - tol and Y + tol <= y <= Y + Ht - tol)
            return "body" if inner else "edge"
        d = float(np.hypot(m["x"] - x, m["y"] - y))
        if d <= m["r"] + tol:
            return "edge" if abs(d - m["r"]) <= tol else "body"
        return None

    def _mark_hit(x, y):
        """(index, zone) of the topmost VISIBLE marker under (x,y)."""
        if x is None or not state["marks"]:
            return None, None
        bb = ax.get_window_extent(); xs = ax.get_xlim()
        tol = 8 * (max(xs) - min(xs)) / max(bb.width, 1)   # ~8 screen px band
        for i in range(len(state["marks"]) - 1, -1, -1):
            m = state["marks"][i]
            lay = _layer(m.get("layer"))
            if lay is not None and not lay["visible"]:
                continue
            z = _mark_zone(m, x, y, tol)
            if z is not None:
                return i, z
        return None, None

    def _add_mark(x, y, r=None, shape=None, layer=None):
        """Append a finished marker (click path + headless tests)."""
        if x is None:
            return None
        shp = shape or state.get("mark_shape", "circle")
        lid = layer if layer is not None else state["active_layer"]
        rr = float(r) if r else _default_mark_r()
        if shp == "rect":
            m = {"shape": "rect", "x": float(x) - rr, "y": float(y) - rr,
                 "w": 2 * rr, "h": 2 * rr, "layer": lid}
        else:
            m = {"shape": "circle", "x": float(x), "y": float(y), "r": rr, "layer": lid}
        state["marks"].append(m)
        _redraw_marks(); _refresh_layers()
        return len(state["marks"]) - 1

    def _begin_resize(idx, x, y):
        m = state["marks"][idx]
        if m["shape"] == "rect":                   # anchor = corner opposite cursor
            cs = [(m["x"], m["y"]), (m["x"] + m["w"], m["y"]),
                  (m["x"], m["y"] + m["h"]), (m["x"] + m["w"], m["y"] + m["h"])]
            ci = min(range(4), key=lambda k: np.hypot(cs[k][0] - x, cs[k][1] - y))
            state["mdrag"] = {"idx": idx, "kind": "resize", "anchor": cs[3 - ci],
                              "created": False, "snapshot": dict(m)}
        else:
            state["mdrag"] = {"idx": idx, "kind": "resize",
                              "created": False, "snapshot": dict(m)}

    def _mark_press(event):
        """Left-click on empty space creates a marker (active shape + layer) and
        sizes it; left-click a marker moves/resizes it; right-click removes it."""
        if event.xdata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        idx, zone = _mark_hit(x, y)
        if event.button == 3:                      # right-click = delete
            if idx is not None:
                state["marks"].pop(idx); _redraw_marks(); _refresh_layers()
                _status(f"removed marker; {len(state['marks'])} left")
            return
        if event.button != 1:
            return
        if idx is None:                            # create on the active layer + size
            shp = state.get("mark_shape", "circle"); lid = state["active_layer"]
            if shp == "rect":
                state["marks"].append({"shape": "rect", "x": x, "y": y,
                                       "w": 1.0, "h": 1.0, "layer": lid})
                state["mdrag"] = {"idx": len(state["marks"]) - 1, "kind": "resize",
                                  "anchor": (x, y), "created": True}
            else:
                state["marks"].append({"shape": "circle", "x": x, "y": y,
                                       "r": 1.0, "layer": lid})
                state["mdrag"] = {"idx": len(state["marks"]) - 1, "kind": "resize",
                                  "created": True}
            lay = _active_layer()
            _redraw_marks(); _refresh_layers()
            _status(f"{shp} marker {len(state['marks'])} on layer "
                    f"'{lay['name'] if lay else '?'}' - drag to size; body=move, "
                    f"edge=resize, right-click=remove")
        elif zone == "edge":
            _begin_resize(idx, x, y)
        else:
            m = state["marks"][idx]
            state["mdrag"] = {"idx": idx, "kind": "move",
                              "dx": m["x"] - x, "dy": m["y"] - y,
                              "created": False, "snapshot": dict(m)}

    def _mark_motion(event):
        md = state.get("mdrag")
        if md is None or event.xdata is None:
            return
        if not (0 <= md["idx"] < len(state["marks"])):
            state["mdrag"] = None; return
        m = state["marks"][md["idx"]]
        x, y = float(event.xdata), float(event.ydata)
        if md["kind"] == "move":
            m["x"] = x + md["dx"]; m["y"] = y + md["dy"]
        elif m["shape"] == "rect":                 # resize from the fixed anchor corner
            ax_, ay_ = md["anchor"]
            m["x"] = min(ax_, x); m["y"] = min(ay_, y)
            m["w"] = max(1.0, abs(x - ax_)); m["h"] = max(1.0, abs(y - ay_))
        else:
            m["r"] = max(1.0, float(np.hypot(m["x"] - x, m["y"] - y)))
        _redraw_marks()

    def _mark_release():
        md = state.get("mdrag"); state["mdrag"] = None
        if md is None or not (0 <= md["idx"] < len(state["marks"])):
            return
        m = state["marks"][md["idx"]]
        if m["shape"] == "rect" and (m["w"] < 2.0 or m["h"] < 2.0):
            r = _default_mark_r()                  # a bare click -> default square
            m["x"] -= r; m["y"] -= r; m["w"] = 2 * r; m["h"] = 2 * r; _redraw_marks()
        elif m["shape"] == "circle" and m["r"] < 2.0:
            m["r"] = _default_mark_r(); _redraw_marks()

    def _cancel_mark_drag():
        """Esc while drawing/dragging a marker: discard a just-created one, or
        revert a move/resize to where it started."""
        md = state.get("mdrag")
        if md is None:
            return
        state["mdrag"] = None
        idx = md["idx"]
        if md.get("created"):
            if 0 <= idx < len(state["marks"]):
                state["marks"].pop(idx)
            _status("cancelled new marker")
        elif "snapshot" in md and 0 <= idx < len(state["marks"]):
            state["marks"][idx] = md["snapshot"]   # revert the move/resize
            _status("reverted marker drag")
        _redraw_marks(); _refresh_layers()

    def clear_marks():
        state["marks"] = []
        _redraw_marks(); _refresh_layers()
        _status("cleared all markers")

    # ---- layer management (AutoCAD-like) ----------------------------------
    def new_layer(name=None, color=None):          # user layers are always MARK layers
        lid = state["layer_next"]; state["layer_next"] += 1
        color = color or LAYER_PALETTE[(lid - 1) % len(LAYER_PALETTE)]
        name = name or f"layer {lid}"
        state["layers"].append({"id": lid, "name": name, "color": color,
                                "visible": True, "kind": "mark"})
        state["active_layer"] = lid
        _refresh_layers()
        _status(f"added layer '{name}' (now active)")
        return lid

    def delete_layer(lid=None):
        lid = state["active_layer"] if lid is None else lid
        lay = _layer(lid)
        if lay is None:
            return
        if lay.get("kind", "mark") != "mark":
            _status("built-in Targets/Electrodes/Pads layers can't be deleted"); return
        mark_layers = [L for L in state["layers"] if L.get("kind", "mark") == "mark"]
        if len(mark_layers) <= 1:
            _status("can't delete the last mark layer"); return
        fb = next(L["id"] for L in mark_layers if L["id"] != lid)   # keep marks
        moved = 0
        for m in state["marks"]:
            if m.get("layer") == lid:
                m["layer"] = fb; moved += 1
        state["layers"] = [L for L in state["layers"] if L["id"] != lid]
        if state["active_layer"] == lid:
            state["active_layer"] = fb
        _refresh_layers(); _redraw_marks()
        _status(f"deleted layer; moved {moved} marker(s) to '{_layer(fb)['name']}'")

    def set_layer_color(lid=None, color=None):
        lay = _layer(lid) if lid is not None else _active_layer()
        if lay is None:
            return
        if color is None:
            from tkinter import colorchooser
            color = colorchooser.askcolor(color=lay["color"],
                                          title=f"Color for layer '{lay['name']}'")[1]
        if color:
            lay["color"] = color
            _refresh_layers()
            if lay.get("kind", "mark") == "mark":  # built-in colour is a swatch (v1)
                _redraw_marks()
            _status(f"layer '{lay['name']}' color -> {color}")

    def toggle_layer_visible(lid=None):
        lay = _layer(lid) if lid is not None else _active_layer()
        if lay is None:
            return
        lay["visible"] = not lay["visible"]
        _refresh_layers()
        if lay.get("kind", "mark") == "mark":
            _redraw_marks()
        else:                                      # show/hide all target/electrode/pad artists
            _apply_layer_vis()
        _status(f"layer '{lay['name']}' {'shown' if lay['visible'] else 'hidden'}")

    def rename_layer(lid=None, name=None):
        lay = _layer(lid) if lid is not None else _active_layer()
        if lay is None:
            return
        if name is not None:
            lay["name"] = name; _refresh_layers(); return
        dlg = tk.Toplevel(root); dlg.title("Rename layer")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        tk.Label(dlg, text="Layer name:", bg="#1e1e1e", fg="white").grid(
            row=0, column=0, padx=6, pady=6)
        e = tk.Entry(dlg, width=22); e.insert(0, lay["name"])
        e.grid(row=0, column=1, padx=6, pady=6)

        def ok():
            nm = e.get().strip()
            if nm:
                lay["name"] = nm; _refresh_layers()
            dlg.destroy()

        tk.Button(dlg, text="OK", command=ok).grid(row=1, column=0, columnspan=2, pady=6)
        e.focus_set()

    # ---- save the current view, classed into screenshots/<layer>/ ---------
    def _view_path():
        lay = _active_layer()
        name = lay["name"] if lay else "marks"
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name) or "marks"
        d = path.parent / "screenshots" / safe
        d.mkdir(parents=True, exist_ok=True)
        k = 1
        while (d / f"{path.stem}_view_{k}.png").exists():
            k += 1
        return d / f"{path.stem}_view_{k}.png"

    def save_view(out=None):
        """Export the current display (image + triangles + electrodes + markers +
        scalebar). With no path, auto-files into screenshots/<active layer>/ so
        screenshots are classed by layer."""
        target = Path(out) if out else _view_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(target), facecolor="black")
        _status(f"saved view -> {target.parent.name}/{target.name}")
        return str(target)

    def save_view_dialog():
        from tkinter import filedialog
        init = _view_path()
        chosen = filedialog.asksaveasfilename(
            title="Save view (pick/create a folder to class it)",
            initialdir=str(init.parent), initialfile=init.name,
            defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if chosen:
            save_view(out=chosen)

    # ---- GDS export of the generated electrode pattern (roadmap #2) --------
    def _gds_sets_targets():
        sets, labels = [], []
        for t in state["tris"]:
            if not t.get("elec_geom"):
                continue
            sets.append(t["elec_geom"])
            c = t["v"].mean(0)                          # identify each device: id + pixel coordinate
            labels.append("D%s X%d Y%d" % (t["id"], round(float(c[0])), round(float(c[1]))))
        targets = [t["v"] for t in state["tris"]]
        return sets, targets, labels

    def export_gds(out, align_marks=None, slice_devices=None):
        """Write all generated electrode sets (+ flake outlines) to GDSII at ``out``;
        px->µm via the scale. ``align_marks`` adds four local cross fiducials (layer 63)
        around each device for maskless-litho alignment; ``slice_devices`` writes one small
        GDS per device instead of one file. Both default to the state flags. Returns the
        gdsexport result (``(path, counts)`` or ``([paths], counts)``) or None if nothing."""
        from beamxplorer.electrodes import gdsexport
        sets, targets, labels = _gds_sets_targets()
        align_polys = state.get("align_polys", []) or None
        if not sets and not align_polys:
            return None
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0
        am = state.get("gds_align", True) if align_marks is None else align_marks
        sl = state.get("gds_slice", False) if slice_devices is None else slice_devices
        res = gdsexport.export_gds(out, sets, ppu, targets=targets, align_polys=align_polys,
                                   align_marks=am, slice_devices=sl, labels=labels)
        where = res[0] if isinstance(res[0], str) else f"{len(res[0])} device files"
        _status(f"exported GDS -> {Path(where).name if isinstance(res[0], str) else where} "
                f"({res[1]}{'; +local align marks' if am else ''})")
        return res

    def export_gds_dialog():
        from tkinter import filedialog
        sets, _, _ = _gds_sets_targets()
        if not sets:
            messagebox.showinfo("Export GDS", "Generate electrodes first — there's "
                                "nothing to export yet.")
            return
        dlg = tk.Toplevel(root); dlg.title("Export GDS"); dlg.configure(bg="#1e1e1e")
        dlg.transient(root)
        av = tk.BooleanVar(value=state.get("gds_align", True))
        sv = tk.BooleanVar(value=state.get("gds_slice", False))
        tk.Checkbutton(dlg, text="Local alignment marks (crosses per device, layer 63)",
                       variable=av, bg="#1e1e1e", fg="#e0e0e0", selectcolor="#0a84ff",
                       anchor="w").pack(fill=tk.X, padx=10, pady=(10, 2))
        tk.Checkbutton(dlg, text="Slice into one small GDS per device",
                       variable=sv, bg="#1e1e1e", fg="#e0e0e0", selectcolor="#0a84ff",
                       anchor="w").pack(fill=tk.X, padx=10, pady=(0, 6))

        def _go():
            state["gds_align"] = av.get(); state["gds_slice"] = sv.get()
            dlg.destroy()
            chosen = filedialog.asksaveasfilename(
                title="Export GDS", initialdir=str(path.parent),
                initialfile=path.stem + ".gds", defaultextension=".gds",
                filetypes=[("GDSII layout", "*.gds")])
            if chosen:
                export_gds(chosen, align_marks=av.get(), slice_devices=sv.get())
        tk.Button(dlg, text="Export…", command=_go).pack(side=tk.LEFT, expand=True,
                                                          fill=tk.X, padx=10, pady=8)
        tk.Button(dlg, text="Cancel", command=dlg.destroy).pack(side=tk.LEFT, expand=True,
                                                                fill=tk.X, padx=10, pady=8)

    # ---- SAVE / LOAD project (reload a whole session next time) ------------
    def _jsonify(o):
        """Recursively convert numpy arrays/scalars -> plain JSON types for saving."""
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, dict):
            return {k: _jsonify(x) for k, x in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonify(x) for x in o]
        return o

    def _geom_to_numpy(g):
        """A saved (JSON) electrode geom back into the numpy/tuple shapes the code expects."""
        out = dict(g)
        for k in ("contacts", "leads", "channel", "exposure", "etch"):
            out[k] = [np.asarray(p, float) for p in (g.get(k) or [])]
        out["pads"] = [tuple(float(x) for x in b) for b in (g.get("pads") or [])]
        out["detected"] = [tuple(float(x) for x in b) for b in (g.get("detected") or [])]
        out["used"] = list(g.get("used") or [])
        return out

    def save_project(out=None):
        """Save the whole session -- image path, scale, params, pattern, and every flake with its
        generated/edited electrode geometry -- to a JSON project so it can be reloaded next time."""
        import json
        if out is None:
            out = str(path.with_suffix(".adproj"))
        proj = {
            "format": "autodraw-project", "version": 1, "image": str(path),
            "scale": state.get("scale"), "elec_params": state.get("elec_params"),
            "pattern": pattern_var.get(), "next": int(state.get("next", 1)),
            "gds_align": bool(state.get("gds_align", True)),
            "gds_slice": bool(state.get("gds_slice", False)),
            "align_polys": _jsonify(state.get("align_polys", [])),
            "tris": [{"id": int(t["id"]), "v": _jsonify(t["v"]),
                      "eparams": _jsonify(t.get("eparams")), "epattern": t.get("epattern"),
                      "elec_manual": bool(t.get("elec_manual")),
                      "elec_forced": bool(t.get("elec_forced")),
                      "elec_edited": bool(t.get("elec_edited")),
                      "elec_geom": _jsonify(t.get("elec_geom"))}
                     for t in state["tris"]],
        }
        try:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(proj, f)
        except Exception as ex:                        # noqa: BLE001
            messagebox.showerror("Save project", f"Could not write:\n{out}\n\n{ex}"); return None
        _status(f"saved project ({len(proj['tris'])} flake(s)) -> {Path(out).name}")
        return out

    def load_project(in_path):
        """Reload a project saved by ``save_project``: re-open the image, restore scale/params/
        pattern, and rebuild every flake with its SAVED electrode geometry (manual edits included --
        it REDRAWS the geometry, it does NOT re-route). Returns True on success."""
        import json
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                proj = json.load(f)
        except Exception as ex:                        # noqa: BLE001
            messagebox.showerror("Load project", f"Could not read:\n{in_path}\n\n{ex}"); return False
        if not isinstance(proj, dict) or proj.get("format") != "autodraw-project":
            messagebox.showerror("Load project", "Not an AutoDraw project file."); return False
        img = proj.get("image")
        if img and Path(img).exists():
            if not load_source(img):                   # opens the image + clears the scene
                return False
        else:
            clear_all()                                # keep the current image; just rebuild geometry
            if img:
                messagebox.showwarning("Load project",
                                       f"Image not found:\n{img}\nRestoring on the current image.")
        if proj.get("scale"):
            state["scale"] = proj["scale"]
        if proj.get("elec_params"):
            state["elec_params"].update(proj["elec_params"])
        state["gds_align"] = bool(proj.get("gds_align", True))
        state["gds_slice"] = bool(proj.get("gds_slice", False))
        for k, var in param_vars.items():              # sync the panel entry fields
            if k in state["elec_params"]:
                try:
                    var.set(f"{float(state['elec_params'][k]):g}")
                except Exception:
                    pass
        if proj.get("pattern"):
            try:
                pattern_var.set(proj["pattern"])
            except Exception:
                pass
        state["align_polys"] = [np.asarray(p, float) for p in proj.get("align_polys", [])]
        _draw_align()
        for td in proj.get("tris", []):
            state["next"] = int(td.get("id", state.get("next", 1)))   # keep the saved device number
            t = add_triangle(np.asarray(td["v"], float))
            t["eparams"] = td.get("eparams"); t["epattern"] = td.get("epattern")
            t["elec_manual"] = bool(td.get("elec_manual"))
            t["elec_forced"] = bool(td.get("elec_forced"))
            t["elec_edited"] = bool(td.get("elec_edited"))
            g = td.get("elec_geom")
            if g:
                gg = _geom_to_numpy(g)
                t["elec_geom"] = gg
                _render_elec(t, gg)
            if tree.exists(str(t["id"])):
                tree.item(str(t["id"]), values=_row_values(t))
        state["next"] = int(proj.get("next", state.get("next", 1)))
        _refresh_layers()
        try:
            _update_scalebar()
        except Exception:
            pass
        canvas.draw_idle()
        _status(f"loaded project {Path(in_path).name} ({len(proj.get('tris', []))} flake(s))")
        return True

    def save_project_dialog():
        from tkinter import filedialog
        chosen = filedialog.asksaveasfilename(
            title="Save project", initialdir=str(path.parent) if path else ".",
            initialfile=(path.stem + ".adproj") if path else "project.adproj",
            defaultextension=".adproj", filetypes=[("AutoDraw project", "*.adproj"), ("All", "*.*")])
        if chosen:
            save_project(chosen)

    def load_project_dialog():
        from tkinter import filedialog
        chosen = filedialog.askopenfilename(
            title="Load project", initialdir=str(path.parent) if path else ".",
            filetypes=[("AutoDraw project", "*.adproj"), ("JSON", "*.json"), ("All", "*.*")])
        if chosen:
            load_project(chosen)

    # ---- pad-detection test (Detect-pads mode: double-click anywhere) ------
    # Independent of any triangle: runs detect_contact_pads on a window around the
    # click and outlines every detected square (cyan). Lets you check pad detection
    # without selecting a flake. ``win`` is fixed (not flake-derived) on purpose.
    def _clear_pads():
        for a in state["pad_art"]:
            a.remove()
        state["pad_art"] = []

    def detect_pads_at(x, y, win=1600):
        from beamxplorer.electrodes import detect_contact_pads
        from matplotlib.patches import Rectangle
        H, W = source.shape
        x0 = max(0, int(x - win)); x1 = min(W, int(x + win))
        y0 = max(0, int(y - win)); y1 = min(H, int(y + win))
        crop = source.region(x0, x1, y0, y1, 1).astype(np.float64) / 255.0
        ch, cw = crop.shape
        thr = float(state["elec_params"]["pad_thresh"])
        _clear_pads()
        n = 0
        for p in detect_contact_pads(crop, thr, 0.004):
            bx, by, bw, bh = p.bbox
            clipped = (bx <= 2 or by <= 2 or bx + bw >= cw - 2 or by + bh >= ch - 2)
            r = Rectangle((bx + x0, by + y0), bw, bh, fill=False,
                          edgecolor=("#888888" if clipped else "#00ffe0"),
                          lw=1.5, ls=("--" if clipped else "-"), zorder=15)
            r.set_visible(_kind_visible("pad"))    # respect the Pads layer
            ax.add_patch(r); state["pad_art"].append(r); n += 1
        _refresh_layers()                          # Pads count
        canvas.draw_idle()
        _status(f"pad detect @({x:.0f},{y:.0f}) win={win}px thr={thr:g}: "
                f"{n} square(s) (cyan=usable, grey-dashed=clipped by window)")
        return n

    # ---- image -> alignment layer (threshold the substrate into registration features) ----
    def _draw_align():
        from matplotlib.patches import Polygon as MplPolygon
        for a in state.get("align_art", []):
            try:
                a.remove()
            except Exception:
                pass
        state["align_art"] = []
        col = next((L["color"] for L in state["layers"] if L.get("kind") == "align"), "#40c4ff")
        av = _kind_visible("align")
        for poly in state.get("align_polys", []):
            p = MplPolygon(np.asarray(poly, float), closed=True, fill=False, edgecolor=col,
                           lw=1.0, zorder=16)
            p.set_visible(av); ax.add_patch(p); state["align_art"].append(p)
        canvas.draw_idle()

    def clear_align():
        state["align_polys"] = []
        _draw_align(); _refresh_layers()
        _status("cleared the alignment layer")

    def image_to_align_layer(thresh=None, bright=True, replace=True, region=None):
        """Convert the current view (or ``region``=(x0,x1,y0,y1)) of the loaded image into an
        ALIGNMENT layer: threshold the grayscale into feature OUTLINES (bright squares/grid, or
        dark marks) via ``census.polygonize_threshold`` so the maskless-litho tool can register
        to the real substrate. ``thresh`` None -> Otsu auto. Replaces (or appends) the layer;
        exports to GDS layer 63. Returns the feature count. The read is memory-bounded (<=~2000px
        long side) so it never loads the full ~129 MP frame."""
        from beamxplorer.electrodes import census
        if region is None:
            x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        else:
            x0, x1, y0, y1 = region
        x0 = max(0, int(x0)); y0 = max(0, int(y0)); x1 = min(W, int(x1)); y1 = min(H, int(y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            _status("alignment: zoom to a region of the image first"); return 0
        step = max(1, int(max(x1 - x0, y1 - y0) / 2000))
        crop = np.asarray(source.region(x0, x1, y0, y1, step))
        gray = crop if crop.ndim == 2 else crop[..., :3].mean(axis=2)
        polys = census.polygonize_threshold(gray, thresh, bright=bright, min_area=20,
                                            approx_tol=1.5)
        scaled = [np.asarray(p, float) * step + np.array([x0, y0], float) for p in polys]
        state["align_polys"] = scaled if replace else list(state.get("align_polys", [])) + scaled
        _draw_align(); _refresh_layers()
        _status("alignment layer: %d feature(s) from the %s threshold (thr=%s)"
                % (len(scaled), "bright" if bright else "dark",
                   "otsu" if thresh is None else round(float(thresh), 2)))
        return len(scaled)

    def image_to_align_dialog():
        dlg = tk.Toplevel(root); dlg.title("Image -> Alignment layer")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        tk.Label(dlg, text="Threshold 0-1 (blank = Otsu auto):", bg="#1e1e1e",
                 fg="white").grid(row=0, column=0, padx=6, pady=6, sticky="e")
        te = tk.Entry(dlg, width=10); te.grid(row=0, column=1, padx=6, pady=6)
        pol = tk.StringVar(value="bright")
        tk.Label(dlg, text="Features:", bg="#1e1e1e", fg="white").grid(
            row=1, column=0, padx=6, pady=6, sticky="e")
        ttk.Combobox(dlg, textvariable=pol, values=["bright", "dark"], state="readonly",
                     width=8).grid(row=1, column=1, padx=6, pady=6)

        def go():
            s = te.get().strip()
            try:
                thr = float(s) if s else None
            except ValueError:
                _status("alignment: threshold must be a number in 0-1 (or blank)"); return
            image_to_align_layer(thresh=thr, bright=(pol.get() == "bright"))
            dlg.destroy()

        tk.Button(dlg, text="Generate (current view)", command=go).grid(
            row=2, column=0, pady=8, padx=6)
        tk.Button(dlg, text="Clear layer", command=lambda: (clear_align(), dlg.destroy())).grid(
            row=2, column=1, pady=8, padx=6)

    # ---- smart select: click an object -> boundary + pre-classified class ---
    def _clear_ss():
        for a in state["ss_art"]:
            a.remove()
        state["ss_art"] = []
        state["ss_result"] = None

    def smart_select_at(x, y, win=300):
        """Click -> segment the object under the cursor, pre-classify it by features,
        draw the boundary + class. Two modes (``state['ss_mode']``): **uniform** = flood
        multi-seed-fuse (`smartselect.smart_select`, good for even-toned flakes/pads);
        **particle** = deviation-from-substrate (`census.select_by_deviation`, captures a
        HETEROGENEOUS particle whole where flood grabs a fragment). Runs on a native-res
        crop around the click only."""
        from beamxplorer.electrodes import smartselect as ss
        from beamxplorer.electrodes import census
        from skimage import measure
        H, W = source.shape
        x0 = max(0, int(x - win)); x1 = min(W, int(x + win))
        y0 = max(0, int(y - win)); y1 = min(H, int(y + win))
        crop = np.ascontiguousarray(source.region(x0, x1, y0, y1, 1))
        if crop.ndim != 2:
            crop = crop[..., 0]
        if state.get("ss_mode") == "particle":
            mask = census.select_by_deviation(crop, (x - x0, y - y0))
        else:
            mask = ss.smart_select(crop, (x - x0, y - y0))
        _clear_ss()
        if mask is None:
            _status("smart select: no object found here (click the object centre)")
            canvas.draw_idle(); return None
        feats = census.object_features(mask, crop)     # morphology + grayscale-range
        label, conf, _ = ss.classify_object(feats)
        for c in measure.find_contours(mask.astype(float), 0.5):
            (ln,) = ax.plot(c[:, 1] + x0, c[:, 0] + y0, color="#00ff9d", lw=1.6, zorder=16)
            state["ss_art"].append(ln)
        ys, xs = np.where(mask)
        txt = ax.text(xs.mean() + x0, ys.mean() + y0, f"{label} {conf:.2f}",
                      color="#00ff9d", fontsize=9, fontweight="bold",
                      ha="center", va="center", zorder=17)
        state["ss_art"].append(txt)
        state["ss_result"] = {"crop": crop, "mask": mask, "features": feats,
                              "label": label, "conf": conf, "offset": (x0, y0)}
        canvas.draw_idle()
        _status(f"smart select: {label} (conf {conf:.2f}), {int(mask.sum())}px - "
                f"'Save object' to file it into dataset/{label}/")
        return label

    def set_ss_mode(mode=None):
        """Toggle/set the smart-select segmentation mode: 'uniform' (flood, even-toned
        objects) <-> 'particle' (deviation-from-substrate, heterogeneous particles)."""
        if mode is None:
            mode = "particle" if state.get("ss_mode") != "particle" else "uniform"
        state["ss_mode"] = mode
        _status("smart-select mode: " + mode
                + (" - deviation, captures heterogeneous particles" if mode == "particle"
                   else " - flood, even-toned objects"))
        return mode

    def _save_ss(cls, comment="", description=None):
        from beamxplorer.electrodes import smartselect as ss
        res = state.get("ss_result")
        if not res:
            return None
        ds = path.parent / "dataset"
        p = ss.save_to_dataset(res["crop"], res["mask"], cls, dataset_dir=ds,
                               source_name=path.stem, features=res["features"],
                               offset=res["offset"], comment=comment, description=description)
        n = ss.dataset_counts(ds).get(cls, 0)
        _status(f"saved object -> dataset/{cls}/ ({n} in this class)")
        return p

    def save_object():
        from beamxplorer.electrodes import smartselect as ss
        res = state.get("ss_result")
        if not res:
            messagebox.showinfo("Save object", "Smart-select an object first "
                                "('Smart select' tool or the X key, then click an object).")
            return
        ds = path.parent / "dataset"
        dlg = tk.Toplevel(root); dlg.title("Save object to dataset")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        tk.Label(dlg, text="Class:", bg="#1e1e1e", fg="white").grid(
            row=0, column=0, padx=6, pady=(8, 3), sticky="e")
        cvar = tk.StringVar(value=res["label"])
        cbox = ttk.Combobox(dlg, textvariable=cvar, values=list(ss.CLASSES),
                            state="readonly", width=18)
        cbox.grid(row=0, column=1, padx=6, pady=(8, 3), sticky="w")
        tk.Label(dlg, text="Class description:", bg="#1e1e1e", fg="white").grid(
            row=1, column=0, padx=6, pady=3, sticky="ne")
        desc = tk.Text(dlg, width=34, height=3, wrap="word")
        desc.grid(row=1, column=1, padx=6, pady=3)
        desc.insert("1.0", ss.class_description(ds, cvar.get()))
        cbox.bind("<<ComboboxSelected>>", lambda e: (
            desc.delete("1.0", "end"), desc.insert("1.0", ss.class_description(ds, cvar.get()))))
        tk.Label(dlg, text="Object comment:", bg="#1e1e1e", fg="white").grid(
            row=2, column=0, padx=6, pady=3, sticky="e")
        cmt = tk.Entry(dlg, width=34); cmt.grid(row=2, column=1, padx=6, pady=3)

        def ok():
            _save_ss(cvar.get(), comment=cmt.get().strip(),
                     description=desc.get("1.0", "end").strip())
            dlg.destroy()

        tk.Button(dlg, text="Save", command=ok).grid(row=3, column=0, pady=8)
        tk.Button(dlg, text="Cancel", command=dlg.destroy).grid(
            row=3, column=1, pady=8, sticky="w")
        dlg.bind("<Return>", lambda e: ok())
        cmt.focus_set()

    # ---- tool-mode management (normal / draw / scale / mark / pads / smart) -
    draw_var = tk.BooleanVar(value=False)
    scale_var = tk.BooleanVar(value=False)
    mark_var = tk.BooleanVar(value=False)
    pads_var = tk.BooleanVar(value=False)
    ss_var = tk.BooleanVar(value=False)
    eedit_var = tk.BooleanVar(value=False)
    ecenter_var = tk.BooleanVar(value=False)
    connect_var = tk.BooleanVar(value=False)
    mark_shape_var = tk.StringVar(value="circle")
    mark_shape_var.trace_add("write",
                             lambda *_: state.update(mark_shape=mark_shape_var.get()))
    pattern_var = tk.StringVar(value=next(iter(ELECTRODE_PATTERNS)))

    def set_mode(mode):
        state["mode"] = mode
        draw_var.set(mode == "draw"); scale_var.set(mode == "scale")
        mark_var.set(mode == "mark"); pads_var.set(mode == "pads")
        ss_var.set(mode == "smartsel")
        eedit_var.set(mode == "eedit"); ecenter_var.set(mode == "ecenter")
        connect_var.set(mode == "connect")
        state["edrag"] = None
        if mode != "connect" and state.get("connect") is not None:
            _cancel_connect()                      # leaving connect mode drops a pending click
        _clear_draw(); _clear_scale()              # NB: markers persist across modes
        _draw_elec_handles()                       # show handles in edit modes, clear otherwise
        if mode == "draw":
            _status("draw: click corner 1 of 3")
        elif mode == "scale":
            _status("scale: drag a line of known length")
        elif mode == "mark":
            lay = _active_layer()
            _status(f"mark [{state.get('mark_shape', 'circle')}] on layer "
                    f"'{lay['name'] if lay else '?'}': click-drag to draw; "
                    f"body=move, edge=resize, right-click=remove")
        elif mode == "pads":
            _status("detect pads: double-click anywhere to detect the bright squares "
                    "near the cursor (independent of any triangle)")
        elif mode == "smartsel":
            _status("smart select: click an object - it finds the boundary + a "
                    "pre-classified class; then 'Save object' to add it to the dataset")
        elif mode == "eedit":
            _status("edit electrodes: DRAG a vertex to move; RIGHT-CLICK a line for a menu "
                    "(add / remove vertex, delete line); DOUBLE-CLICK an edge also adds a "
                    "vertex; empty-click pans (E to exit)")
        elif mode == "ecenter":
            _status("move line centre (cyan route): DRAG a handle to shift a cross-section "
                    "(keeps width); DOUBLE-CLICK the line to ADD one; RIGHT-CLICK a handle to "
                    "REMOVE it; empty-click pans (C to exit)")
        elif mode == "connect":
            _status("connect: click TWO points. terminal + pad -> routes a lead around obstacles; "
                    "any free point -> just draws a line. (Esc cancels; L to exit)")
        else:                                          # default (mode is None): triangle + pattern
            _status("select mode: double-click a flake to fit/select; pick a Pattern; G to generate")

    def toggle_draw():
        set_mode("draw" if draw_var.get() else None)

    def toggle_scale():
        set_mode("scale" if scale_var.get() else None)

    def toggle_mark():
        set_mode("mark" if mark_var.get() else None)

    def toggle_pads():
        set_mode("pads" if pads_var.get() else None)

    def toggle_smartsel():
        set_mode("smartsel" if ss_var.get() else None)

    def toggle_eedit():
        set_mode("eedit" if eedit_var.get() else None)

    def toggle_ecenter():
        set_mode("ecenter" if ecenter_var.get() else None)

    def toggle_connect():
        set_mode("connect" if connect_var.get() else None)

    # ---- mouse: dispatch by mode (normal / draw / scale) ------------------
    def _toolbar_busy():
        return bool(getattr(toolbar, "mode", ""))

    def _vertex_at(x, y):
        """Nearest triangle vertex near (x,y) -> (tid, vidx). The grab radius is
        ~12 screen px but capped to a fraction of each triangle's size, so when
        zoomed out (flake tiny) a click selects rather than grabbing a vertex."""
        if x is None:
            return None
        bb = ax.get_window_extent(); xs = ax.get_xlim()
        screen_pick = 12 * (max(xs) - min(xs)) / max(bb.width, 1)
        best = None
        for t in state["tris"]:
            v = t["v"]
            shortest = min(float(np.hypot(*(v[i] - v[(i + 1) % 3]))) for i in range(3))
            pick = min(screen_pick, 0.35 * shortest)
            for vi, (vx, vy) in enumerate(v):
                d = float(np.hypot(vx - x, vy - y))
                if d <= pick and (best is None or d < best[2]):
                    best = (t["id"], vi, d)
        return (best[0], best[1]) if best else None

    def _elec_vertex_at(x, y):
        """Nearest editable electrode-polygon vertex near (x,y) -> (tid, ei, vi) where
        ``ei`` indexes ``t['elec_edit']`` (leads/contacts/channel polys) and ``vi`` is the
        vertex. ~10 screen-px grab radius. Used by the 'edit electrodes' mode to let the
        user hand-adjust a generated pattern after routing."""
        if x is None:
            return None
        bb = ax.get_window_extent(); xs = ax.get_xlim()
        pick = 10 * (max(xs) - min(xs)) / max(bb.width, 1)
        best = None
        for t in state["tris"]:
            g = t.get("elec_geom")
            for ei, e in enumerate(t.get("elec_edit") or []):
                if e["cat"] == "exposure":             # rendered as a PathPatch (holes) -> no set_xy
                    continue
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                for vi, (vx, vy) in enumerate(np.asarray(seq[e["idx"]], float)):
                    d = float(np.hypot(vx - x, vy - y))
                    if d <= pick and (best is None or d < best[3]):
                        best = (t["id"], ei, vi, d)
        return best[:3] if best else None

    def _elec_move_vertex(tid, ei, vi, x, y):
        """Move one vertex of a generated electrode polygon (updates the geometry + the
        drawn artist). The set keeps this edit through pan/zoom; a re-route regenerates it."""
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        arr = np.asarray(seq[e["idx"]], float); arr[vi] = [x, y]
        seq[e["idx"]] = arr; e["art"].set_xy(arr)
        t["elec_edited"] = True
        _draw_elec_handles()                       # keep the visible handles on the vertices

    def _elec_center_at(x, y):
        """Nearest lead/contact CENTRELINE point near (x,y) -> (tid, ei, pi), where ``pi``
        is the cross-section index (0..N-1) whose TWO offset-outline edge vertices (``pi``
        and ``2N-1-pi``) translate together. ~10 screen-px grab radius. Used by the 'move
        line centre' edit mode ('ecenter')."""
        if x is None:
            return None
        bb = ax.get_window_extent(); xs = ax.get_xlim()
        pick = 10 * (max(xs) - min(xs)) / max(bb.width, 1)
        best = None
        for t in state["tris"]:
            g = t.get("elec_geom")
            for ei, e in enumerate(t.get("elec_edit") or []):
                if e["cat"] not in ("leads", "contacts"):   # wire outlines only
                    continue
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                poly = np.asarray(seq[e["idx"]], float); m = len(poly)
                for pi in range(m // 2):
                    mid = 0.5 * (poly[pi] + poly[m - 1 - pi])
                    d = float(np.hypot(mid[0] - x, mid[1] - y))
                    if d <= pick and (best is None or d < best[3]):
                        best = (t["id"], ei, pi, d)
        return best[:3] if best else None

    def _elec_move_center(tid, ei, pi, x, y):
        """Translate a lead's cross-section so its CENTRELINE point moves to (x,y): both
        offset-outline edge vertices (``pi`` and ``2N-1-pi``) move by the same delta, so the
        wire segment shifts while keeping its width. Flags the set manually-edited."""
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        arr = np.asarray(seq[e["idx"]], float); m = len(arr); j = m - 1 - pi
        if pi == j:                                # odd vertex count: single centre vertex
            arr[pi] = [x, y]
        else:
            delta = np.array([x, y], float) - 0.5 * (arr[pi] + arr[j])
            arr[pi] = arr[pi] + delta; arr[j] = arr[j] + delta
        seq[e["idx"]] = arr; e["art"].set_xy(arr)
        t["elec_edited"] = True
        _draw_elec_handles()

    def _elec_poly_at(x, y):
        """The editable electrode poly (lead/contact/channel/etch) UNDER (x,y) -> (tid, ei),
        choosing the SMALLEST-area match so a thin lead wins over the big channel it sits on.
        Used to select an etch/channel object for deletion (right-click in edit mode)."""
        if x is None:
            return None
        from matplotlib.path import Path as _MP
        best = None
        for t in state["tris"]:
            g = t.get("elec_geom")
            for ei, e in enumerate(t.get("elec_edit") or []):
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                poly = np.asarray(seq[e["idx"]], float)
                if len(poly) < 3 or not _MP(poly).contains_point((x, y)):
                    continue
                px = poly[:, 0]; py = poly[:, 1]                 # shoelace area
                area = 0.5 * abs(np.dot(px, np.roll(py, 1)) - np.dot(py, np.roll(px, 1)))
                if best is None or area < best[0]:
                    best = (area, t["id"], ei)
        return (best[1], best[2]) if best else None

    def _elec_delete_poly(tid, ei):
        """Delete one editable electrode poly (e.g. the Hall-bar etch channel). The geometry
        slot is emptied (so redraw / GDS / hit-tests skip it) and its artist + edit entry
        removed; the rest of the set is untouched."""
        t = _find(tid)
        if t is None or ei >= len(t.get("elec_edit") or []):
            return
        e = t["elec_edit"][ei]; seq = (t.get("elec_geom") or {}).get(e["cat"])
        if seq is not None and e["idx"] < len(seq):
            seq[e["idx"]] = np.empty((0, 2), float)   # emptied -> skipped everywhere
        try:
            e["art"].remove()
        except Exception:
            pass
        t["elec_edit"].pop(ei); t["elec_edited"] = True
        _refresh_layers(); _draw_elec_handles(); canvas.draw_idle()
        _status(f"deleted a {e['cat']} poly of #{tid} (right-click)")

    def _elec_context_actions(x, y):
        """Right-click actions for the electrode line under (x,y) -> list of (label, callable).
        Mode-aware: in 'ecenter' it offers add/remove a cross-section; otherwise add/remove a
        vertex; always 'Delete this line' if a poly is under the cursor. Powers the right-click
        context MENU so add/remove-vertex is discoverable (no need to remember double-click)."""
        if x is None:
            return []
        acts = []
        if state["mode"] == "ecenter":
            h = _elec_center_at(x, y)
            if h is not None:
                acts.append(("Remove cross-section", lambda h=h: _elec_remove_center(*h)))
            s = _elec_center_seg_at(x, y)
            if s is not None:
                acts.append(("Add cross-section here",
                             lambda s=s: _elec_insert_center(s[0], s[1], s[2], s[3], s[4])))
        else:
            v = _elec_vertex_at(x, y)
            if v is not None:
                acts.append(("Remove this vertex", lambda v=v: _elec_remove_vertex(*v)))
            e = _elec_edge_at(x, y)
            if e is not None:
                acts.append(("Add vertex here",
                             lambda e=e: _elec_insert_vertex(e[0], e[1], e[2], e[3], e[4])))
        poly = _elec_poly_at(x, y)
        if poly is not None:
            acts.append(("Delete this line", lambda p=poly: _elec_delete_poly(*p)))
        return acts

    def _show_elec_menu(event):
        """Pop a right-click context menu on the electrode line under the cursor. Returns True if
        a menu was shown (a line was there), False otherwise (so the caller can fall through)."""
        acts = _elec_context_actions(event.xdata, event.ydata)
        if not acts:
            return False
        menu = tk.Menu(root, tearoff=0)
        for label, fn in acts:
            menu.add_command(label=label, command=fn)
        ge = getattr(event, "guiEvent", None)
        try:
            if ge is not None and hasattr(ge, "x_root"):
                menu.tk_popup(int(ge.x_root), int(ge.y_root))
            else:
                menu.tk_popup(root.winfo_pointerx(), root.winfo_pointery())
        finally:
            menu.grab_release()
        return True

    def _pick_px():                                    # ~10 screen px in data units
        bb = ax.get_window_extent(); xs = ax.get_xlim()
        return 10 * (max(xs) - min(xs)) / max(bb.width, 1)

    def _elec_edge_at(x, y):
        """Nearest editable-poly EDGE near (x,y) -> (tid, ei, seg_i, px, py): the click
        projected onto edge poly[seg_i]->poly[seg_i+1]. Used to ADD a vertex (double-click an
        edge in eedit)."""
        if x is None:
            return None
        pick = _pick_px(); p = np.array([x, y], float); best = None
        for t in state["tris"]:
            g = t.get("elec_geom")
            for ei, e in enumerate(t.get("elec_edit") or []):
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                poly = np.asarray(seq[e["idx"]], float); n = len(poly)
                for si in range(n):                    # closed polygon: wrap last->first
                    a = poly[si]; b = poly[(si + 1) % n]; ab = b - a; L2 = float(ab @ ab)
                    if L2 < 1e-9:
                        continue
                    tt = max(0.0, min(1.0, float((p - a) @ ab) / L2)); proj = a + tt * ab
                    d = float(np.hypot(*(p - proj)))
                    if d <= pick and (best is None or d < best[5]):
                        best = (t["id"], ei, si, float(proj[0]), float(proj[1]), d)
        return best[:5] if best else None

    def _elec_insert_vertex(tid, ei, seg_i, x, y):
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        arr = np.insert(np.asarray(seq[e["idx"]], float), seg_i + 1, [x, y], axis=0)
        seq[e["idx"]] = arr; e["art"].set_xy(arr)
        t["elec_edited"] = True; _draw_elec_handles(); canvas.draw_idle()
        _status(f"added a vertex to a {e['cat']} of #{tid} (double-click an edge)")

    def _elec_remove_vertex(tid, ei, vi):
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        arr = np.asarray(seq[e["idx"]], float)
        if len(arr) <= 3:
            _status("cannot remove: a poly needs >=3 vertices (right-click its body to delete)")
            return
        arr = np.delete(arr, vi, axis=0)
        seq[e["idx"]] = arr; e["art"].set_xy(arr)
        t["elec_edited"] = True; _draw_elec_handles(); canvas.draw_idle()
        _status(f"removed a vertex from a {e['cat']} of #{tid}")

    def _elec_recover_centre(poly):
        """Offset-outline poly (2N verts) -> (centres Nx2, half-widths N). centre i = midpoint
        of the pair (i, 2N-1-i); half-width = half their separation."""
        poly = np.asarray(poly, float); m = len(poly); N = m // 2
        centres = np.array([0.5 * (poly[i] + poly[m - 1 - i]) for i in range(N)])
        half = np.array([0.5 * float(np.hypot(*(poly[i] - poly[m - 1 - i]))) for i in range(N)])
        return centres, half

    def _elec_center_seg_at(x, y):
        """Nearest lead/contact CENTRELINE segment near (x,y) -> (tid, ei, pi, px, py): click
        projected onto the segment between cross-sections pi and pi+1. Used to ADD a
        cross-section (double-click the centre line in ecenter)."""
        if x is None:
            return None
        pick = _pick_px(); p = np.array([x, y], float); best = None
        for t in state["tris"]:
            g = t.get("elec_geom")
            for ei, e in enumerate(t.get("elec_edit") or []):
                if e["cat"] not in ("leads", "contacts"):
                    continue
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq) or len(np.asarray(seq[e["idx"]])) < 4:
                    continue
                centres, _ = _elec_recover_centre(seq[e["idx"]])
                for pi in range(len(centres) - 1):
                    a = centres[pi]; b = centres[pi + 1]; ab = b - a; L2 = float(ab @ ab)
                    if L2 < 1e-9:
                        continue
                    tt = max(0.0, min(1.0, float((p - a) @ ab) / L2)); proj = a + tt * ab
                    d = float(np.hypot(*(p - proj)))
                    if d <= pick and (best is None or d < best[5]):
                        best = (t["id"], ei, pi, float(proj[0]), float(proj[1]), d)
        return best[:5] if best else None

    def _elec_insert_center(tid, ei, pi, x, y):
        from beamxplorer.electrodes.geometry import offset_polyline
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        centres, half = _elec_recover_centre(seq[e["idx"]])
        a = centres[pi]; b = centres[pi + 1]; ab = b - a; L2 = float(ab @ ab)
        tt = max(0.0, min(1.0, float((np.array([x, y]) - a) @ ab) / L2)) if L2 > 1e-9 else 0.5
        centres = np.insert(centres, pi + 1, [x, y], axis=0)
        half = np.insert(half, pi + 1, half[pi] + tt * (half[pi + 1] - half[pi]))
        newp = offset_polyline(centres, half)
        if newp is None:
            return
        seq[e["idx"]] = np.asarray(newp, float); e["art"].set_xy(seq[e["idx"]])
        t["elec_edited"] = True; _draw_elec_handles(); canvas.draw_idle()
        _status(f"added a cross-section to a {e['cat']} of #{tid} (double-click the line)")

    def _elec_remove_center(tid, ei, pi):
        from beamxplorer.electrodes.geometry import offset_polyline
        t = _find(tid)
        if t is None:
            return
        e = t["elec_edit"][ei]; seq = t["elec_geom"][e["cat"]]
        centres, half = _elec_recover_centre(seq[e["idx"]])
        if len(centres) <= 2:
            _status("cannot remove: a wire needs >=2 cross-sections")
            return
        centres = np.delete(centres, pi, axis=0); half = np.delete(half, pi)
        newp = offset_polyline(centres, half)
        if newp is None:
            return
        seq[e["idx"]] = np.asarray(newp, float); e["art"].set_xy(seq[e["idx"]])
        t["elec_edited"] = True; _draw_elec_handles(); canvas.draw_idle()
        _status(f"removed a cross-section from a {e['cat']} of #{tid}")

    def _clear_elec_handles():
        """Remove the visible drag-handle markers + the central-route line (edit modes only)."""
        for key in ("elec_handles", "elec_route"):
            a = state.get(key)
            if a is not None:
                try:
                    a.remove()
                except Exception:
                    pass
                state[key] = None

    def _elec_route_lines():
        """Per-lead/contact CENTRELINE polylines (cross-section midpoints in order), separated
        by NaN so one Line2D draws them all -- this is the 'central route' the widen factor
        offsets; ecenter draws it so the user can see and grab the route directly."""
        xs, ys = [], []
        for t in state["tris"]:
            g = t.get("elec_geom")
            for e in t.get("elec_edit") or []:
                if e["cat"] not in ("leads", "contacts"):
                    continue
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                poly = np.asarray(seq[e["idx"]], float); m = len(poly)
                for i in range(m // 2):
                    mid = 0.5 * (poly[i] + poly[m - 1 - i])
                    xs.append(mid[0]); ys.append(mid[1])
                xs.append(np.nan); ys.append(np.nan)      # break between separate routes
        return xs, ys

    def _elec_handle_points():
        """(xs, ys) of the drag handles for the active edit mode: every editable vertex in
        'eedit', or each lead/contact cross-section CENTRELINE point (midpoint of the
        offset-outline pair ``i`` <-> ``2N-1-i``) in 'ecenter'."""
        xs, ys = [], []
        center = state["mode"] == "ecenter"
        for t in state["tris"]:
            g = t.get("elec_geom")
            for e in t.get("elec_edit") or []:
                if center and e["cat"] not in ("leads", "contacts"):
                    continue                       # centreline only meaningful for wires
                if not center and e["cat"] == "exposure":
                    continue                       # exposure is a PathPatch -> not vertex-editable
                seq = (g or {}).get(e["cat"])
                if not seq or e["idx"] >= len(seq):
                    continue
                poly = np.asarray(seq[e["idx"]], float); m = len(poly)
                if center:
                    for i in range(m // 2):
                        mid = 0.5 * (poly[i] + poly[m - 1 - i])
                        xs.append(mid[0]); ys.append(mid[1])
                else:
                    for (vx, vy) in poly:
                        xs.append(vx); ys.append(vy)
        return xs, ys

    def _draw_elec_handles():
        """(Re)draw the drag-handle markers for the active edit mode -- a single Line2D
        holds all handles so it's cheap to refresh on every drag. Squares mark editable
        vertices (eedit); circles mark wire centreline points (ecenter). No handles outside
        an edit mode."""
        _clear_elec_handles()
        if state["mode"] in ("eedit", "ecenter"):
            center = state["mode"] == "ecenter"
            if center:                                 # draw the central route as a line first
                rx, ry = _elec_route_lines()
                (rl,) = ax.plot(rx, ry, linestyle="--", color="#00e5ff", lw=1.2, zorder=7)
                state["elec_route"] = rl
            xs, ys = _elec_handle_points()
            (h,) = ax.plot(xs, ys, linestyle="None",
                           marker="o" if center else "s", markersize=7,
                           markerfacecolor=("#00e5ff" if center else "#ffffff"),
                           markeredgecolor="#ff3d00", markeredgewidth=1.3, zorder=8)
            state["elec_handles"] = h
        canvas.draw_idle()

    def on_press(event):
        if event.inaxes is not ax or _toolbar_busy():
            return
        if event.button == 2:                      # middle-button drag = pan (in ANY mode)
            state["mpan"] = {"px": event.x, "py": event.y, "xlim": ax.get_xlim(),
                             "ylim": ax.get_ylim(), "bbox": ax.get_window_extent()}
            return
        if state["mode"] == "mark":                # handles left (create/drag) + right (delete)
            _mark_press(event)
            return
        if event.button == 3 and state["mode"] != "mark":
            # right-click an electrode line -> a context MENU (Add/Remove vertex, Delete line;
            # in ecenter: add/remove a cross-section). Discoverable in normal + edit modes.
            if _show_elec_menu(event):
                return
            if state["mode"] in ("eedit", "ecenter"):
                return                                 # edit modes swallow an empty right-click
        if event.button != 1:
            return
        if state["mode"] == "draw":
            _draw_add_point(event.xdata, event.ydata)
            return
        if state["mode"] == "scale":
            if event.xdata is not None:
                p = (float(event.xdata), float(event.ydata))
                state["scale_pts"] = [p]; state["scale_end"] = p
            return
        if state["mode"] == "pads":                # double-click detects pads here
            if event.dblclick and event.xdata is not None:
                detect_pads_at(float(event.xdata), float(event.ydata))
            return
        if state["mode"] == "smartsel":            # click an object -> segment + classify
            if event.xdata is not None:
                smart_select_at(float(event.xdata), float(event.ydata))
            return
        if state["mode"] == "connect":             # click terminal, then pad -> route one lead
            if event.xdata is not None:
                connect_click(float(event.xdata), float(event.ydata))
            return
        if state["mode"] in ("eedit", "ecenter"):  # grab a generated-electrode handle to drag
            if event.button == 1 and event.dblclick:   # double-click ADDS a vertex/cross-section
                if state["mode"] == "ecenter":
                    h = _elec_center_seg_at(event.xdata, event.ydata)
                    if h is not None:
                        _elec_insert_center(h[0], h[1], h[2], h[3], h[4])
                else:
                    h = _elec_edge_at(event.xdata, event.ydata)
                    if h is not None:
                        _elec_insert_vertex(h[0], h[1], h[2], h[3], h[4])
                return
            if event.button == 1 and not event.dblclick:
                if state["mode"] == "ecenter":     # move a wire cross-section (both edges)
                    hit = _elec_center_at(event.xdata, event.ydata)
                    if hit is not None:
                        state["edrag"] = {"tid": hit[0], "ei": hit[1], "pi": hit[2],
                                          "kind": "center"}
                        return
                else:                              # move a single vertex
                    hit = _elec_vertex_at(event.xdata, event.ydata)
                    if hit is not None:
                        state["edrag"] = {"tid": hit[0], "ei": hit[1], "vi": hit[2],
                                          "kind": "vertex"}
                        return
                state["pan"] = {"px": event.x, "py": event.y, "moved": False,
                                "xlim": ax.get_xlim(), "ylim": ax.get_ylim(),
                                "bbox": ax.get_window_extent()}    # empty click -> pan
            return
        if event.dblclick:                         # normal mode: select/deselect
            state["pan"] = None; state["vdrag"] = None
            if event.xdata is not None:
                fit_or_toggle(float(event.xdata), float(event.ydata))
            return
        hit = _vertex_at(event.xdata, event.ydata)   # grab a vertex to drag it
        if hit is not None:
            state["vdrag"] = {"tid": hit[0], "vi": hit[1]}
            _clear_elec(_find(hit[0]))             # geometry changes -> drop stale electrodes
            tree.selection_set(str(hit[0])); on_tree_select()
            return
        state["pan"] = {"px": event.x, "py": event.y, "moved": False,
                        "xlim": ax.get_xlim(), "ylim": ax.get_ylim(),
                        "bbox": ax.get_window_extent()}

    def on_motion(event):
        mpan = state.get("mpan")                   # middle-button pan, any mode
        if mpan is not None:
            if event.x is None:
                return
            w = mpan["bbox"].width; h = mpan["bbox"].height
            if w > 0 and h > 0:
                sx = (mpan["xlim"][1] - mpan["xlim"][0]) / w
                sy = (mpan["ylim"][1] - mpan["ylim"][0]) / h
                ddx = (event.x - mpan["px"]) * sx; ddy = (event.y - mpan["py"]) * sy
                apply_view(mpan["xlim"][0] - ddx, mpan["xlim"][1] - ddx,
                           mpan["ylim"][0] - ddy, mpan["ylim"][1] - ddy, fast=True)
            return
        if state["mode"] == "draw":
            if state["draw_pts"]:
                _draw_preview(event.xdata, event.ydata)
            return
        if state["mode"] == "scale":
            if state["scale_pts"]:
                _scale_preview(event.xdata, event.ydata)
            return
        if state["mode"] == "mark":                # marking moves/resizes, never pans
            _mark_motion(event)
            return
        ed = state.get("edrag")
        if ed is not None:                         # live-drag a generated-electrode handle
            if event.xdata is None:
                return
            if ed.get("kind") == "center":         # move a whole cross-section (keep width)
                _elec_move_center(ed["tid"], ed["ei"], ed["pi"],
                                  float(event.xdata), float(event.ydata))
            else:                                  # move a single vertex
                _elec_move_vertex(ed["tid"], ed["ei"], ed["vi"],
                                  float(event.xdata), float(event.ydata))
            return
        vd = state.get("vdrag")
        if vd is not None:                         # live-drag a triangle vertex
            if event.xdata is None:
                return
            t = _find(vd["tid"])
            if t is None:
                state["vdrag"] = None; return
            nv = t["v"].copy(); nv[vd["vi"]] = [float(event.xdata), float(event.ydata)]
            set_vertices(vd["tid"], nv, quiet=True)
            return
        pan = state.get("pan")
        if not pan or event.x is None:
            return
        if abs(event.x - pan["px"]) < 3 and abs(event.y - pan["py"]) < 3:
            return                                 # below threshold -> still a click
        pan["moved"] = True
        w = pan["bbox"].width; h = pan["bbox"].height
        if w <= 0 or h <= 0:
            return
        sx = (pan["xlim"][1] - pan["xlim"][0]) / w
        sy = (pan["ylim"][1] - pan["ylim"][0]) / h
        ddx = (event.x - pan["px"]) * sx
        ddy = (event.y - pan["py"]) * sy
        apply_view(pan["xlim"][0] - ddx, pan["xlim"][1] - ddx,
                   pan["ylim"][0] - ddy, pan["ylim"][1] - ddy, fast=True)

    def on_release(event):
        if state.get("mpan") is not None:          # end middle-button pan
            state["mpan"] = None
            _nav_settle()                          # crisp redraw now that the pan stopped
            return
        if state["mode"] == "mark":
            _mark_release()
            return
        if state["mode"] == "scale" and state["scale_pts"]:
            _scale_finalize()
            return
        if state.get("edrag") is not None:
            ed = state["edrag"]; state["edrag"] = None
            what = "wire centre" if ed.get("kind") == "center" else "vertex"
            _status(f"adjusted an electrode {what} of #{ed['tid']} (manual edit)")
            return
        if state.get("vdrag") is not None:
            tid = state["vdrag"]["tid"]; state["vdrag"] = None
            _status(f"moved a vertex of #{tid}")
            return
        pan = state.get("pan"); state["pan"] = None
        if pan is not None and pan.get("moved"):   # a drag-pan just ended -> sharpen now
            _nav_settle()
        if pan is not None and not pan.get("moved") and event.xdata is not None:
            ctrl = bool(event.key) and ("control" in event.key or "ctrl" in event.key)
            for t in reversed(state["tris"]):      # single-click selects the flake under it
                if _point_in_triangle((event.xdata, event.ydata), t["v"]):
                    iid = str(t["id"])
                    if ctrl:                       # Ctrl-click: add/remove from selection
                        tree.selection_toggle(iid)
                    else:
                        tree.selection_set(iid)
                    on_tree_select()
                    break

    def on_scroll(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        xd, yd = event.xdata, event.ydata
        nx0 = xd + (x0 - xd) * factor; nx1 = xd + (x1 - xd) * factor
        ny0 = yd + (y0 - yd) * factor; ny1 = yd + (y1 - yd) * factor
        if abs(nx1 - nx0) >= W and abs(ny0 - ny1) >= H:
            nx0, nx1, ny0, ny1 = 0, W, H, 0
        elif abs(nx1 - nx0) < 8 or abs(ny1 - ny0) < 8:
            return
        apply_view(nx0, nx1, ny0, ny1, fast=True)  # blit-preview per tick, sharpen on settle

    canvas.mpl_connect("button_press_event", on_press)
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("button_release_event", on_release)
    canvas.mpl_connect("scroll_event", on_scroll)

    # ---- keyboard navigation (bound to the canvas widget) -----------------
    def pan_key(dxf, dyf):
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        apply_view(x0 + dxf * (x1 - x0), x1 + dxf * (x1 - x0),
                   y0 + dyf * (y1 - y0), y1 + dyf * (y1 - y0), fast=True)

    cw = canvas.get_tk_widget()
    cw.configure(takefocus=True)
    # NOTE: always bind with add="+" so we don't clobber FigureCanvasTkAgg's own
    # widget bindings — in particular its <Configure> handler that resizes the
    # figure with the window (replacing it stops the image filling on resize).
    cw.bind("<Enter>", lambda e: cw.focus_set(), add="+")
    cw.bind("<Button-1>", lambda e: cw.focus_set(), add="+")
    cw.bind("<Configure>", lambda e: _schedule_resample(), add="+")  # re-sharpen on resize
    for seq, (dxf, dyf) in {"a": (-0.2, 0), "Left": (-0.2, 0),
                            "d": (0.2, 0), "Right": (0.2, 0),
                            "w": (0, 0.2), "Up": (0, 0.2),
                            "s": (0, -0.2), "Down": (0, -0.2)}.items():
        cw.bind(f"<{'Key-' + seq if len(seq) == 1 else seq}>",
                lambda e, a=dxf, b=dyf: pan_key(a, b))
    # ---- central keymap registry (developer-bench single source of truth) ----------
    # Add a (key, label, action) here and it is BOTH bound AND listed in the '?' help
    # overlay. `action=None` = documentation-only (bound elsewhere, e.g. WASD pan).
    def _toggle_mode(m):
        return lambda e=None: set_mode(None if state["mode"] == m else m)

    def _show_hotkeys(_=None):
        """The '?' cheat-sheet: every keymap entry + the mouse gestures, auto-generated."""
        win = tk.Toplevel(root); win.title("Hotkeys & mouse"); win.configure(bg="#1e1e1e")
        win.transient(root)
        tk.Label(win, text="Keyboard & mouse", bg="#1e1e1e", fg="white",
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
        for key, label, _fn in HOTKEYS:
            r = tk.Frame(win, bg="#1e1e1e"); r.pack(fill=tk.X, padx=12, pady=1)
            tk.Label(r, text=key, bg="#333", fg="#e0e0e0", width=17, anchor="w",
                     font=("Consolas", 9)).pack(side=tk.LEFT, padx=(0, 8))
            tk.Label(r, text=label, bg="#1e1e1e", fg="#cccccc", anchor="w").pack(side=tk.LEFT)
        tk.Button(win, text="Close  (Esc)", command=win.destroy).pack(pady=8)
        win.bind("<Escape>", lambda e: win.destroy())

    def _open_repl(_=None):
        """Embedded Python console with live access to the engine + app state -- the key
        dev-bench tool for backend adjustment: inspect ``state``, call
        ``generate_electrode_polys`` / ``hallbar.fit_*`` / ``census.*`` without restarting.
        eval-then-exec; stdout + result print to the panel; the canvas redraws after."""
        import io
        import contextlib
        from beamxplorer.electrodes import census as _census
        from beamxplorer.electrodes import hallbar as _hallbar
        win = tk.Toplevel(root); win.title("Python console - engine access")
        win.configure(bg="#1e1e1e"); win.geometry("640x360")
        out = tk.Text(win, bg="#151515", fg="#d4d4d4", insertbackground="#d4d4d4",
                      font=("Consolas", 9), height=18); out.pack(fill=tk.BOTH, expand=True,
                                                                  padx=6, pady=6)
        inp = tk.Entry(win, font=("Consolas", 10)); inp.pack(fill=tk.X, padx=6, pady=(0, 6))
        ns = {"state": state, "np": np, "find": _find, "sel": lambda: tree.selection(),
              "generate": generate_electrodes, "reroute": regenerate_all,
              "ax": ax, "canvas": canvas, "source": source, "census": _census,
              "hallbar": _hallbar, "R": __import__("sys").modules[__name__]}
        hist = []

        def _w(s):
            out.insert(tk.END, s); out.see(tk.END)

        def _run(_e=None):
            code = inp.get().strip()
            if not code:
                return
            hist.append(code); inp.delete(0, tk.END); _w(">>> " + code + "\n")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    try:
                        val = eval(code, ns)          # an expression?
                        if val is not None:
                            print(repr(val))
                    except SyntaxError:
                        exec(code, ns)                # a statement
            except Exception as ex:                    # noqa: BLE001 - dev console
                _w("!! %s: %s\n" % (type(ex).__name__, ex))
            _w(buf.getvalue())
            try:
                canvas.draw_idle()
            except Exception:
                pass

        inp.bind("<Return>", _run)
        inp.bind("<Up>", lambda e: (inp.delete(0, tk.END), inp.insert(0, hist[-1])) if hist else None)
        win.bind("<Escape>", lambda e: win.destroy())
        _w("# engine console. names: state, source, np, census, hallbar, R (recognize),\n"
           "#   find(tid), sel(), generate(tid), reroute()\n"
           "# e.g.  len(state['tris'])   |   hallbar.fit_hall_bar_in_triangle(state['tris'][0]['v'])\n")
        inp.focus_set()
        return win

    # Command registry (type-to-run). Reuses the existing action closures; also feeds the
    # palette. Add a command here and it's searchable in the palette.
    # Fns are wrapped in lambdas so names resolve at CALL time (several action closures are
    # defined later in gui_pick than this block).
    COMMANDS = [
        ("Generate electrodes on selected", lambda: generate_selected_electrodes()),
        ("Diagnose generation on selected (why it failed)", lambda: diagnose_selected()),
        ("Re-route all electrode sets", lambda: regenerate_all()),
        ("Adjust selected to current params", lambda: adjust_selected()),
        ("Mode: edit electrodes (drag vertices)", _toggle_mode("eedit")),
        ("Mode: move electrode line centres", _toggle_mode("ecenter")),
        ("Mode: mark / annotate", _toggle_mode("mark")),
        ("Mode: smart-select object", _toggle_mode("smartsel")),
        ("Mode: draw triangle", _toggle_mode("draw")),
        ("Mode: set scale", _toggle_mode("scale")),
        ("Mode: detect pads", _toggle_mode("pads")),
        ("Smart-select: uniform <-> particle", lambda: set_ss_mode()),
        ("Save object -> dataset", lambda: save_object()),
        ("Save view PNG", lambda: save_view()),
        ("Save project...", lambda: save_project_dialog()),
        ("Load project...", lambda: load_project_dialog()),
        ("Export GDS...", lambda: export_gds_dialog()),
        ("Save picked-triangles PNG", lambda: save_png()),
        ("Edit selected triangle vertices...", lambda: edit_selected()),
        ("Per-set electrode params...", lambda: edit_selected_params()),
        ("Delete selected triangle(s)", lambda: delete_selected()),
        ("Clear all triangles", lambda: clear_all()),
        ("Python console (engine REPL)", lambda: _open_repl()),
        ("Show hotkeys cheat-sheet", lambda: _show_hotkeys()),
        ("Load image...", lambda: load_image_dialog()),
    ]

    def _open_palette(_=None):
        """Fuzzy command palette (Ctrl+P): type to filter every action, Enter to run.
        Keyboard-first, self-documenting -- the dev-bench way to reach any function fast."""
        win = tk.Toplevel(root); win.title("Command palette"); win.configure(bg="#1e1e1e")
        win.transient(root); win.geometry("420x330")
        ent = tk.Entry(win, font=("Segoe UI", 11)); ent.pack(fill=tk.X, padx=8, pady=8)
        lb = tk.Listbox(win, bg="#252526", fg="#e0e0e0", selectbackground="#0a84ff",
                        activestyle="none", font=("Segoe UI", 10))
        lb.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        matches = list(COMMANDS)

        def _refresh(_e=None):
            q = ent.get().lower().split()
            matches[:] = [(lbl, fn) for (lbl, fn) in COMMANDS
                          if all(w in lbl.lower() for w in q)]
            lb.delete(0, tk.END)
            for lbl, _fn in matches:
                lb.insert(tk.END, lbl)
            if matches:
                lb.selection_clear(0, tk.END); lb.selection_set(0)

        def _run(_e=None):
            sel = lb.curselection()
            idx = sel[0] if sel else 0
            if not matches or idx >= len(matches):
                return
            fn = matches[idx][1]; win.destroy()
            try:
                fn()
            except Exception as ex:                    # noqa: BLE001
                _status("command failed: %s" % ex)

        ent.bind("<KeyRelease>", _refresh)
        ent.bind("<Return>", _run)
        ent.bind("<Down>", lambda e: (lb.focus_set(), lb.selection_set(0)))
        lb.bind("<Return>", _run); lb.bind("<Double-1>", _run)
        win.bind("<Escape>", lambda e: win.destroy())
        _refresh(); ent.focus_set()
        return win

    HOTKEYS = [
        ("G", "Generate electrodes on selected flake(s)",
         lambda e=None: generate_selected_electrodes()),
        ("D", "Diagnose generation on selected (show the failed attempt + why)",
         lambda e=None: diagnose_selected()),
        ("E", "Edit electrodes: drag lead/contact/channel vertices", _toggle_mode("eedit")),
        ("C", "Edit electrodes: move a wire's line centre (both edges)",
         _toggle_mode("ecenter")),
        ("L", "Connect: link a device terminal to a target pad (route one lead)",
         _toggle_mode("connect")),
        ("M", "Mark / annotation mode", _toggle_mode("mark")),
        ("X", "Smart-select an object", _toggle_mode("smartsel")),
        ("P", "Smart-select: uniform <-> particle", lambda e=None: set_ss_mode()),
        ("O", "Save selected object -> dataset", lambda e=None: save_object()),
        ("V", "Save view PNG", lambda e=None: save_view()),
        ("?", "Show this cheat-sheet", _show_hotkeys),
        ("Ctrl+O", "Load a different image", lambda e=None: load_image_dialog()),
        ("Ctrl+P", "Command palette (type to run any action)", _open_palette),
        ("` (backtick)", "Python console (live engine REPL)", _open_repl),
        ("W A S D / arrows", "Pan the view", None),
        ("Wheel", "Zoom on the cursor", None),
        ("Middle-drag", "Pan (in any mode)", None),
        ("Double-click", "Fit / select / deselect a flake", None),
        ("Right-click a line", "Menu: add / remove a vertex, delete the line", None),
        ("Drag a vertex", "Reshape a triangle (normal mode)", None),
        ("Esc", "Reset to select mode (unchecks every tool) / cancel a drag / close a dialog", None),
    ]
    for key, label, fn in HOTKEYS:                 # bind the single-letter action keys
        if fn is None or len(key) != 1 or not key.isalpha():
            continue
        for k in (key.lower(), key.upper()):
            cw.bind(f"<Key-{k}>", fn, add="+")
    cw.bind("<question>", _show_hotkeys, add="+")  # '?' (Shift+/) -> cheat-sheet
    cw.bind("<F1>", _show_hotkeys, add="+")
    cw.bind("<Control-p>", _open_palette, add="+")   # command palette (VSCode-style)
    cw.bind("<Control-P>", _open_palette, add="+")
    cw.bind("<Control-o>", lambda e: load_image_dialog(), add="+")   # load a different image
    cw.bind("<Control-O>", lambda e: load_image_dialog(), add="+")
    cw.bind("<Control-s>", lambda e: save_project_dialog(), add="+")   # save the whole project
    cw.bind("<Control-S>", lambda e: save_project_dialog(), add="+")
    cw.bind("<grave>", _open_repl, add="+")          # backtick -> engine console
    # Esc = universal RESET: cancel any in-progress action AND drop back to the default select mode
    # (unchecks Draw / Scale / Mark / Pads / Smart-select / Edit / Connect) -> triangle + pattern.
    cw.bind("<Escape>", lambda e: (_cancel_mark_drag(), set_mode(None)), add="+")

    # ---- side-panel actions -----------------------------------------------
    def edit_selected():
        sel = tree.selection()
        if not sel:
            _status("select a row to edit")
            return
        tid = int(sel[0]); t = _find(tid)
        if t is None:
            return
        dlg = tk.Toplevel(root); dlg.title(f"Edit triangle #{tid}")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        entries = []
        tk.Label(dlg, text="X", bg="#1e1e1e", fg="white").grid(row=0, column=1, padx=4)
        tk.Label(dlg, text="Y", bg="#1e1e1e", fg="white").grid(row=0, column=2, padx=4)
        for i, (vx, vy) in enumerate(t["v"]):
            tk.Label(dlg, text=f"Vertex {i + 1}", bg="#1e1e1e", fg="white").grid(
                row=i + 1, column=0, padx=4, pady=3, sticky="e")
            ex = tk.Entry(dlg, width=10); ex.insert(0, f"{vx:.1f}")
            ex.grid(row=i + 1, column=1, padx=4)
            ey = tk.Entry(dlg, width=10); ey.insert(0, f"{vy:.1f}")
            ey.grid(row=i + 1, column=2, padx=4)
            entries.append((ex, ey))

        def apply_edit():
            try:
                nv = [[float(ex.get()), float(ey.get())] for ex, ey in entries]
            except ValueError:
                messagebox.showerror("Edit triangle", "Coordinates must be numbers.")
                return
            set_vertices(tid, nv)
            on_tree_select()
            dlg.destroy()

        tk.Button(dlg, text="Apply", command=apply_edit).grid(
            row=4, column=1, pady=8)
        tk.Button(dlg, text="Cancel", command=dlg.destroy).grid(
            row=4, column=2, pady=8)

    def delete_selected():
        sel = tree.selection()
        if not sel:
            _status("select a row to delete")
            return
        for iid in sel:
            remove_triangle(int(iid))

    def save_png():
        if not state["tris"]:
            _status("nothing to save yet")
            return
        from beamxplorer.electrodes._overlay import render_triangles_overlay, save_rgb
        rgb = render_triangles_overlay(source.full(), [t["v"] for t in state["tris"]])
        k = 1                                          # serial number so repeat saves don't overwrite
        while path.with_name(f"{path.stem}_picked_{k}.png").exists():
            k += 1
        out = str(path.with_name(f"{path.stem}_picked_{k}.png"))
        save_rgb(rgb, out)
        _status(f"saved {len(state['tris'])} triangle(s) -> {Path(out).name}")

    def _clear_elec(t):
        for art in (t.get("elec") or []) + (t.get("etch_art") or []):
            art.remove()
        t["elec"] = []; t["etch_art"] = []; t["elec_geom"] = None

    def _crossing_ids():
        """Set of device ids whose leads CROSS another device's leads in the current layout.
        Within a device the router already prevents crossings (group_ok); this catches the
        CROSS-device case, which slips in from generation ORDER (a device routed before another
        existed) or a forced route. Used to auto-settle crossings after generation."""
        from beamxplorer.electrodes.geometry import polygons_overlap as _ov
        devs = []
        for t in state["tris"]:
            g = t.get("elec_geom")
            if not g:
                continue
            leads = [np.asarray(l, float) for l in g.get("leads", [])
                     if l is not None and len(l) >= 3]
            if leads:
                devs.append((t["id"], leads))
        bad = set()
        for i in range(len(devs)):
            for j in range(i + 1, len(devs)):
                if any(_ov(a, b, 0.0) for a in devs[i][1] for b in devs[j][1]):
                    bad.add(devs[i][0]); bad.add(devs[j][0])
        return bad

    def _settle_crossings(passes=4):
        """Re-route the devices whose leads cross another's until none cross (or ``passes`` used).
        Each re-route avoids the others via obstacles, so a crossing device doglegs aside. If a
        re-route can't avoid them it is FORCED back (kept as-is) rather than dropped -- settling
        never deletes a pattern. Returns the number of devices still crossing."""
        for _ in range(passes):
            bad = _crossing_ids()
            if not bad:
                return 0
            for tid in list(bad):
                t = _find(tid)
                if t is None:
                    continue
                generate_electrodes(tid)               # re-route avoiding the others (may dogleg)
                if t.get("elec_geom") is None:         # couldn't avoid -> keep it (don't drop)
                    generate_electrodes(tid, force=True)
        return len(_crossing_ids())

    def _other_obstacles(except_tid):
        """Polygons of every OTHER flake's electrodes — leads must avoid these so
        electrodes from different flakes don't cross. NOTE: other flakes' PADS are
        deliberately NOT obstacles, so a lead may route to a SHARED pad (pad sharing
        is allowed; the only parallel rule is 'not both pads shared with one other
        triangle', plus the material-bridge check)."""
        obs = []
        for t in state["tris"]:
            if t["id"] == except_tid:
                continue
            g = t.get("elec_geom")
            if not g:
                continue
            obs += [np.asarray(c) for c in g["contacts"] if c is not None and len(c) >= 3]
            obs += [np.asarray(l) for l in g["leads"] if l is not None and len(l) >= 3]
        return obs

    def _device_pads(except_tid):
        """Each OTHER flake's used pad centres (one list per device). Pads may be
        shared, but no two devices may share more than one (a parallel connection)."""
        devs = []
        for t in state["tris"]:
            if t["id"] == except_tid:
                continue
            g = t.get("elec_geom")
            if not g:
                continue
            devs.append([(x + w / 2.0, y + h / 2.0) for (x, y, w, h) in g["detected"]])
        return devs

    def _render_elec(t, r):
        """Draw all artists for an electrode geom/result ``r`` on triangle ``t`` (detected +
        generated pads, leads, contacts, etch / exposure / channel) and build the vertex-edit map.
        Reused by generate_electrodes AND by project RELOAD (which redraws the SAVED geometry
        faithfully -- incl. manual edits -- instead of re-routing)."""
        from matplotlib.patches import Rectangle, Polygon as MplPolygon
        arts = []
        for (x, y, w, h) in r.get("detected", []):     # underlying detected square (ref)
            p = Rectangle((x, y), w, h, fill=False, edgecolor="#00e5ff", lw=0.8, ls="--", zorder=4)
            ax.add_patch(p); arts.append(p)
        for (x, y, w, h) in r.get("pads", []):         # generated pad (exceeds the square)
            p = Rectangle((x, y), w, h, facecolor="#ffcc00", edgecolor="#ff8c00", lw=0.8,
                          alpha=ELEC_ALPHA, zorder=4)
            ax.add_patch(p); arts.append(p)
        edit_map = []                                  # artist <-> geom, for draggable vertices
        for cat, polys in (("leads", r.get("leads", [])), ("contacts", r.get("contacts", []))):
            for i, poly in enumerate(polys):
                if poly is None or len(np.asarray(poly)) < 3:
                    continue
                p = MplPolygon(np.asarray(poly, float), closed=True, facecolor="#ffcc00",
                               edgecolor="#ff8c00", lw=0.6, alpha=ELEC_ALPHA, zorder=5)
                ax.add_patch(p); arts.append(p)
                edit_map.append({"cat": cat, "idx": i, "art": p})
        t["elec"] = arts
        ev = _kind_visible("electrode")                # respect the Electrodes layer
        for a in arts:
            a.set_visible(ev)
        etch_col = next((L["color"] for L in state["layers"] if L.get("kind") == "etch"), "#d500f9")
        xv = _kind_visible("etch"); etch_art = []
        # Hall-bar EXPOSURE (red hatch) with the green keep channel punched out as a hole.
        chan_holes = [np.asarray(c, float) for c in r.get("channel", [])
                      if c is not None and len(np.asarray(c)) >= 3]
        for i, poly in enumerate(r.get("exposure", [])):
            if poly is None or len(np.asarray(poly)) < 3:
                continue
            p = _exposure_pathpatch(poly, chan_holes, facecolor="#ff5252", edgecolor="#c62828",
                                    lw=1.0, ls="-", hatch="//", alpha=0.16, zorder=2)
            p.set_visible(xv); ax.add_patch(p); etch_art.append(p)
            edit_map.append({"cat": "exposure", "idx": i, "art": p})   # deletable (not vertex-edit)
        for i, poly in enumerate(r.get("etch", [])):
            if poly is None or len(np.asarray(poly)) < 3:
                continue
            p = MplPolygon(np.asarray(poly, float), closed=True, facecolor="none",
                           edgecolor=etch_col, lw=1.0, ls="--", hatch="xx", zorder=6)
            p.set_visible(xv); ax.add_patch(p); etch_art.append(p)
            edit_map.append({"cat": "etch", "idx": i, "art": p})       # editable + deletable
        for i, poly in enumerate(r.get("channel", [])):   # Hall-bar CHANNEL = material to KEEP
            if poly is None or len(np.asarray(poly)) < 3:
                continue
            p = MplPolygon(np.asarray(poly, float), closed=True, facecolor="#00c853",
                           edgecolor="#00701a", lw=1.0, alpha=0.35, zorder=3)
            p.set_visible(xv); ax.add_patch(p); etch_art.append(p)
            edit_map.append({"cat": "channel", "idx": i, "art": p})
        t["etch_art"] = etch_art
        t["elec_edit"] = edit_map
        if state["mode"] in ("eedit", "ecenter"):      # show handles on the fresh geometry
            _draw_elec_handles()
        _refresh_layers()                              # Electrodes + Etch counts
        canvas.draw_idle()

    def generate_electrodes(tid, force=False):
        """Build + draw an electrode set on triangle ``tid`` (replaces any existing
        one), routing to the real detected square pads using the selected pattern and
        avoiding every other flake's electrodes (no cross-set crossings). ``force=True``
        (user chose to ignore a restriction) routes even if leads overlap / cross a pad /
        parallel-connect -- the user then hand-edits the result."""
        from matplotlib.patches import Rectangle, Polygon as MplPolygon
        t = _find(tid)
        if t is None:
            return
        _clear_elec(t); _clear_diagnosis(t)            # drop any stale diagnosis overlay
        ep = {**state["elec_params"], **(t.get("eparams") or {})}   # per-triangle overrides
        pat = t.get("epattern") or ELECTRODE_PATTERNS.get(pattern_var.get(), "fet2")
        t["eparams"] = dict(ep); t["epattern"] = pat   # FREEZE: this set keeps these
        # params/pattern; later global-panel edits no longer touch it, and a plain
        # re-route (crossing fix) won't change them — only "Adjust selected" does.
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0   # px per unit
        r = generate_electrode_polys(
            source, t["v"], pattern=pat, pad_thresh=ep["pad_thresh"],
            overhang_px=ep["overhang_um"] * ppu, wire_px=max(0.5, ep["wire_um"] * ppu),
            gap_px=max(1.0, ep["gap_um"] * ppu), wide_mult=ep["wide_mult"],
            obstacles=_other_obstacles(tid), device_pads=_device_pads(tid),
            timeout_s=ep.get("timeout_s"), n_terminals=int(round(ep.get("n_terminals", 2))),
            rot_deg=float(ep.get("elec_rot_deg", 0.0)),
            etch_bridges=float(ep.get("etch_shorts", 1.0)) > 0.5,
            avoid_particles=float(ep.get("avoid_particles", 0.0)) > 0.5,
            hall_pairs=int(round(ep.get("hall_pairs", 2))),
            channel_w=max(0.0, float(ep.get("chan_w_um", 0.0))) * ppu,
            hall_spacing=(float(ep["hall_spacing_um"]) * ppu
                          if float(ep.get("hall_spacing_um", 0.0)) > 0 else None),
            min_clearance=_LIFTOFF_GAP_UM * ppu,       # never crowd leads below the lift-off gap
            force=force)
        t["elec_geom"] = r if r["leads"] else None
        t["elec_msg"] = r["msg"]
        t["elec_forced"] = bool(force and r["leads"])   # flag a rule-ignoring set
        _render_elec(t, r)                              # draw all artists + build the edit map
        msg = r["msg"] or f"{len(r['leads'])} leads on {len(r['pads'])} pads"
        if r.get("channel"):
            msg += f", Hall-bar channel ({len(r['channel'])} etch-protect polys)"
        if r.get("exposure"):
            msg += f", 1 large-area etch exposure (bar = keep-out hole)"
        if r.get("etch"):
            msg += f", {len(r['etch'])} etch mask(s) for stray material"
        if r.get("required_width"):
            msg += f"; parallel width {r['required_width']:.0f}px"
        _status(f"electrodes #{tid} [{pat}]: {msg}")
        return r

    # ---- generation DIAGNOSTICS: SHOW a failed attempt + where it goes wrong -------------
    def _clear_diagnosis(t=None):
        for tt in ([t] if t is not None else state["tris"]):
            for a in (tt.get("diag_art") or []):
                try:
                    a.remove()
                except Exception:
                    pass
            tt["diag_art"] = []

    def _draw_diagnosis(t, rep):
        """Overlay the FORCED best-effort attempt (leads ghosted red) + an X at each collision, so
        the user SEES what the router tried and exactly where it fails."""
        from matplotlib.patches import Polygon as MplPolygon
        _clear_diagnosis(t); _clear_elec(t)            # hide the current set so the attempt is clear
        arts = []; forced = rep.get("forced") or {}
        for c in forced.get("contacts", []):
            if c is not None and len(np.asarray(c)) >= 3:
                p = MplPolygon(np.asarray(c, float), closed=True, facecolor="#ff8a80",
                               edgecolor="k", lw=0.5, alpha=0.6, zorder=8)
                ax.add_patch(p); arts.append(p)
        for lead in forced.get("leads", []):           # the colliding best-effort leads, ghosted
            if lead is not None and len(np.asarray(lead)) >= 3:
                p = MplPolygon(np.asarray(lead, float), closed=True, facecolor="#ff5252",
                               edgecolor="#b71c1c", lw=0.8, alpha=0.30, zorder=8, hatch="//")
                ax.add_patch(p); arts.append(p)
        for col in rep.get("collisions", []):           # mark WHERE it goes wrong
            x, y = float(col["point"][0]), float(col["point"][1])
            (m,) = ax.plot([x], [y], marker="x", ms=14, mew=3.0, color="#ff1744", zorder=20)
            arts.append(m)
            arts.append(ax.text(x, y - 6, col["kind"], color="#ff1744", fontsize=8,
                                ha="center", va="top", zorder=20))
        t["diag_art"] = arts
        canvas.draw_idle()

    def _show_diag_report(tid, rep):
        """A non-modal text window: outcome, per-candidate trials, collisions, and suggestions."""
        try:
            win = tk.Toplevel(root); win.title(f"Diagnose device {tid}")
            win.configure(bg="#1e1e1e"); win.transient(root); win.geometry("470x380")
            txt = tk.Text(win, bg="#111111", fg="#e0e0e0", wrap="word", font=("Consolas", 9),
                          insertbackground="#e0e0e0")
            txt.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
            s = rep["summary"]
            txt.insert("end", "OUTCOME\n")
            for l in s["lines"]:
                txt.insert("end", "  " + l + "\n")
            if rep["trials"]:
                txt.insert("end", "\nTRIALS (candidate -> why it was rejected)\n")
                for tr in rep["trials"]:
                    txt.insert("end", "  pads %s -> %s\n" % (tr["pads"], tr["reason"]))
            if rep["collisions"]:
                txt.insert("end", "\nWHERE IT GOES WRONG\n")
                for c in rep["collisions"]:
                    txt.insert("end", "  %-14s @ (%.0f, %.0f)  %s\n"
                               % (c["kind"], c["point"][0], c["point"][1], c["desc"]))
            if s["suggestions"]:
                txt.insert("end", "\nSUGGESTIONS\n")
                for g in s["suggestions"]:
                    txt.insert("end", "  - " + g + "\n")
            txt.configure(state="disabled")
            win.bind("<Escape>", lambda e: win.destroy())
        except Exception:
            pass

    def diagnose_selected(*_):
        """Run generation with DIAGNOSTICS on the selected flake and SHOW the failed attempt (the
        best-effort leads + a marker at each collision) plus a trial/suggestion report -- so you can
        observe WHICH part goes wrong and feed it back into the params / router."""
        _params_to_state()
        sel = tree.selection()
        if not sel:
            _status("select a flake first, then Diagnose (why did generation fail?)"); return
        tid = int(sel[0]); t = _find(tid)
        if t is None:
            return
        ep = {**state["elec_params"], **(t.get("eparams") or {})}
        pat = t.get("epattern") or ELECTRODE_PATTERNS.get(pattern_var.get(), "fet2")
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0
        rep = diagnose_generation(
            source, t["v"], pattern=pat, pad_thresh=ep["pad_thresh"],
            overhang_px=ep["overhang_um"] * ppu, wire_px=max(0.5, ep["wire_um"] * ppu),
            gap_px=max(1.0, ep["gap_um"] * ppu), wide_mult=ep["wide_mult"],
            obstacles=_other_obstacles(tid), device_pads=_device_pads(tid),
            timeout_s=ep.get("timeout_s"), n_terminals=int(round(ep.get("n_terminals", 2))),
            rot_deg=float(ep.get("elec_rot_deg", 0.0)),
            etch_bridges=float(ep.get("etch_shorts", 1.0)) > 0.5,
            avoid_particles=float(ep.get("avoid_particles", 0.0)) > 0.5,
            hall_pairs=int(round(ep.get("hall_pairs", 2))),
            channel_w=max(0.0, float(ep.get("chan_w_um", 0.0))) * ppu,
            hall_spacing=(float(ep["hall_spacing_um"]) * ppu
                          if float(ep.get("hall_spacing_um", 0.0)) > 0 else None),
            min_clearance=_LIFTOFF_GAP_UM * ppu)
        t["diag_report"] = rep
        if rep["ok"]:
            _clear_diagnosis(t)
            _status("diagnose #%d: routes OK (%d leads) -- nothing wrong"
                    % (tid, len(rep["result"]["leads"])))
            return rep
        _draw_diagnosis(t, rep)
        _show_diag_report(tid, rep)
        _status("diagnose #%d: %s" % (tid, (rep["summary"]["lines"][0] if rep["summary"]["lines"]
                                             else "failed")))
        return rep

    # ---- point-to-point MANUAL connection (T3): click a terminal, then a target pad ------
    def _connect_obstacles(tid):
        """Every existing electrode (leads + contacts) of ALL flakes (including this one) --
        a manual lead must not overlap them (no short with an existing electrode)."""
        obs = []
        for tt in state["tris"]:
            g = tt.get("elec_geom")
            if not g:
                continue
            obs += [np.asarray(c) for c in (g.get("contacts") or []) if c is not None and len(c) >= 3]
            obs += [np.asarray(l) for l in (g.get("leads") or []) if l is not None and len(l) >= 3]
        return obs

    def _draw_manual_lead(t, lead, contact, pad_rect):
        from matplotlib.patches import Rectangle, Polygon as MplPolygon
        ev = _kind_visible("electrode")
        arts = t.get("elec") or []
        em = t.get("elec_edit") or []
        g = t["elec_geom"]
        x, y, w, h = pad_rect
        pr = Rectangle((x, y), w, h, facecolor="#ffcc00", edgecolor="#ff8c00", lw=0.8,
                       alpha=ELEC_ALPHA, zorder=4)
        pr.set_visible(ev); ax.add_patch(pr); arts.append(pr)
        for cat, poly in (("leads", lead), ("contacts", contact)):
            idx = len(g[cat]) - 1
            p = MplPolygon(np.asarray(poly), closed=True, facecolor="#ffcc00",
                           edgecolor="#ff8c00", lw=0.6, alpha=ELEC_ALPHA, zorder=5)
            p.set_visible(ev); ax.add_patch(p); arts.append(p)
            em.append({"cat": cat, "idx": idx, "art": p})
        t["elec"] = arts; t["elec_edit"] = em

    def connect_route(tid, anchor, outdir, pad, *, other_pads=None):
        """Route ONE lead from a device terminal (``anchor`` on the flake + outward ``outdir``)
        to ``pad``, honouring the restrictions: no crossing a non-target pad (``other_pads``),
        no overlap with any existing lead/contact, gradual widen, <=45 deg bends. Appends the
        routed lead + its contact stub + inflated pad to the flake's ``elec_geom`` and draws it.
        Returns '' on success, else an error message. This is the manual override for cases the
        auto assignment/routing gets wrong."""
        t = _find(tid)
        if t is None:
            return "no such flake"
        _params_to_state()
        ep = {**state["elec_params"], **(t.get("eparams") or {})}
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0
        wire_px = max(0.5, ep["wire_um"] * ppu); wire_w = wire_px / 2.0
        overhang = ep["overhang_um"] * ppu; wide_mult = ep["wide_mult"]
        anchor = np.asarray(anchor, float); outdir = np.asarray(outdir, float)
        nrm = float(np.hypot(*outdir))
        outdir = outdir / nrm if nrm > 1e-9 else np.array([0.0, -1.0])
        pad_rect = _inflate(pad.bbox, overhang)
        extra = [[_rect_poly(pad_rect)]]              # own pad grouped with the lead (allowed)
        obs = _connect_obstacles(tid)                 # existing electrodes must be cleared
        if other_pads:                                # + every OTHER pad = a no-cross obstacle
            obs += [_rect_poly(p.bbox) for p in other_pads]
        # Try the natural (flake-outward) exit direction first; if it's blocked / inaccessible,
        # retry TOWARD the pad, then the OPPOSITE direction -- the connection may need to leave the
        # terminal the other way to reach its pad (A-note).
        to_pad = np.asarray(pad.center, float) - anchor; tpn = float(np.hypot(*to_pad))
        cand = [outdir] + ([to_pad / tpn] if tpn > 1e-9 else []) + [-outdir]
        routes = wh = None; msg = "could not route the lead"; used_od = outdir; seen = []
        for od in cand:
            if any(float(np.dot(od, s)) > 0.999 for s in seen):   # skip near-duplicate directions
                continue
            seen.append(od)
            specs = [{"anchor": anchor, "outDir": od, "pad": pad}]
            for direct in (False, True):              # chamfer, then the direct/corridor router
                routes, wh, msg = _route_n(specs, wire_w, wide_mult=wide_mult, extra=extra,
                                           obstacles=obs, max_bend=45, direct=direct)
                if not msg and routes:
                    break
            if not msg and routes:
                used_od = od; break
        if msg or not routes:
            return msg or "could not route the lead"
        from beamxplorer.electrodes.geometry import offset_polyline
        lead = _taper_route(routes[0], wire_w, wh)
        depth = max(4.0, 3.0 * wire_w)
        contact = offset_polyline(np.vstack([anchor - depth * used_od, anchor]), wire_w)
        g = t.get("elec_geom") or {}
        for k in ("contacts", "leads", "pads", "detected", "used", "etch", "channel", "exposure"):
            g.setdefault(k, [])
        g["leads"].append(np.asarray(lead, float))
        g["contacts"].append(np.asarray(contact, float))
        g["pads"].append(tuple(pad_rect))
        g["detected"].append(tuple(pad.bbox))
        g["used"].append(-1)                          # manual pad (not an auto assignment index)
        t["elec_geom"] = g
        t["elec_manual"] = True
        _draw_manual_lead(t, lead, contact, pad_rect)
        if state["mode"] in ("eedit", "ecenter"):
            _draw_elec_handles()
        _refresh_layers(); canvas.draw_idle()
        return ""

    def _pt_in_tri(pt, v):
        from matplotlib.path import Path as _MP
        return bool(_MP(np.asarray(v, float)).contains_point((float(pt[0]), float(pt[1]))))

    def _nearest_flake_id(pt):
        if not state["tris"]:
            return None
        pt = np.asarray(pt, float)
        return min(state["tris"], key=lambda t: float(np.hypot(*(t["v"].mean(0) - pt))))["id"]

    def _terminal_at(x, y):
        """If the click lands ON a device TERMINAL -- near an existing contact anchor, or inside
        a flake -- return ``(tid, anchor, outDir)`` (snapped to the contact tip / clicked point,
        pointing outward). Return ``None`` for a FREE point (not on any device). This is what
        makes connect HYBRID: a terminal start + a pad end -> smart routing; ANY free endpoint ->
        just draw a line between the two clicked points."""
        if x is None or not state["tris"]:
            return None
        pt = np.array([float(x), float(y)], float)
        best = None                                   # 1) snap to a nearby existing contact tip
        for t in state["tris"]:
            g = t.get("elec_geom"); cen = t["v"].mean(0)
            for c in (g or {}).get("contacts", []) or []:
                if c is None or len(c) < 3:
                    continue
                cp = np.asarray(c, float)
                far = cp[int(np.argmax(np.hypot(cp[:, 0] - cen[0], cp[:, 1] - cen[1])))]
                d = float(np.hypot(*(far - pt)))
                if d < 60.0 and (best is None or d < best[0]):
                    best = (d, t["id"], far, cen)
        if best is not None:
            _, tid, anchor, cen = best
        else:                                         # 2) else: inside a flake = a terminal there
            hit = next((t for t in state["tris"] if _pt_in_tri(pt, t["v"])), None)
            if hit is None:
                return None                           # a free point
            tid = hit["id"]; anchor = pt; cen = hit["v"].mean(0)
        od = anchor - cen; nod = float(np.hypot(*od))
        outdir = od / nod if nod > 1e-9 else np.array([0.0, -1.0])
        return tid, anchor, outdir

    def _ensure_geom(t):
        g = t.get("elec_geom")
        if not g:
            g = {}; t["elec_geom"] = g
        for k in ("contacts", "leads", "pads", "detected", "used", "etch", "channel", "exposure"):
            g.setdefault(k, [])
        return g

    def _add_lead_artist(t, lead_poly):
        """Append a bare lead polygon to the flake's set + draw it (editable/deletable). Used by
        the free-line connect path (no contact/pad -- just a line between two clicked points)."""
        from matplotlib.patches import Polygon as MplPolygon
        g = _ensure_geom(t)
        idx = len(g["leads"]); g["leads"].append(np.asarray(lead_poly, float))
        ev = _kind_visible("electrode")
        p = MplPolygon(np.asarray(lead_poly), closed=True, facecolor="#ffcc00",
                       edgecolor="#ff8c00", lw=0.6, alpha=ELEC_ALPHA, zorder=5)
        p.set_visible(ev); ax.add_patch(p)
        t.setdefault("elec", []).append(p)
        t.setdefault("elec_edit", []).append({"cat": "leads", "idx": idx, "art": p})
        t["elec_manual"] = True

    def _draw_free_line(tid, p1, p2):
        """ALWAYS draw a plain, gradually-widening connection line between two points, attached to
        flake ``tid``. Returns '' on success. The user can right-click the line to add vertices /
        route it around obstacles afterwards."""
        from beamxplorer.electrodes.geometry import offset_polyline
        t = _find(tid)
        if t is None:
            return "draw a flake first (a line attaches to the nearest device)"
        _params_to_state()
        ep = {**state["elec_params"], **(t.get("eparams") or {})}
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0
        wire_w = max(0.5, ep["wire_um"] * ppu) / 2.0
        wide = max(wire_w, ep["wide_mult"] * wire_w)
        p1 = np.asarray(p1, float); p2 = np.asarray(p2, float)
        if float(np.hypot(*(p2 - p1))) < 1e-6:
            return "the two points are the same"
        lead = offset_polyline(np.vstack([p1, p2]), np.array([wire_w, wide]))
        if lead is None:
            return "degenerate line"
        _add_lead_artist(t, lead)
        if state["mode"] in ("eedit", "ecenter"):
            _draw_elec_handles()
        _refresh_layers(); canvas.draw_idle()
        return ""

    def _pad_under(x, y, win=1200):
        """The detected pad under (x,y) (containing it, else nearest centre) + the OTHER nearby
        pads (obstacles), for the 2nd connect click. Returns ``(pad_or_None, others)``."""
        try:
            ep = state["elec_params"]
            pads = _detect_pads_near(source, (float(x), float(y)), 0.0,
                                     pad_thresh=float(ep["pad_thresh"]),
                                     pad_min_area_frac=0.004, win=win)
        except Exception:
            return None, []
        if not pads:
            return None, []
        inside = [p for p in pads if p.bbox[0] <= x <= p.bbox[0] + p.bbox[2]
                  and p.bbox[1] <= y <= p.bbox[1] + p.bbox[3]]
        target = (inside[0] if inside else
                  min(pads, key=lambda p: float(np.hypot(p.center[0] - x, p.center[1] - y))))
        return target, [p for p in pads if p is not target]

    def _synthetic_pad(x, y):
        """A default LANDING pad (square) at a free connect endpoint, so a manual connection to a
        spot with no DETECTED pad still ends in a proper contact pad (with overhang) instead of a
        bare line end. Sized comfortably larger than the widened lead; the user can edit it."""
        from beamxplorer.electrodes.pads import Pad
        ep = {**state["elec_params"]}
        ppu = state["scale"]["ppu"] if state["scale"] else 1.0
        wire_w = max(0.5, ep["wire_um"] * ppu) / 2.0
        wide = max(wire_w, ep["wide_mult"] * wire_w)
        side = float(max(5.0 * wide, 14.0))
        x0, y0 = float(x) - side / 2.0, float(y) - side / 2.0
        bb = np.array([x0, y0, side, side], float)
        corners = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], float)
        return Pad(center=np.array([float(x), float(y)], float), bbox=bb, area=side * side,
                   corners=corners)

    def _draw_connect_marker(anchor):
        _clear_connect_marker()
        (m,) = ax.plot([anchor[0]], [anchor[1]], marker="o", ms=9, mfc="none",
                       mec="#00e5ff", mew=2.0, zorder=20)
        state["connect_art"] = m

    def _clear_connect_marker():
        m = state.get("connect_art")
        if m is not None:
            try:
                m.remove()
            except Exception:
                pass
        state["connect_art"] = None

    def _cancel_connect():
        state["connect"] = None
        _clear_connect_marker()
        canvas.draw_idle()

    def connect_click(x, y):
        """HYBRID two-click connect. 1st click sets the start, 2nd the end. If the START is a
        device TERMINAL and the END is a detected PAD, route a proper obstacle-aware lead
        (terminal->pad). If EITHER endpoint is a FREE point, just draw a line between the two
        clicked points -- it NEVER fails silently. Esc / leaving the mode cancels a pending
        start."""
        pend = state.get("connect")
        if pend is None:
            term = _terminal_at(x, y)
            state["connect"] = {"p1": (float(x), float(y)), "term": term}
            _draw_connect_marker(term[1] if term is not None else np.array([x, y], float))
            canvas.draw_idle()
            _status("connect: start set (%s) - click the end point (Esc cancels)"
                    % ("terminal" if term is not None else "free point"))
            return
        term = pend["term"]; p1 = np.asarray(pend["p1"], float)
        pad, others = _pad_under(x, y)
        if term is not None and pad is not None:      # terminal -> pad: keep the smart routing
            msg = connect_route(term[0], term[1], term[2], pad, other_pads=others)
            if msg:                                   # blocked -> ALWAYS draw a direct line
                _draw_free_line(term[0], term[1], tuple(pad.center))
                _status(f"connect: routing blocked ({msg}); drew a direct line instead - edit it")
            else:
                _status("connect: routed a lead (terminal -> pad)")
        elif term is not None and pad is None:        # terminal -> FREE spot: land in a NEW pad
            spad = _synthetic_pad(x, y)                # (with overhang) instead of a bare line end
            msg = connect_route(term[0], term[1], term[2], spad)
            if msg:                                    # blocked -> fall back to a direct line
                _draw_free_line(term[0], term[1], (float(x), float(y)))
                _status(f"connect: routing blocked ({msg}); drew a direct line instead - edit it")
            else:
                _status("connect: routed a lead to a new landing pad (overhang)")
        else:                                         # FREE start -> just draw a line
            tid = _nearest_flake_id(p1)
            if tid is None:
                _cancel_connect(); _status("connect: draw a flake first"); return
            end = np.asarray(pad.center, float) if pad is not None else np.array([x, y], float)
            msg = _draw_free_line(tid, p1, end)
            _status("connect: drew a line between the two points"
                    if not msg else f"connect: {msg}")
        _cancel_connect()

    def regenerate_all():
        """Re-route every electrode set so none cross — a few passes let a blocking
        set move aside for another (each pass each set avoids the others' current
        routes). Geometry only: each set keeps its own frozen params/pattern, so
        a re-route never adopts new global-panel values."""
        ids = [t["id"] for t in state["tris"] if t.get("elec_geom")]
        if not ids:
            _status("no electrodes to re-route"); return
        for _ in range(2):                             # a couple of full passes, then TARGET the
            for tid in ids:                            # devices that still cross (cheaper + settles
                if _find(tid) is not None:             # the hard cases the blind passes miss)
                    generate_electrodes(tid)
        rem = _settle_crossings(passes=5)
        _status(f"re-routed {len(ids)} set(s); "
                + ("no crossings" if not rem else f"{rem} device(s) still cross - hand-edit"))

    def generate_selected_electrodes():
        bad = _params_to_state()                   # read the always-on params first
        if bad:
            messagebox.showerror("Electrode parameters",
                                 "Not a number: " + ", ".join(bad))
            return
        sel = tree.selection()
        if not sel:
            messagebox.showinfo("Electrodes", "Select a triangle first "
                                "(click it, or press G with the cursor over the image).")
            return
        # Generate ONLY the selected flakes; they route around the OTHER (frozen)
        # sets via obstacles, so already-generated patterns are not disturbed. Two
        # passes when several are selected so the batch also avoids itself. A new
        # flake adopts the current global params (then freezes); a flake that was
        # already generated keeps its frozen params (G won't re-apply new globals).
        passes = 2 if len(sel) > 1 else 1
        for _ in range(passes):
            for iid in sel:
                if _find(int(iid)) is not None:
                    generate_electrodes(int(iid))
        # auto-settle any CROSS-device crossing the new set(s) introduced (a device routed before
        # another existed can cross it) -- re-route the crossing devices so they dogleg aside.
        rem = _settle_crossings()
        if rem:
            _status(f"note: {rem} device(s) still cross another lead - Re-route all or hand-edit")
        fails = [(int(i), _find(int(i))) for i in sel]
        fails = [(tid, t.get("elec_msg")) for tid, t in fails
                 if t is not None and t.get("elec_geom") is None]
        if fails:
            _elec_fail_dialog(fails, force_fn=lambda ids: _regen_forced(ids))

    def _regen_forced(ids):
        """Re-generate the given flakes IGNORING the routing restrictions (force=True), then
        report any that still can't produce a geometry at all (e.g. no pads)."""
        for tid in ids:
            if _find(tid) is not None:
                generate_electrodes(tid, force=True)
        still = [tid for tid in ids
                 if _find(tid) is not None and _find(tid).get("elec_geom") is None]
        _status(f"forced generation on {len(ids)} flake(s)"
                + (f"; {len(still)} still impossible (no pads?)" if still else
                   " (restrictions ignored -- check for shorts, then hand-edit)"))

    def _elec_fail_dialog(fails, force_fn):
        """On a failed generation, let the USER decide: proceed by IGNORING the restriction
        (force -- may short, they then hand-edit) or cancel/conceal. Not a plain error box."""
        ids = [tid for tid, _m in fails]
        dlg = tk.Toplevel(root); dlg.title("Electrode generation blocked")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        tk.Label(dlg, text="Some flakes hit a restriction:", bg="#1e1e1e", fg="white",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        msg = "\n".join(f"  #{tid}: {m or 'could not generate'}" for tid, m in fails)
        tk.Label(dlg, text=msg, bg="#1e1e1e", fg="#e0e0e0", justify="left",
                 font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(0, 6))
        tk.Label(dlg, text="You can generate anyway (ignore the restriction -- leads may\n"
                 "overlap / cross a pad / parallel-connect; you then hand-edit), or cancel.",
                 bg="#1e1e1e", fg="#f0a000", justify="left",
                 font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(0, 8))
        row = tk.Frame(dlg, bg="#1e1e1e"); row.pack(fill=tk.X, padx=12, pady=(0, 10))

        def _proceed():
            dlg.destroy(); force_fn(ids)

        def _diag():                                   # SHOW the failed attempt + why (first flake)
            dlg.destroy()
            if ids:
                tree.selection_set(str(ids[0])); diagnose_selected()
        tk.Button(row, text="Generate anyway (ignore restriction)", command=_proceed).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(row, text="Diagnose (show what failed)", command=_diag).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=4)
        tk.Button(row, text="Cancel", command=dlg.destroy).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        return dlg

    def adjust_selected():
        """Re-apply the CURRENT global parameter panel (+ pattern) to the SELECTED
        existing set(s) and re-route only them. This is the *only* path that pushes
        new params onto an already-generated pattern; other sets stay frozen.
        Ctrl-click (canvas or list) selects several at once."""
        sel = tree.selection()
        if not sel:
            messagebox.showinfo("Adjust", "Select set(s) to adjust "
                                "(Ctrl-click for multiple).")
            return
        bad = _params_to_state()
        if bad:
            messagebox.showerror("Electrode parameters",
                                 "Not a number: " + ", ".join(bad)); return
        pat = ELECTRODE_PATTERNS.get(pattern_var.get(), "fet2")
        ids = [int(i) for i in sel]
        for _ in range(2 if len(ids) > 1 else 1):   # settle the adjusted batch
            for tid in ids:
                t = _find(tid)
                if t is None:
                    continue
                t["eparams"] = dict(state["elec_params"])   # overwrite the frozen
                t["epattern"] = pat                          # params + pattern
                generate_electrodes(tid)
        _status(f"adjusted {len(ids)} set(s) to current parameters")

    _PARAM_ROWS = [("Pad overhang (µm)", "overhang_um"),
                   ("Contact line width (µm)", "wire_um"),
                   ("Parallel spacing (µm)", "gap_um"),
                   ("Lead widen factor (×)", "wide_mult"),
                   ("Pad-detect threshold (0-1)", "pad_thresh"),
                   ("Gen timeout (s)", "timeout_s"),
                   ("Parallel terminals N (fetN)", "n_terminals"),
                   ("FETN channel width um (0=off)", "chan_w_um"),
                   ("Hall probe pairs (hallbar)", "hall_pairs"),
                   ("Hall transverse spacing (um)", "hall_spacing_um"),
                   ("Parallel rotation (deg)", "elec_rot_deg"),
                   ("Etch stray shorts (1=on,0=off)", "etch_shorts"),
                   ("Avoid particles (1=on,0=off)", "avoid_particles")]

    # Which patterns each param is RELEVANT to (so the panel hides the rest). A key absent
    # here applies to every pattern; keys listed here show only for their patterns.
    _PARAM_PATTERNS = {"n_terminals": {"fetn"}, "chan_w_um": {"fetn"},
                       "elec_rot_deg": {"fet2", "fetn"},
                       "hall_pairs": {"hallbar"}, "hall_spacing_um": {"hallbar"}}

    def _param_applies(key, pat):
        pats = _PARAM_PATTERNS.get(key)
        return pats is None or pat in pats

    def _param_form(dlg, values, with_pattern=None):
        """Build the shared parameter entries (and optional pattern picker) on
        ``dlg``. Returns ``(entries, pattern_var_or_None, n_rows)``."""
        r0 = 0; pvar = None
        if with_pattern is not None:
            tk.Label(dlg, text="Pattern", bg="#1e1e1e", fg="white").grid(
                row=0, column=0, sticky="e", padx=6, pady=3)
            code2label = {v: k for k, v in ELECTRODE_PATTERNS.items()}
            pvar = tk.StringVar(value=code2label.get(with_pattern, list(ELECTRODE_PATTERNS)[0]))
            ttk.Combobox(dlg, textvariable=pvar, values=list(ELECTRODE_PATTERNS),
                         state="readonly", width=20).grid(row=0, column=1, padx=6)
            r0 = 1
        entries = {}
        for i, (label, key) in enumerate(_PARAM_ROWS):
            tk.Label(dlg, text=label, bg="#1e1e1e", fg="white").grid(
                row=r0 + i, column=0, sticky="e", padx=6, pady=3)
            e = tk.Entry(dlg, width=10); e.insert(0, f"{values[key]:g}")
            e.grid(row=r0 + i, column=1, padx=6); entries[key] = e
        return entries, pvar, r0 + len(_PARAM_ROWS)

    def _read_params(entries):
        return {k: float(entries[k].get()) for _, k in _PARAM_ROWS}

    param_vars = {}                                # bound by the always-on panel below

    def _params_to_state():
        """Read the always-on parameter panel into state['elec_params'] (called on
        G / Electrodes / Re-route, so generation always uses the current fields).
        Returns the list of fields that failed to parse (those are left unchanged)."""
        bad = []
        for _, k in _PARAM_ROWS:
            v = param_vars.get(k)
            if v is None:
                continue
            try:
                state["elec_params"][k] = float(v.get())
            except ValueError:
                bad.append(k)
        return bad

    def _refresh_param_panel():
        for _, k in _PARAM_ROWS:
            if k in param_vars:
                param_vars[k].set(f"{state['elec_params'][k]:g}")

    def edit_selected_params():
        """Active window for the SELECTED triangle's own electrode params + pattern
        (overrides the global defaults; 'Reset' reverts it to global)."""
        sel = tree.selection()
        if not sel:
            _status("select a triangle first"); return
        tid = int(sel[0]); t = _find(tid)
        if t is None:
            return
        _params_to_state()                         # base on the live global panel
        eff = {**state["elec_params"], **(t.get("eparams") or {})}
        pat = t.get("epattern") or ELECTRODE_PATTERNS.get(pattern_var.get(), "fet2")
        dlg = tk.Toplevel(root); dlg.title(f"Electrode params — triangle #{tid}")
        dlg.configure(bg="#1e1e1e"); dlg.transient(root)
        entries, pvar, nrow = _param_form(dlg, eff, with_pattern=pat)

        def apply_p():
            try:
                t["eparams"] = _read_params(entries)
            except ValueError:
                messagebox.showerror("Parameters", "All values must be numbers."); return
            t["epattern"] = ELECTRODE_PATTERNS.get(pvar.get(), "fet2")
            generate_electrodes(tid)               # window stays open for more tweaks
            _status(f"params updated for #{tid}")

        def reset_p():
            t["eparams"] = None; t["epattern"] = None
            dlg.destroy()
            if t.get("elec"):
                generate_electrodes(tid)
            _status(f"#{tid} reset to global params")

        tk.Button(dlg, text="Apply", command=apply_p).grid(row=nrow, column=0, pady=8)
        tk.Button(dlg, text="Reset to global", command=reset_p).grid(row=nrow, column=1, pady=8)
        tk.Button(dlg, text="Close", command=dlg.destroy).grid(
            row=nrow + 1, column=0, columnspan=2, pady=(0, 6))
        entries["overhang_um"].focus_set()

    tree.bind("<Double-1>", navigate_from_tree)    # double-click row -> go to it
    for text, cmd in (("Edit", edit_selected), ("Delete", delete_selected),
                      ("Electrodes (G)", generate_selected_electrodes),
                      ("Clear all", clear_all), ("Save PNG", save_png)):
        tk.Button(btns, text=text, command=cmd, width=8).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    # ---- electrode pattern selector + always-on parameters (poppable section) -----
    _param_body = _poppable("Pattern & parameters (µm)", fill=tk.X)
    prow = tk.Frame(_param_body, bg="#1e1e1e"); prow.pack(fill=tk.X, padx=8, pady=(6, 0))
    tk.Label(prow, text="Pattern:", bg="#1e1e1e", fg="white",
             font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
    ttk.Combobox(prow, textvariable=pattern_var, values=list(ELECTRODE_PATTERNS),
                 state="readonly", width=22).pack(side=tk.LEFT, padx=(6, 0))
    # A clean labelled PARAMETER FORM for the selected pattern -- one row per applicable param
    # (irrelevant ones hidden). (The stylized schematic preview was removed: a fixed legend can't
    # mirror the real radial-fan / scattered-pad layout, so it read as "wrong"; the row LABELS say
    # which knob is which. `draw_param_schematic` is kept GUI-free for standalone/doc PNGs.)
    diagram_entries = {}
    state["param_preview"] = None
    pgrid = tk.Frame(_param_body, bg="#1e1e1e"); pgrid.pack(fill=tk.X, padx=8, pady=(4, 0))
    pgrid.columnconfigure(0, weight=1)
    param_rows = {}                                # key -> (label widget, entry widget)
    for (label, key) in _PARAM_ROWS:
        lbl = tk.Label(pgrid, text=label, bg="#1e1e1e", fg="#cccccc", anchor="w")
        var = tk.StringVar(value=f"{state['elec_params'][key]:g}")
        param_vars[key] = var
        ent = tk.Entry(pgrid, textvariable=var, width=8)
        param_rows[key] = (lbl, ent)

    def _update_param_rows(*_):
        """Show only the params relevant to the selected pattern (hide the rest), gridded with no
        gaps. Called on build + on pattern change."""
        pat = ELECTRODE_PATTERNS.get(pattern_var.get(), "fet2")
        r = 0
        for (label, key) in _PARAM_ROWS:
            lbl, ent = param_rows[key]
            if _param_applies(key, pat):
                lbl.grid(row=r, column=0, sticky="w", padx=(0, 6), pady=1)
                ent.grid(row=r, column=1, sticky="e", pady=1)
                r += 1
            else:
                lbl.grid_remove(); ent.grid_remove()

    _draw_param_preview = _place_param_entries = _update_param_rows   # app-dict aliases (no-op prev)
    pattern_var.trace_add("write", _update_param_rows)
    _update_param_rows()                           # initial: show the default pattern's params
    tk.Label(_param_body, text="(applied to NEW sets on G; existing stay frozen)",
             bg="#1e1e1e", fg="#777777", font=("Segoe UI", 8)).pack(anchor="w", padx=8)
    badj = tk.Frame(_param_body, bg="#1e1e1e"); badj.pack(fill=tk.X, padx=8, pady=(2, 0))
    tk.Button(badj, text="Adjust selected to params", command=adjust_selected).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)

    btns2 = tk.Frame(_param_body, bg="#1e1e1e"); btns2.pack(fill=tk.X, padx=8, pady=(2, 6))
    tk.Button(btns2, text="Per-set params…",
              command=edit_selected_params).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    tk.Button(btns2, text="Diagnose (D)",
              command=diagnose_selected).pack(side=tk.LEFT, padx=1)
    tk.Button(btns2, text="Re-route all",
              command=regenerate_all).pack(side=tk.LEFT, padx=1)
    btns3 = tk.Frame(_param_body, bg="#1e1e1e"); btns3.pack(fill=tk.X, padx=8, pady=(0, 8))
    tk.Button(btns3, text="Clear marks", command=clear_marks).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    tk.Button(btns3, text="Save view…", command=save_view_dialog).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    tk.Button(btns3, text="Export GDS…", command=export_gds_dialog).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    btns4 = tk.Frame(_param_body, bg="#1e1e1e"); btns4.pack(fill=tk.X, padx=8, pady=(0, 8))
    tk.Button(btns4, text="Save project (Ctrl+S)…", command=save_project_dialog).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    tk.Button(btns4, text="Load project…", command=load_project_dialog).pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=1)

    # ---- Layers panel (AutoCAD-style: colour + visibility per class) -------
    _layer_body = _poppable("Layers (Targets / Electrodes / Pads / marks)", fill=tk.X)
    lwrap = tk.Frame(_layer_body, bg="#1e1e1e"); lwrap.pack(fill=tk.X, padx=8)
    lcols = ("name", "vis", "n")
    layer_tree = ttk.Treeview(lwrap, columns=lcols, show="headings", height=5,
                              selectmode="browse")
    for cid, txt, wd in (("name", "Layer", 160), ("vis", "State", 70), ("n", "#", 36)):
        layer_tree.heading(cid, text=txt)
        layer_tree.column(cid, width=wd, anchor="w", stretch=(cid == "name"))
    layer_tree.pack(fill=tk.X)
    state["layer_tree"] = layer_tree
    layer_tree.bind("<<TreeviewSelect>>",
                    lambda e: state.update(active_layer=int(layer_tree.selection()[0]))
                    if layer_tree.selection() else None)
    layer_tree.bind("<Double-1>", lambda e: toggle_layer_visible())
    lbtns = tk.Frame(_layer_body, bg="#1e1e1e"); lbtns.pack(fill=tk.X, padx=8, pady=(2, 8))
    for txt, cmd in (("New", lambda: new_layer()), ("Del", lambda: delete_layer()),
                     ("Color", lambda: set_layer_color()),
                     ("Show/Hide", lambda: toggle_layer_visible()),
                     ("Rename", lambda: rename_layer())):
        tk.Button(lbtns, text=txt, command=cmd, width=6).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
    _refresh_layers()

    # Manual-draw + scale-calibration tools, stacked VERTICALLY in the left mode bar. The
    # hotkey (if any) is shown in the label so it needn't be memorised (also in ? cheat-sheet).
    tk.Label(modebar, text="Tools", bg="#1e1e1e", fg="white",
             font=("Segoe UI", 10, "bold")).pack(side=tk.TOP, pady=(8, 4), padx=6)
    tk.Button(modebar, text="Load image (Ctrl+O)", command=load_image_dialog).pack(
        side=tk.TOP, fill=tk.X, padx=6, pady=(0, 6))
    tk.Button(modebar, text="Image -> Align layer", command=image_to_align_dialog).pack(
        side=tk.TOP, fill=tk.X, padx=6, pady=(0, 6))
    _MODEBTNS = (("Draw △", draw_var, toggle_draw), ("Set scale", scale_var, toggle_scale),
                 ("Mark (M)", mark_var, toggle_mark), ("Detect pads", pads_var, toggle_pads),
                 ("Smart select (X)", ss_var, toggle_smartsel),
                 ("Edit electrodes (E)", eedit_var, toggle_eedit),
                 ("Move centres (C)", ecenter_var, toggle_ecenter),
                 ("Connect (L)", connect_var, toggle_connect))
    for _txt, _var, _cmd in _MODEBTNS:
        tk.Checkbutton(modebar, text=_txt, variable=_var, command=_cmd, bg="#1e1e1e",
                       fg="#e0e0e0", selectcolor="#0a84ff", activebackground="#2a2a2a",
                       anchor="w").pack(side=tk.TOP, fill=tk.X, padx=6, pady=1)
    tk.Button(modebar, text="Save object (O)", command=save_object).pack(
        side=tk.TOP, fill=tk.X, padx=6, pady=(6, 1))
    tk.Label(modebar, text="Generate: G   Palette: Ctrl+P   Console: `   Help: ?",
             bg="#1e1e1e", fg="#888888", font=("Segoe UI", 7), anchor="w",
             wraplength=150, justify="left").pack(side=tk.TOP, fill=tk.X, padx=6, pady=(6, 2))
    tk.Label(modebar, text="Mark shape:", bg="#1e1e1e", fg="#cccccc", anchor="w").pack(
        side=tk.TOP, fill=tk.X, padx=6, pady=(6, 0))
    ttk.Combobox(modebar, textvariable=mark_shape_var, values=list(MARK_SHAPES),
                 state="readonly", width=10).pack(side=tk.TOP, fill=tk.X, padx=6, pady=1)

    app = {"root": root, "state": state, "ax": ax, "canvas": canvas, "tree": tree,
           "fit_or_toggle": fit_or_toggle, "add_triangle": add_triangle,
           "remove_triangle": remove_triangle, "set_vertices": set_vertices,
           "clear_all": clear_all, "delete_selected": delete_selected,
           "edit_selected": edit_selected, "navigate_to": navigate_to,
           "apply_view": apply_view, "render_view": render_view, "pan_key": pan_key,
           "resample": _do_resample, "set_mode": set_mode, "draw_point": _draw_add_point,
           "add_mark": _add_mark, "clear_marks": clear_marks, "save_view": save_view,
           "save_project": save_project, "load_project": load_project,
           "cancel_mark_drag": _cancel_mark_drag, "detect_pads_at": detect_pads_at,
           "smart_select_at": smart_select_at, "save_ss": _save_ss, "save_object": save_object,
           "image_to_align_layer": image_to_align_layer, "clear_align": clear_align,
           "image_to_align_dialog": image_to_align_dialog, "draw_align": _draw_align,
           "set_ss_mode": set_ss_mode, "elec_vertex_at": _elec_vertex_at,
           "elec_move_vertex": _elec_move_vertex, "elec_center_at": _elec_center_at,
           "elec_move_center": _elec_move_center, "draw_elec_handles": _draw_elec_handles,
           "elec_poly_at": _elec_poly_at, "elec_delete_poly": _elec_delete_poly,
           "elec_context_actions": _elec_context_actions,
           "pop_out_panel": _pop_out_panel, "paned": paned, "panel": panel,
           "elec_edge_at": _elec_edge_at, "elec_insert_vertex": _elec_insert_vertex,
           "elec_remove_vertex": _elec_remove_vertex, "elec_center_seg_at": _elec_center_seg_at,
           "elec_insert_center": _elec_insert_center, "elec_remove_center": _elec_remove_center,
           "regen_forced": _regen_forced, "elec_fail_dialog": _elec_fail_dialog,
           "elec_handle_points": _elec_handle_points, "show_hotkeys": _show_hotkeys,
           "open_palette": _open_palette, "open_repl": _open_repl, "commands": COMMANDS,
           "load_source": load_source, "load_image_dialog": load_image_dialog,
           "export_gds": export_gds, "export_gds_dialog": export_gds_dialog,
           "save_view_dialog": save_view_dialog, "update_scalebar": _update_scalebar,
           "new_layer": new_layer, "delete_layer": delete_layer,
           "set_layer_color": set_layer_color, "toggle_layer_visible": toggle_layer_visible,
           "rename_layer": rename_layer, "refresh_layers": _refresh_layers,
           "generate_electrodes": generate_electrodes, "pattern_var": pattern_var,
           "param_vars": param_vars, "param_rows": param_rows,
           "diagram_entries": diagram_entries, "place_param_entries": _place_param_entries,
           "diagnose_selected": diagnose_selected, "clear_diagnosis": _clear_diagnosis,
           "update_param_rows": _update_param_rows, "params_to_state": _params_to_state,
           "draw_param_preview": _draw_param_preview, "draw_param_schematic": draw_param_schematic,
           "refresh_param_panel": _refresh_param_panel,
           "generate_selected_electrodes": generate_selected_electrodes,
           "adjust_selected": adjust_selected,
           "edit_selected_params": edit_selected_params,
           "regenerate_all": regenerate_all,
           "crossing_ids": _crossing_ids, "settle_crossings": _settle_crossings,
           "connect_click": connect_click, "connect_route": connect_route,
           "terminal_at": _terminal_at, "pad_under": _pad_under,
           "draw_free_line": _draw_free_line, "nearest_flake_id": _nearest_flake_id,
           "cancel_connect": _cancel_connect,
           "apply_scale": apply_scale, "scale_finalize": _scale_finalize,
           "on_press": on_press, "on_motion": on_motion, "on_release": on_release}
    root._recognize = app

    if _return_app:                                # test hook (no mainloop)
        return app

    print(f"loaded {path.name} ({W}x{H}) - double-click a flake to select/deselect; "
          f"drag / WASD / arrows to pan; scroll to zoom; double-click a row to "
          f"navigate; 'Draw' / 'Set scale' in the toolbar; edit/delete in the panel")
    root.deiconify()
    root.mainloop()
    return 0


# --------------------------------------------------------------------- CLI

def _default_out(path: Path, info: dict, method: str) -> str:
    mode = info.get("mode")
    tag = {"full": "_full", "downscale": "_ds", "crop": ""}.get(mode, "")
    if info.get("auto_cropped"):
        tag = ""
    return str(path.with_name(path.stem + tag + f"_detected_{method}.png"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="recognize.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=None,
                    help="image file, or a folder (largest image inside)")
    ap.add_argument("--index", type=int, default=None,
                    help="index into the sample database (see --list)")
    ap.add_argument("--list", action="store_true",
                    help="list images in the sample database and exit")
    ap.add_argument("--ask", action="store_true", help="pick an image via a file dialog")
    ap.add_argument("--gui", action="store_true",
                    help="open an interactive window: file dialog to load, then "
                         "double-click flakes to select triangles (drag/WASD/arrows "
                         "to pan, scroll to zoom)")
    ap.add_argument("--win", type=int, default=700,
                    help="GUI: half-size (px) of the native-res window fit per click")
    ap.add_argument("--method", choices=["v1", "v2", "dl"], default="v2",
                    help="detector: v2 robust ensemble (default), v1, or dl "
                         "(deep-learning / prompt segmenter -> arbitrary flake masks)")
    ap.add_argument("--dl-backend", default=None, dest="dl_backend",
                    choices=["onnx", "sam", "mobilesam", "fastsam", "grabcut"],
                    help="--method dl: force a segmenter backend (default: best available, "
                         "neural first, else the classical grabcut prompt reference)")
    ap.add_argument("--drop-contamination", action="store_true", dest="drop_contamination",
                    help="--method dl: discard flakes classified as irregular resist remnant")
    ap.add_argument("--crop", type=int, default=0,
                    help="native-resolution crop side in px (0 = auto for huge images)")
    ap.add_argument("--center", type=int, nargs=2, metavar=("X", "Y"), default=None,
                    help="crop center in source pixels (default: image center)")
    ap.add_argument("--downscale", type=float, default=0,
                    help="shrink the whole image by this factor instead of cropping")
    ap.add_argument("--full", action="store_true",
                    help="load the whole image at native size (RAM-heavy)")
    ap.add_argument("--out", default=None, help="overlay PNG path")
    ap.add_argument("--autogen", action="store_true",
                    help="HEADLESS auto-generation: detect flakes + pads and route electrodes "
                         "on ALL of them with multi-pass coverage optimization; prints coverage")
    ap.add_argument("--pattern", default="fet2",
                    help="--autogen electrode pattern: fet2 (default) / fetn / fet3 / hall / hallbar")
    ap.add_argument("--passes", type=int, default=4,
                    help="--autogen: coverage-optimization passes (re-route to relax congestion)")
    ap.add_argument("--timeout", type=float, default=5.0,
                    help="--autogen: per-flake routing timeout in seconds (bounds a batch run)")
    ap.add_argument("--min-side", type=float, default=0.0, dest="min_side",
                    help="--autogen: drop detected flakes smaller than this side (px) as noise")
    ap.add_argument("--parallel", action="store_true",
                    help="--autogen: run the independent coverage passes across CPU processes")
    ap.add_argument("--target", type=int, default=None,
                    help="--autogen: stop once N clean devices are placed (target-N mode)")
    ap.add_argument("--optimize", action="store_true",
                    help="--autogen: MAX-COVERAGE -- explore many orderings, keep the best packing")
    ap.add_argument("--scale", type=float, default=1.97,
                    help="pixels per micron (electrode params are entered in um)")
    # --- electrode-pattern geometry (--autogen; sizes in um, converted via --scale) ---
    ap.add_argument("--wire", type=float, default=1.0,
                    help="--autogen: contact/lead line width in um (narrow end at the flake)")
    ap.add_argument("--gap", type=float, default=1.0,
                    help="--autogen: process gap kept between adjacent leads, um")
    ap.add_argument("--overhang", type=float, default=7.0,
                    help="--autogen: generated pad overhang beyond the detected square, um")
    ap.add_argument("--widen", type=float, default=10.0, dest="widen",
                    help="--autogen: lead widen factor toward the pad (x wire width)")
    ap.add_argument("--pad-thresh", type=float, default=0.85, dest="pad_thresh",
                    help="--autogen: bright-pad detection threshold (0.70 merges the array)")
    ap.add_argument("--n-terminals", type=int, default=2, dest="n_terminals",
                    help="--autogen --pattern fetn: number of parallel contacts along the edge")
    ap.add_argument("--include-class", default=None, dest="include_class",
                    help="--autogen: TARGET GATE -- keep only crystalline_flake + these comma-sep "
                         "classes (e.g. bilayer,polycrystal); classified via flake_classifier "
                         "('' = strict crystalline-only)")
    args = ap.parse_args(argv)

    if args.list:
        samples = list_samples()
        if not samples:
            print(f"No images found under {SAMPLES_DIR}")
            return 1
        print(f"{len(samples)} image(s) under {SAMPLES_DIR.name}/:")
        for i, p in enumerate(samples):
            print(f"  [{i}] {p.relative_to(HERE)}")
        return 0

    if args.gui:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("The GUI needs matplotlib: pip install matplotlib", file=sys.stderr)
            return 2
        return gui_pick(args.image, index=args.index, method=args.method, win=args.win,
                        dl_backend=args.dl_backend)

    if args.autogen:                                    # headless batch auto-generation
        inc = None
        if args.include_class is not None:              # "" -> strict crystalline-only; else + list
            inc = [c.strip() for c in args.include_class.split(",") if c.strip()]
        try:
            autogen(args.image, index=args.index, method=args.method, pattern=args.pattern,
                    passes=args.passes, scale_ppu=args.scale, crop=args.crop,
                    center=args.center, downscale=args.downscale, full=args.full,
                    out=args.out, timeout_s=args.timeout, min_side_px=args.min_side,
                    parallel=args.parallel, target=args.target, optimize=args.optimize,
                    wire_um=args.wire, gap_um=args.gap, overhang_um=args.overhang,
                    wide_mult=args.widen, pad_thresh=args.pad_thresh,
                    n_terminals=args.n_terminals, include_classes=inc,
                    dl_backend=args.dl_backend, drop_contamination=args.drop_contamination)
        except (FileNotFoundError, IndexError) as e:
            print(str(e), file=sys.stderr)
            return 2
        return 0

    try:
        arr, info = load_image(args.image, index=args.index, ask=args.ask,
                               crop=args.crop, center=args.center,
                               downscale=args.downscale, full=args.full)
    except (FileNotFoundError, IndexError) as e:
        print(str(e), file=sys.stderr)
        return 2

    path = info["path"]
    out = args.out or _default_out(path, info, args.method)
    where = info.get("crop_box") or info.get("loaded_size") or info["source_size"]
    print(f"loaded {path.name}  ({info['mode']}: {where})")
    print(f"recognizing triangles ({args.method}) ...")

    t0 = time.time()
    r = recognize(arr, method=args.method, visualize=True, out_path=out,
                  dl_backend=args.dl_backend, drop_contamination=args.drop_contamination)
    dt = time.time() - t0

    print(f"detected {r.count} triangular flakes in {dt:.1f}s")
    if r.count:
        a = r.areas
        print(f"  flake area px^2: min {a.min():.0f}  median {np.median(a):.0f}  "
              f"max {a.max():.0f}")
    print(f"overlay -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
