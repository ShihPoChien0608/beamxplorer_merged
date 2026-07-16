"""AutoDraw helpers for the BeamXplorer Python SDK.

A starting point for a click-to-route / auto-layout tool ("AutoDraw") built
ENTIRELY over the external API - no app source required. It bridges the
camera-frame <-> design-geometry gap:

    bx.grab_frame()  -> decode_frame()       (PULL the chip image)
                     -> YOUR detect+route    (in pixels - the part you write)
                     -> pixels_to_microns()  (the only "glue": umPerPx)
                     -> write_gds()          (gdstk)
                     -> load_design_from_polys()   (SEND IT BACK)
                     -> place_design_at()    (pin it to the grabbed field)
                     -> bx.focus_to/slice/expose

KEY FACTS baked into these helpers (verified on the rig-side parser)
-------------------------------------------------------------------
1. grabFrame is bit-identical for full-res mono frames (downsample=1).
2. The pixel -> micron -> GDS -> loadDesign -> read round trip is loss-less
   to ~1 nm (the GDS database-unit quantization floor).
3. The loader NORMALISES every design so its bounding-box min corner lands
   at micron (0,0). Absolute position is therefore NOT carried by the GDS
   coordinates. `load_design_from_polys` returns the offset it applied so
   you can map design coords <-> loaded coords.
4. `expose` does NOT run "wherever the stage happens to be": the exposure
   path drives the stage to designPos + xyWarp + galvoOffset + alignOffset
   + waferDatum (absolute microns). To print over the field you imaged at
   stage position P, translate the loaded design there first -
   `place_design_at()` does the arithmetic (including compensating a stale
   alignOffset/waferDatum via `get_placement_info`). For multi-site
   placement, calibrate a pixel->stage map with `CameraStageCalibration`
   and drive `goto_wait`.

Optional dependencies (kept out of the core SDK):
    pip install beamxplorer[autodraw]       # numpy, pillow, gdstk
"""

from __future__ import annotations

import base64
import io
import math
import tempfile
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:                      # numpy is used pervasively; guard so `import
    import numpy as np    # beamxplorer` stays dependency-free.
except ImportError:       # pragma: no cover
    np = None             # type: ignore


def _need_numpy() -> None:
    if np is None:        # pragma: no cover
        raise ImportError(
            "AutoDraw helpers need numpy. Install with: "
            "pip install beamxplorer[autodraw]"
        )


# ----------------------------------------------------------------- scale

def um_per_px(bx, mag: Optional[object] = None,
              wavelength: Optional[object] = None) -> float:
    """Microns per camera pixel for the active (or given) objective.

    Reads getMagSettings.fields.umPerPx. This is the one calibration value
    the pixel<->micron conversion needs.
    """
    fields = bx.get_mag_settings(mag=mag, wavelength=wavelength)["fields"]
    return float(fields["umPerPx"])


# ------------------------------------------------------------- frame I/O

def decode_frame(resp: dict):
    """Decode a grab_frame() response dict into a HxW uint8 numpy array.

    Handles both formats:
      * 'png' (default, recommended) - decoded via Pillow.
      * 'raw' - base64 of the row-major uint8 buffer; reconstructed using
        the MATLAB column-major convention (frame is fr(:) of an HxW image).
    """
    _need_numpy()
    fmt = resp.get("format", "png")
    data = base64.b64decode(resp["dataBase64"])
    w = int(resp["width"])
    h = int(resp["height"])
    if fmt == "png":
        try:
            from PIL import Image
        except ImportError as e:   # pragma: no cover
            raise ImportError(
                "PNG frames need Pillow. Install: pip install beamxplorer[autodraw]"
            ) from e
        img = np.array(Image.open(io.BytesIO(data)).convert("L"))
        return img
    elif fmt == "raw":
        # MATLAB sends uint8(fr(:)) of an h-by-w image (column-major).
        arr = np.frombuffer(data, dtype=np.uint8)
        return arr.reshape((w, h)).T
    raise ValueError(f"unknown frame format: {fmt!r}")


def grab_image(bx, downsample: int = 1):
    """Grab one frame and return (image HxW uint8, effective_um_per_px).

    The effective scale already accounts for `downsample` so detection done
    on the (smaller) image still converts to correct microns.
    """
    resp = bx.grab_frame(format="png", downsample=int(downsample))
    img = decode_frame(resp)
    return img, um_per_px(bx) * float(downsample)


# ----------------------------------------------------- pixel <-> micron

def pixels_to_microns(polys_px: Sequence, image_shape: Tuple[int, int],
                      scale_um_per_px: float, origin: str = "center") -> List:
    """Convert pixel polygons -> micron polygons.

    polys_px      : sequence of Nx2 arrays/lists of [col, row] pixel coords.
    image_shape   : (H, W) of the frame the pixels are measured in.
    origin        : 'center' (image centre -> micron 0,0; the natural choice
                    when the stage is looking at the frame centre) or
                    'topleft' (top-left pixel -> micron 0,0).

    Image y runs DOWN, design y runs UP, so the row axis is flipped. The
    absolute offset is irrelevant to the loaded design anyway (see module
    docstring, fact 3) - it only sets where micron (0,0) sits in the frame.
    """
    _need_numpy()
    h, w = int(image_shape[0]), int(image_shape[1])
    if origin == "center":
        ox, oy = (w - 1) / 2.0, (h - 1) / 2.0
    elif origin == "topleft":
        ox, oy = 0.0, 0.0
    else:
        raise ValueError("origin must be 'center' or 'topleft'")
    out = []
    for poly in polys_px:
        p = np.asarray(poly, dtype=float)
        xs = (p[:, 0] - ox) * scale_um_per_px
        ys = (oy - p[:, 1]) * scale_um_per_px      # y flip
        out.append(np.column_stack([xs, ys]))
    return out


def microns_to_pixels(polys_um: Sequence, image_shape: Tuple[int, int],
                      scale_um_per_px: float, origin: str = "center") -> List:
    """Inverse of pixels_to_microns (handy for overlay/verification)."""
    _need_numpy()
    h, w = int(image_shape[0]), int(image_shape[1])
    ox, oy = ((w - 1) / 2.0, (h - 1) / 2.0) if origin == "center" else (0.0, 0.0)
    out = []
    for poly in polys_um:
        p = np.asarray(poly, dtype=float)
        cols = p[:, 0] / scale_um_per_px + ox
        rows = oy - p[:, 1] / scale_um_per_px
        out.append(np.column_stack([cols, rows]))
    return out


# --------------------------------------------------------------- GDS out

def write_gds(polys_um: Sequence, path: str, layer: int = 1,
              datatype: int = 0, cell: str = "AUTODRAW") -> str:
    """Write micron polygons to a .gds the BeamXplorer loader accepts.

    Uses uunit=1e-6 / dbunit=1e-9 (1 nm resolution) to match the app. Prefers gdstk when installed;
    otherwise falls back to the bundled dependency-free pure-Python GDSII writer
    (:mod:`beamxplorer._gdswrite`, same units) -- so the loop needs no binary wheel and runs on any
    Python (e.g. 3.14, where gdstk has no wheel yet). Polygons may be open; both writers close
    boundaries automatically.
    """
    try:
        import gdstk
    except ImportError:
        from . import _gdswrite                       # pure-Python fallback (struct + numpy only)
        polys = [p for p in polys_um if len(p) >= 3]
        return _gdswrite.write_gds_polys(path, polys, layer=int(layer),
                                         datatype=int(datatype), cell_name=cell[:32] or "AUTODRAW")
    lib = gdstk.Library(name="AUTODRAW", unit=1e-6, precision=1e-9)
    top = lib.new_cell(cell)
    for poly in polys_um:
        pts = [(float(x), float(y)) for x, y in poly]
        if len(pts) >= 3:
            top.add(gdstk.Polygon(pts, layer=int(layer), datatype=int(datatype)))
    lib.write_gds(path)
    return path


def load_design_from_polys(bx, polys_um: Sequence, layer: int = 1,
                           gds_path: Optional[str] = None,
                           exposure_layer: Optional[int] = None):
    """Write polys to a GDS, load it via the API, and report the loader's
    origin-normalisation.

    Returns (info, applied_offset_um) where:
      * info             - the loadDesign result ({file, layers, bbox, ...});
                           note bbox starts at [0, .., 0, ..] (normalised).
      * applied_offset_um- (dx, dy) the loader effectively subtracted = the
                           min corner of the polys you passed. A design point
                           you authored at micron (mx, my) sits at
                           (mx-dx, my-dy) in the loaded/sliced frame.
    """
    _need_numpy()
    if not polys_um:
        raise ValueError("no polygons to load")
    all_pts = np.vstack([np.asarray(p, dtype=float) for p in polys_um])
    applied = (float(all_pts[:, 0].min()), float(all_pts[:, 1].min()))

    if gds_path is None:
        fd, gds_path = tempfile.mkstemp(suffix=".gds")
        import os
        os.close(fd)
    write_gds(polys_um, gds_path, layer=layer)
    info = bx.load_design(gds_path, exposure_layer=exposure_layer or layer)
    return info, applied


def place_design_at(bx, applied_offset_um: Tuple[float, float],
                    stage_xy: Tuple[float, float],
                    registration_offset_um: Tuple[float, float] = (0.0, 0.0)
                    ) -> Tuple[float, float]:
    """Translate the loaded design so it prints over the imaged field.

    The loader normalises every design so its bounding-box min corner sits
    at micron (0,0) (see module docstring, fact 3), and the exposure path
    drives the stage to designPos + xyWarp + galvoOffset + alignOffset +
    waferDatum, NOT to wherever the stage already is (fact 4). So a design
    point authored at micron (0,0) - the frame centre, if you converted
    with `pixels_to_microns(..., origin="center")` - does NOT print at the
    sample location you imaged unless the loaded design is translated
    there first. This helper computes and applies that translation so the
    (0,0)-authored point prints at the sample location imaged at the frame
    centre when the stage was at `stage_xy`.

    applied_offset_um      - (dx, dy) returned by `load_design_from_polys`;
                             the min corner of the polys as-authored, which
                             the loader subtracted to normalise the design.
    stage_xy                - (x, y) stage position (microns) at which the
                             frame was grabbed - i.e. `bx.get_position()`
                             read immediately before/after the grab.
    registration_offset_um - measured camera-centre<->stage residual
                             (microns). Defaults to (0, 0) - a placeholder
                             until measured on the rig with
                             `examples/measure_registration.py`.

    Queries `bx.get_placement_info()` and subtracts alignOffset +
    waferDatum, because the expose path re-adds both when it drives the
    stage to designPos + xyWarp + galvoOffset + alignOffset + waferDatum -
    without the subtraction here, a nonzero (stale) alignOffset or
    waferDatum would shift the print. xyWarp and galvoOffset are NOT
    subtracted - they are calibration corrections that make "print under
    the camera centre" correct and must stay in the exposure path's sum.

    Calls `bx.translate_design(tx, ty)` and returns (tx, ty). Rotation is
    NOT handled - if the camera and stage axes carry any material
    rotation relative to each other, either keep it small or fold it into
    the routed geometry (see `CameraStageCalibration`).
    """
    try:
        placement = bx.get_placement_info()
        align = placement.get("alignOffset", (0.0, 0.0))
        datum = placement.get("waferDatum", (0.0, 0.0))
    except Exception:
        warnings.warn(
            "get_placement_info() failed - falling back to "
            "alignOffset=(0,0), waferDatum=(0,0). This is expected against "
            "a server that predates getPlacementInfo; on a rig with a "
            "nonzero alignOffset/waferDatum the placement will be off by "
            "that amount."
        )
        align = (0.0, 0.0)
        datum = (0.0, 0.0)

    # The server reports an unreadable offset as [NaN, NaN] (and NaN maps
    # to null in JSON) - either would poison the translation, so coerce any
    # non-finite pair to (0,0) loudly instead of calling
    # translate_design(nan, nan).
    align = _finite_pair_or_zero(align, "alignOffset")
    datum = _finite_pair_or_zero(datum, "waferDatum")

    tx = applied_offset_um[0] + stage_xy[0] + registration_offset_um[0] \
        - (align[0] + datum[0])
    ty = applied_offset_um[1] + stage_xy[1] + registration_offset_um[1] \
        - (align[1] + datum[1])
    bx.translate_design(tx, ty)
    return (tx, ty)


def _finite_pair_or_zero(v, name):
    """Coerce v to a finite (x, y) float pair; (0,0) + warning otherwise."""
    try:
        x, y = float(v[0]), float(v[1])
        if math.isfinite(x) and math.isfinite(y):
            return (x, y)
    except (TypeError, ValueError, IndexError):
        pass
    warnings.warn(
        f"get_placement_info() returned a non-finite {name} - treating it "
        "as (0,0); if the rig really carries a nonzero one, placement will "
        "be off by that amount."
    )
    return (0.0, 0.0)


# -------------------------------------------- pixel -> stage (multi-site)

@dataclass
class CameraStageCalibration:
    """Affine map from camera pixel (col,row) to stage micron (x,y).

        [x]   [a b][col]   [tx]
        [y] = [c d][row] + [ty]

    Needed ONLY for multi-site placement (move the stage so a chosen pixel
    lands under the beam). The basic single-field workflow does not need
    this - grab at stage position P, route, then `place_design_at(bx,
    applied, P)` pins the design to that field (exposure drives the stage
    to ABSOLUTE design coordinates; see module fact 4).

    `default()` gives a plausible placeholder (umPerPx scale, y-flip, no
    rotation, image centre -> current stage pos). On the rig, REPLACE it
    with `calibrate()` from >=3 measured pixel/stage correspondences; that
    captures rotation, reflection (image y is down) and scale that the
    placeholder assumes away.
    """
    M: "np.ndarray"   # 2x3

    @classmethod
    def default(cls, scale_um_per_px: float, image_shape: Tuple[int, int],
                stage_xy: Tuple[float, float]) -> "CameraStageCalibration":
        _need_numpy()
        h, w = int(image_shape[0]), int(image_shape[1])
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        a, d = scale_um_per_px, -scale_um_per_px   # +col->+x, +row->-y
        tx = stage_xy[0] - a * cx
        ty = stage_xy[1] - d * cy
        return cls(np.array([[a, 0.0, tx], [0.0, d, ty]], dtype=float))

    @classmethod
    def calibrate(cls, cam_pts: Sequence, stage_pts: Sequence
                  ) -> "CameraStageCalibration":
        """Least-squares affine fit from >=3 (pixel, stage) correspondences."""
        _need_numpy()
        cam = np.asarray(cam_pts, dtype=float)
        stg = np.asarray(stage_pts, dtype=float)
        if cam.shape[0] < 3:
            raise ValueError("need at least 3 correspondences for an affine fit")
        A = np.column_stack([cam[:, 0], cam[:, 1], np.ones(len(cam))])
        coef_x, *_ = np.linalg.lstsq(A, stg[:, 0], rcond=None)
        coef_y, *_ = np.linalg.lstsq(A, stg[:, 1], rcond=None)
        return cls(np.array([coef_x, coef_y], dtype=float))

    def apply(self, pts_px: Sequence):
        """Map Nx2 pixel coords -> Nx2 stage microns."""
        _need_numpy()
        p = np.asarray(pts_px, dtype=float).reshape(-1, 2)
        A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
        return A @ self.M.T
