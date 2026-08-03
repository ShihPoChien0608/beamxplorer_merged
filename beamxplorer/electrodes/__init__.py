"""AutoDraw electrode routing — Python port of the MATLAB ``dev/Autodraw`` R&D.

Point at a triangular 2D-material flake on a chip image, fit the triangle, and
auto-route three electrodes (two parallel + one perpendicular) to contact pads
with collision-aware tapered/chamfered pad routes — entirely in Python. The
output is pixel polygons, ready to feed back through the BeamXplorer external
API (``beamxplorer.autodraw.pixels_to_microns`` → ``write_gds`` → ``load_design``).

Quick start
-----------
>>> from beamxplorer.electrodes import autodraw_electrodes, render_overlay, default_image
>>> res = autodraw_electrodes(default_image(), click_xy=(900, 900))
>>> res.ok, res.msg
>>> render_overlay(default_image(), res, "overlay.png")

Or the one-call ``img -> polygons`` contract used by the AutoDraw starter:

>>> from beamxplorer.electrodes import detect_and_route
>>> polys_px = detect_and_route(img, click_xy=(x, y))   # list of Nx2 [col,row]

MATLAB → Python map
-------------------
    autodrawElectrodes.m        -> harness.autodraw_interactive (GUI),
                                   pipeline.autodraw_electrodes (head-less)
    detectContactPads.m         -> pads.detect_contact_pads
    detectMaterialTriangles.m   -> triangles_v1.detect_material_triangles
    pickTriangle.m              -> triangles_v1.pick_triangle
    assignElectrodes.m          -> assign.assign_electrodes
    drawElectrodeSet.m          -> route.build_electrode_set (no drawing)
    buildPadRoute.m             -> route.build_pad_route
    arcChamfer.m / offsetPolyline.m / lineSegmentIntersect.m /
    padPerpEntry.m / polygonsOverlap.m   -> geometry.*
    v2_detectMaterialTriangles.m -> triangles_v2.detect_material_triangles_v2
    v2_pickTriangleByClick.m     -> triangles_v2.pick_triangle_by_click_v2
    v2_pickTriangleHarness.m     -> harness.pick_triangle_harness_v2
    v2_segmentTriangles.m        -> triangles_v2.segment_triangles
    v2_fitTriangleRobust.m       -> triangles_v2.fit_triangle_robust
    v2_layerMasks.m              -> triangles_v2.layer_masks
    v2_orderCCW.m                -> geometry.order_ccw
    diagRoutes.m                 -> harness.diag_routes

Coordinates are ``[x, y] == [col, row]`` and **0-based** (one pixel off the
MATLAB 1-based output — negligible; the loader normalises the design origin).

Dependencies: numpy, scipy, scikit-image (and pillow). Install with
``pip install -e .[autodraw]``. The matplotlib harnesses additionally need
matplotlib (imported lazily).
"""

from __future__ import annotations

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import skimage  # noqa: F401
except ImportError as e:   # pragma: no cover
    raise ImportError(
        "beamxplorer.electrodes needs numpy, scipy and scikit-image. "
        "Install with: pip install beamxplorer[autodraw]"
    ) from e

from .assign import Assignment, Edge, assign_electrodes
# Device-level DRC: does a generated device short its own terminals? Pure geometry over a
# generate_electrode_polys result -- the check that was missing when _gen_hall shipped six
# galvanically-connected terminals for months.
from .drc import Violation, check_device, format_violations, has_shorts
# Which physical pad is which terminal, in microns -- the sidecar that keeps a
# fabricated chip readable once the micrograph is closed.
from .terminalmap import build_terminal_map, sidecar_path, write_terminal_map
# A named fabrication process in microns -- the one place the physical numbers live,
# and the only place they turn into pixels.
from .process import BUILTIN_PROFILES, ProcessProfile, default_profile
from .geometry import (arc_chamfer, line_segment_intersect, offset_polyline,
                       order_ccw, pad_perp_entry, polygons_overlap)
from .pads import Pad, detect_contact_pads
from .pipeline import (AutodrawError, AutodrawResult, ask_for_image,
                       autodraw_electrodes, bundled_sample_image, default_image,
                       detect_and_route, render_overlay, resolve_image,
                       sample_materials_dir)
from .route import (ElectrodeSet, Route, build_electrode_set, build_pad_route,
                    route_pads)
from .triangles_v1 import (DetectResult, detect_material_triangles,
                           pick_triangle)
from .triangles_v2 import (Candidate, detect_material_triangles_v2,
                           fit_triangle_robust, layer_masks,
                           pick_triangle_by_click_v2, segment_triangles)
# Pluggable recogniser (method='v1'|'v2'|'dl'). Core-only deps at import time;
# the DL backends (OpenCV / ONNX / SAM) are pulled in lazily by 'dl' — see
# beamxplorer.electrodes.dl_backends. Both stay importable without the extras.
from .recognizer import (FlakeSegment, classify_flake, detect_flakes,
                         mask_to_polygon, mask_to_triangle, segment_flake)
# Whole-image tiled scan: every target with its editable outline, memory-bounded on a 129 MP
# wafer map (the batch detector OOMs full-frame). Routing is NOT implied -- outline first.
from .imsource import ArraySource, as_source, open_source
from .scan import (ScanProgress, ScanResult, ShapeFilters, Target, find_targets,
                   scan_image)

__all__ = [
    # orchestration
    "autodraw_electrodes", "detect_and_route", "render_overlay",
    "AutodrawResult", "AutodrawError", "default_image", "sample_materials_dir",
    "bundled_sample_image", "ask_for_image", "resolve_image",
    # detection
    "detect_contact_pads", "Pad",
    "detect_material_triangles", "pick_triangle", "DetectResult",
    "detect_material_triangles_v2", "pick_triangle_by_click_v2",
    "segment_triangles", "fit_triangle_robust", "layer_masks", "Candidate",
    # pluggable recogniser (v1/v2/dl) + mask geometry + classification
    "segment_flake", "detect_flakes", "FlakeSegment", "classify_flake",
    "mask_to_polygon", "mask_to_triangle",
    # whole-image tiled scan + the region sources it reads through
    "find_targets", "scan_image", "Target", "ShapeFilters", "ScanResult",
    "ScanProgress", "open_source", "as_source", "ArraySource",
    # assignment + routing
    "assign_electrodes", "Assignment", "Edge",
    "build_electrode_set", "ElectrodeSet", "build_pad_route", "route_pads",
    "Route",
    # geometry helpers
    "line_segment_intersect", "offset_polyline", "arc_chamfer",
    "pad_perp_entry", "polygons_overlap", "order_ccw",
    # device-level DRC (shorted terminals)
    "check_device", "has_shorts", "format_violations", "Violation",
    # terminal map sidecar
    "build_terminal_map", "write_terminal_map", "sidecar_path",
    # fabrication process profile (um)
    "ProcessProfile", "BUILTIN_PROFILES", "default_profile",
]
