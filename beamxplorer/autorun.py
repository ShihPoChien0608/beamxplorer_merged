"""Autonomous multi-site AutoDraw runs over the BeamXplorer API (project M3).

Turns a chip scan (or an explicit site list) into a driven sequence: for each site, move the stage
there, grab the field, route the device, load the design, and -- only when you mean it -- expose.
Emission is GATED behind ``dry_run`` so nothing focuses/slices/fires the laser until you pass
``dry_run=False``.

    scan_chip ──► plan (stage sites via CameraStageCalibration) ──► run_plan:
        per site:  gotoWait ─► grabFrame ─► detect_and_route ─► pixels→microns
                   ─► loadDesign ─► [dry_run? stop : focusTo ─► slice ─► expose]

Recognition/routing lives in :mod:`beamxplorer.electrodes`; pixel→stage placement in
:class:`beamxplorer.autodraw.CameraStageCalibration`; the machine is driven through the SDK client.
A per-site failure never aborts the run -- it is recorded in the returned :class:`SiteResult` list.

Needs the ``[autodraw]`` extras. This module is opt-in: ``import beamxplorer`` does not pull it in.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

try:                       # numpy powers the whole-chip mosaic/placement math;
    import numpy as np     # guard so plain ``import beamxplorer.autorun`` still
except ImportError:        # imports on a numpy-free interpreter (the module is
    np = None              # opt-in and only *used* with the [autodraw] extras).

from . import autodraw as ad


def _need_np() -> None:
    if np is None:         # pragma: no cover
        raise ImportError(
            "beamxplorer.autorun whole-chip helpers need numpy. Install with: "
            "pip install beamxplorer[autodraw]"
        )


@dataclass
class Site:
    """One field to visit. ``stage_xy`` is the (x, y) stage micron target; ``pixel`` is the source
    overview pixel it came from (if planned from a scan); ``label`` is for logging."""
    index: int
    stage_xy: Tuple[float, float]
    label: str = ""
    pixel: Optional[Tuple[float, float]] = None


@dataclass
class SiteResult:
    """Outcome for one site. ``status`` ∈ {``exposed``, ``routed``, ``no_device``, ``error``}."""
    site: Site
    status: str
    n_polys: int = 0
    msg: str = ""
    design_offset_um: Optional[Tuple[float, float]] = None


def plan_from_stage_points(points: Sequence[Sequence[float]]) -> List[Site]:
    """A visit plan from explicit ``(x, y)`` stage-micron targets."""
    return [Site(index=i, stage_xy=(float(x), float(y)), label=f"site{i}")
            for i, (x, y) in enumerate(points)]


def plan_from_scan(chipmap, calib) -> List[Site]:
    """A visit plan from a :class:`~beamxplorer.electrodes.coordmap.ChipMap`: each indexed site's
    overview pixel is mapped to a stage target through ``calib`` (a
    :class:`~beamxplorer.autodraw.CameraStageCalibration`)."""
    sites: List[Site] = []
    for k, s in enumerate(chipmap.sites):
        stage = calib.apply([s["pixel"]])[0]
        sites.append(Site(index=k, stage_xy=(float(stage[0]), float(stage[1])),
                          label=f"({s['col']},{s['row']})#{s['serial']}", pixel=s["pixel"]))
    return sites


def run_plan(bx, plan: Sequence[Site], *, pattern: str = "fet2", dry_run: bool = True,
             downsample: int = 1, layer: int = 1, gen_kwargs: Optional[dict] = None,
             on_event: Optional[Callable[..., None]] = None, focus_timeout: float = 60.0,
             slice_timeout: float = 300.0, expose_timeout: float = 3600.0) -> List[SiteResult]:
    """Drive the machine through ``plan``.

    Per site: ``gotoWait`` → ``grabFrame`` → ``detect_and_route`` (``pattern``) → pixels→microns →
    ``loadDesign`` → (``dry_run`` ? stop : ``focusTo`` → ``slice`` → ``expose``).

    **Emission is gated:** with ``dry_run=True`` (the default) NOTHING focuses, slices or exposes --
    every site is routed and loaded so you can inspect the design in the app, but no laser fires.
    Pass ``dry_run=False`` only on a ready rig. A per-site problem (no flake, load error, motion
    error) is recorded in that site's :class:`SiteResult`; it never aborts the whole run.
    ``on_event(kind, site=...)`` is an optional progress hook (kinds: goto/grab/routed/skip/expose).
    """
    from .electrodes import detect_and_route
    from .electrodes.pipeline import AutodrawError

    gen_kwargs = gen_kwargs or {}

    def ev(kind, **kw):
        if on_event is not None:
            on_event(kind, **kw)

    results: List[SiteResult] = []
    for site in plan:
        ev("goto", site=site)
        try:
            bx.goto_wait(x=site.stage_xy[0], y=site.stage_xy[1])
        except Exception as e:                       # motion refused / interlock / timeout
            results.append(SiteResult(site, "error", msg=f"goto failed: {e}"))
            continue

        ev("grab", site=site)
        img, upp = ad.grab_image(bx, downsample=downsample)
        try:
            polys_px = detect_and_route(img, pattern=pattern, **gen_kwargs)
        except AutodrawError as e:                   # no routable flake at this field -> skip
            results.append(SiteResult(site, "no_device", msg=str(e)))
            ev("skip", site=site, reason=str(e))
            continue

        polys_um = ad.pixels_to_microns(polys_px, img.shape, upp, origin="center")
        try:
            info, off = ad.load_design_from_polys(bx, polys_um, layer=layer)
        except ImportError as e:                     # gdstk missing -> can't write/load GDS
            results.append(SiteResult(site, "routed", n_polys=len(polys_px),
                                      msg=f"design not loaded (no gdstk): {e}"))
            ev("routed", site=site)
            continue
        except Exception as e:
            results.append(SiteResult(site, "error", n_polys=len(polys_px),
                                      msg=f"load failed: {e}"))
            continue

        if dry_run:                                  # GATE: routed + loaded, but no emission
            results.append(SiteResult(site, "routed", n_polys=len(polys_px),
                                      design_offset_um=(float(off[0]), float(off[1])),
                                      msg="dry run (not exposed)"))
            ev("routed", site=site)
            continue

        ev("expose", site=site)                      # LIVE emission (dry_run=False)
        # expose() runs the machine's own autofocus + offset per the app Settings (same as the GUI
        # 'Expose!'), so no focus_to is needed -- just slice then expose. (Verified on the rig: a
        # single-writefield expose took ~10.6 s, i.e. autofocus + write, with a good focus.)
        bx.slice(timeout=slice_timeout)
        bx.expose(timeout=expose_timeout)
        results.append(SiteResult(site, "exposed", n_polys=len(polys_px),
                                  design_offset_um=(float(off[0]), float(off[1]))))
    return results


def scan_and_run(bx, calib, *, downsample: int = 1, pattern: str = "fet2", dry_run: bool = True,
                 scale_ppu: float = 1.97, pad_thresh: float = 0.85, detect_align: bool = True,
                 on_event: Optional[Callable[..., None]] = None, **run_kwargs):
    """End-to-end: grab one overview frame, :func:`scan_chip` it into a global grid + alignment
    crosses, plan a visit over the indexed sites, then :func:`run_plan`. Returns
    ``(chipmap, results)``. The overview frame must show the pad array (for a big chip, grab at a low
    magnification / large field). Emission stays gated by ``dry_run``.
    """
    from .electrodes import coordmap as cm

    img, _upp = ad.grab_image(bx, downsample=downsample)
    chipmap = cm.scan_chip(img, scale_ppu=scale_ppu, pad_thresh=pad_thresh,
                           detect_align=detect_align)
    if not chipmap.ok:
        return chipmap, []
    plan = plan_from_scan(chipmap, calib)
    results = run_plan(bx, plan, pattern=pattern, dry_run=dry_run, downsample=downsample,
                       on_event=on_event, **run_kwargs)
    return chipmap, results


# ======================================================================================
#  WHOLE-CHIP (headless) orchestration
#  --------------------------------------------------------------------------------------
#  ``run_plan`` above visits one camera field per site (goto -> grab -> route). The chip
#  loop below instead works from a *whole-chip overview*:
#
#      scan a region (stage-move grid + register stitch)  OR  ingest a Map mosaic image
#          -> MosaicMap (image + pixel->stage affine)
#      -> build_chip_plan  (coordmap global pad lattice + detected flakes)
#      -> select_devices   (autogen-style: route each flake, keep a clean set to
#                           target-N / max coverage)
#      -> run_chip         (per device: crop the field, route, pixels->microns,
#                           loadDesign, place_design_at at its computed stage position;
#                           EMISSION GATED behind dry_run -- the fire is left to the GUI
#                           / job queue per MATLAB issue #1, the API-exposure freeze.)
#
#  The pixel->stage map is the rig-measured camera<->stage matrix ``M`` from
#  ``examples/phase1_calib.py`` (its linear 2x2 part). ``place_design_at`` folds in the
#  galvoOffset / alignOffset / waferDatum chain via ``get_placement_info`` so the design
#  prints under the camera centre. Nothing here fabricates calibration -- pass a measured
#  ``M`` (or accept the loudly-warned placeholder).
# ======================================================================================


@dataclass
class MosaicMap:
    """A whole-chip overview image plus the affine that maps a mosaic pixel ``[col, row]``
    to an ABSOLUTE stage micron ``(x, y)``::

        stage = stage_ref + M_lin @ (pixel - pix_ref)

    ``M_lin`` (2x2) is the camera pixel->stage linear map -- the linear part of the
    ``phase1_calib`` matrix ``M`` (``M[:, :2]``). ``pix_ref`` is a reference mosaic pixel
    and ``stage_ref`` the stage position at which that pixel's feature is centred under the
    camera (for a stage-stitched mosaic this global affine is exact; see ``stitch_scan``).
    ``um_per_px`` is the native camera scale (for coordmap / routing)."""
    image: "np.ndarray"          # HxW uint8 overview
    M_lin: "np.ndarray"          # 2x2 camera-pixel -> stage-micron linear map
    pix_ref: "np.ndarray"        # [col, row] reference mosaic pixel
    stage_ref: "np.ndarray"      # [x, y] stage microns at pix_ref
    um_per_px: float
    fov_hw: Optional[Tuple[int, int]] = None   # (H, W) of a single camera field, if scanned
    tiles: List[dict] = field(default_factory=list)

    def stage_of(self, pixel) -> "np.ndarray":
        """Map mosaic pixel(s) ``[col,row]`` -> stage micron(s) ``[x,y]``. Accepts a single
        ``(2,)`` point or an ``(N,2)`` array; returns the matching shape."""
        _need_np()
        p = np.asarray(pixel, float)
        single = (p.ndim == 1)
        p = p.reshape(-1, 2)
        out = (p - self.pix_ref) @ self.M_lin.T + self.stage_ref
        return out[0] if single else out

    def pixel_of(self, stage) -> "np.ndarray":
        """Inverse of :meth:`stage_of` (stage micron -> mosaic pixel). Needs ``M_lin``
        invertible."""
        _need_np()
        s = np.asarray(stage, float)
        single = (s.ndim == 1)
        s = s.reshape(-1, 2)
        inv = np.linalg.inv(self.M_lin)
        out = (s - self.stage_ref) @ inv.T + self.pix_ref
        return out[0] if single else out


def M_lin_from_calib(calib) -> "np.ndarray":
    """Extract the 2x2 camera-pixel->stage linear map from a ``phase1_calib`` result.

    ``calib`` may be the 2x3 matrix ``M``, a ``CameraStageCalibration``, or a dict/JSON
    with an ``"M"`` key (as ``examples/phase1_calib.py`` writes)."""
    _need_np()
    if isinstance(calib, ad.CameraStageCalibration):
        M = np.asarray(calib.M, float)
    elif isinstance(calib, dict):
        M = np.asarray(calib["M"], float)
    else:
        M = np.asarray(calib, float)
    if M.shape == (2, 3):
        return M[:, :2].copy()
    if M.shape == (2, 2):
        return M.copy()
    raise ValueError(f"expected a 2x2 or 2x3 calibration matrix, got shape {M.shape}")


def load_calib(path) -> dict:
    """Load a ``phase1_calib.json`` -> ``{M_lin, um_per_px, rotation_deg, ...}``.

    The rig's measured camera<->stage matrix is the ONLY honest source of the
    camera's rotation, skew and true scale. A scale-only stand-in (``M =
    diag(upp, -upp)``) silently asserts three things the rig disproves: that the
    camera's axes are parallel to the stage's (they sit a fraction of a degree
    off), that col and row scale identically (they differ in the third decimal),
    and that there is no skew. Those errors are per-tile constants, so a stitched
    scan accumulates them into visible drift.

    Returns the parsed fields plus the derived ``M_lin`` and a human-readable
    ``summary``. Raises ``ValueError`` with a specific reason if the file is not a
    usable calibration -- callers surface that rather than silently guessing.
    """
    _need_np()
    import json
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no such calibration file: {p}")
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON ({e.msg} at line {e.lineno})")
    if not isinstance(raw, dict) or "M" not in raw:
        raise ValueError('missing the "M" key (expected a phase1_calib.json)')
    M_lin = M_lin_from_calib(raw)
    det = float(np.linalg.det(M_lin))
    if not np.isfinite(det) or abs(det) < 1e-12:
        raise ValueError(f"M is singular (det={det:g}) -- pixels would not map to stage")
    # rotation of the camera's +col axis away from the stage's +x axis
    rot = float(np.degrees(np.arctan2(M_lin[1, 0], M_lin[0, 0])))
    sc_col = float(np.hypot(M_lin[0, 0], M_lin[1, 0]))
    sc_row = float(np.hypot(M_lin[0, 1], M_lin[1, 1]))
    upp = float(raw.get("umPerPx") or 0.5 * (sc_col + sc_row))
    return {
        "M_lin": M_lin, "M": np.asarray(raw["M"], float), "um_per_px": upp,
        "rotation_deg": float(raw.get("rotation_deg", rot)),
        "scale_col_um_px": float(raw.get("scale_col_um_px", sc_col)),
        "scale_row_um_px": float(raw.get("scale_row_um_px", sc_row)),
        "det": det, "residual_um": raw.get("residual_um"),
        "n_points": raw.get("n_points"), "path": str(p),
        "summary": (f"rot {float(raw.get('rotation_deg', rot)):+.3f} deg, "
                    f"{upp:.4f} um/px"
                    + (f", residual {float(raw['residual_um']):.3f} um"
                       if raw.get("residual_um") is not None else "")),
    }


def M_lin_from_scale(um_per_px: float) -> "np.ndarray":
    """The scale-only stand-in: ``diag(upp, -upp)`` (stage y up, image y down).

    NOT a calibration -- it assumes zero rotation and identical col/row scale.
    Use :func:`load_calib` with a rig-measured ``phase1_calib.json`` whenever one
    exists; this is only for a rig that has never been calibrated.
    """
    _need_np()
    u = float(um_per_px)
    if not np.isfinite(u) or u <= 0:
        raise ValueError(f"um_per_px must be positive and finite, got {um_per_px!r}")
    return np.array([[u, 0.0], [0.0, -u]], float)


def fit_M_lin_from_scan(mosaic) -> Optional["np.ndarray"]:
    """Fit ``M_lin`` from a completed scan's own tiles -- self-calibration.

    Each tile records the stage position it was grabbed at and the mosaic pixel it
    was pasted to, so the pairs (stage delta, pixel delta) determine the map:
    ``pixel = M_lin^-1 @ stage + const``. Least-squares over the tiles inverts to
    ``M_lin``.

    This is only meaningful for tiles whose paste offset was measured by phase
    correlation (``refined``). A tile that fell back to M-anchoring was PLACED by
    the very matrix being fitted, so including it just returns that matrix -- the
    fit would confirm itself. Returns ``None`` when fewer than 3 refined,
    non-collinear tiles exist (the usual case on a periodic pad lattice, where
    the correlation cannot lock).
    """
    _need_np()
    tiles = [t for t in getattr(mosaic, "tiles", []) if t.get("refined")]
    if len(tiles) < 3:
        return None
    px = np.array([np.asarray(t["off"], float) for t in tiles])
    st = np.array([np.asarray(t["stage"], float) for t in tiles])
    px = px - px.mean(axis=0)
    st = st - st.mean(axis=0)
    if np.linalg.matrix_rank(st, tol=1e-9) < 2:      # collinear stage moves
        return None
    M_inv, *_ = np.linalg.lstsq(st, px, rcond=None)  # stage -> pixel
    if abs(np.linalg.det(M_inv)) < 1e-12:
        return None
    return np.linalg.inv(M_inv).T


# --------------------------------------------------------------- registration primitive

def _phase_corr(ref: "np.ndarray", img: "np.ndarray") -> Tuple[float, float, float]:
    """Sub-pixel phase correlation (Hann-windowed): return ``(dcol, drow, conf)`` where
    ``img`` is ``ref`` shifted by ``+(dcol, drow)``. ``conf`` = peak / mean (higher =
    sharper lock). Same convention/maths as ``examples/register.py`` -- vendored here so
    :mod:`beamxplorer.autorun` stays self-contained (no example imports)."""
    _need_np()
    a = np.asarray(ref, float)
    b = np.asarray(img, float)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    A = np.fft.rfft2(a)
    B = np.fft.rfft2(b)
    R = np.conj(A) * B
    R /= np.abs(R) + 1e-9
    c = np.fft.irfft2(R, s=a.shape)
    pr, pc = np.unravel_index(int(np.argmax(c)), c.shape)
    conf = float(c[pr, pc] / (np.abs(c).mean() + 1e-12))

    def _p(m1, z, p1):
        d = (m1 - 2.0 * z + p1)
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    h, w = c.shape
    sr = _p(c[(pr - 1) % h, pc], c[pr, pc], c[(pr + 1) % h, pc])
    sc = _p(c[pr, (pc - 1) % w], c[pr, pc], c[pr, (pc + 1) % w])
    drow = (pr + sr); drow -= h if drow > h / 2 else 0
    dcol = (pc + sc); dcol -= w if dcol > w / 2 else 0
    return float(dcol), float(drow), conf


# ------------------------------------------------------------------ autofocus

def _sharpness(img) -> float:
    """Image sharpness (focus metric): mean squared gradient (Tenengrad-style). Higher = sharper.
    numpy-only; peaks at best focus and degrades smoothly as the frame blurs out of focus."""
    _need_np()
    a = np.asarray(img, float)
    gx = a[:, 1:] - a[:, :-1]
    gy = a[1:, :] - a[:-1, :]
    return float((gx * gx).mean() + (gy * gy).mean())


def _grab_fresh(bx, downsample: int = 1, flush: int = 1, settle: float = 0.0):
    """Grab a frame that reflects the CURRENT position, working around MATLAB #4 (grabFrame can
    return the last live-view frame under API-driven moves). ``settle`` lets the GUI live-view timer
    capture at the new Z; ``flush`` throwaway grabs drop stale/lagged frames before the real one.
    Returns ``(img, um_per_px)``. Needs the live view running (call ``start_live``)."""
    import time
    if settle > 0:
        time.sleep(settle)
    for _ in range(max(0, int(flush))):
        try:
            ad.grab_image(bx, downsample=downsample)
        except Exception:
            pass
    return ad.grab_image(bx, downsample=downsample)


def autofocus(bx, *, z_range_um: float = 15.0, z_step_um: float = 2.0, coarse: bool = True,
              downsample: int = 4, settle: float = 0.3, flush: int = 1, min_gain: float = 1.15,
              on_event: Optional[Callable[..., None]] = None) -> dict:
    """SOFTWARE contrast autofocus around the current Z: grab a FRESH frame at each Z, score its
    sharpness, and move to the sharpest (parabolic-refined) Z. Self-contained -- does NOT call the
    machine's autofocus (fails on flake samples: MATLAB #5) or its focus calibration. Moves Z only;
    **NO LASER**.

    Robust to MATLAB #4 (stale frames): each sample uses :func:`_grab_fresh` (``settle`` + ``flush``)
    so the frame reflects the current Z -- keep the GUI live view ON. ``coarse=True`` does a two-stage
    coarse-then-fine sweep (few grabs). SAFETY: if the sweep finds no genuine focus peak -- the peak
    sits at a sweep EDGE (focus is outside the range, or frames are frozen) or ``gain < min_gain`` --
    it does NOT move Z (it returns to the start Z) so a bad read can't drive the stage to the Z limit;
    the result then has ``focused=False``. Returns ``{z0, z_best, gain, n, focused, reason}``."""
    _need_np()
    import time
    try:
        bx.start_live(); time.sleep(0.2)                   # camera must be live to refresh (MATLAB #4)
    except Exception:
        pass
    p = bx.get_position()
    x = float(p.get("x", 0.0)); y = float(p.get("y", 0.0)); z0 = float(p.get("z", 0.0))

    def sweep(z_center: float, half: float, step: float):
        n = max(3, int(round(2.0 * half / max(step, 1e-6))) + 1)
        zs = z_center + np.linspace(-half, half, n)
        sc = np.empty(n)
        for i in range(n):
            bx.goto_wait(x=x, y=y, z=float(zs[i]))
            img, _ = _grab_fresh(bx, downsample=downsample, flush=flush, settle=settle)
            sc[i] = _sharpness(img)
        k = int(np.argmax(sc))
        edge = (k == 0 or k == n - 1)
        zb = float(zs[k])
        if not edge:                                       # parabolic peak refine (interior only)
            y0, y1, y2 = float(sc[k - 1]), float(sc[k]), float(sc[k + 1])
            den = y0 - 2.0 * y1 + y2
            if den < 0:
                zb = float(zs[k] + 0.5 * float(zs[1] - zs[0]) * (y0 - y2) / den)
        return zb, float(sc.max()), float(sc.min()), n, edge

    if coarse and z_range_um > 2.5 * z_step_um:
        cstep = max(z_step_um, float(np.sqrt(z_range_um * z_step_um)))
        zc, pk_c, lo_c, n_c, edge_c = sweep(z0, z_range_um, cstep)
        if edge_c:                                         # focus outside range / frozen frames
            zb, peak, base, total_n, edge = zc, pk_c, lo_c, n_c, True
        else:
            zb, pk_f, lo_f, n_f, edge_f = sweep(zc, cstep, z_step_um)
            peak, base, total_n, edge = max(pk_c, pk_f), min(lo_c, lo_f), n_c + n_f, edge_f
    else:
        zb, peak, base, total_n, edge = sweep(z0, z_range_um, z_step_um)

    gain = float(peak / (base + 1e-9))
    focused = (not edge) and (gain >= min_gain)
    reason = "" if focused else ("peak at sweep edge (focus outside range or frozen frames)"
                                 if edge else f"weak peak (gain {gain:.2f} < {min_gain})")
    z_target = zb if focused else z0                       # SAFETY: don't move Z on a bad read
    bx.goto_wait(x=x, y=y, z=z_target)
    if settle > 0:
        time.sleep(settle)
    if on_event is not None:
        on_event("autofocus", z0=round(z0, 2), z_best=round(z_target, 2), gain=round(gain, 2),
                 n=total_n, focused=focused, reason=reason)
    return {"z0": z0, "z_best": z_target, "gain": gain, "n": total_n,
            "focused": focused, "reason": reason}


_run_autofocus = autofocus   # stable alias (the ``autofocus`` param of stitch_scan shadows the name)


# ------------------------------------------------------------------ scan / ingest -> mosaic

def mosaic_from_image(image, M_lin, *, um_per_px: float,
                      pix_ref: Optional[Sequence[float]] = None,
                      stage_ref: Sequence[float] = (0.0, 0.0),
                      fov_hw: Optional[Tuple[int, int]] = None) -> MosaicMap:
    """Wrap an already-stitched overview (e.g. a machine **Map** mosaic, or any saved
    whole-chip image) with its pixel->stage transform -- the INGEST path (no rig motion).

    ``pix_ref``/``stage_ref`` anchor the affine: the mosaic pixel ``pix_ref`` corresponds
    to stage position ``stage_ref``. ``pix_ref`` defaults to the image centre. You must
    supply a rig-measured ``M_lin`` (or ``phase1_calib`` result) and the correct anchor for
    the placement to be physically meaningful."""
    _need_np()
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("mosaic image must be HxW grayscale")
    h, w = img.shape
    if pix_ref is None:
        pix_ref = ((w - 1) / 2.0, (h - 1) / 2.0)
    return MosaicMap(image=img, M_lin=M_lin_from_calib(M_lin),
                     pix_ref=np.asarray(pix_ref, float),
                     stage_ref=np.asarray(stage_ref, float),
                     um_per_px=float(um_per_px), fov_hw=fov_hw)


def _serpentine(nx: int, ny: int):
    """Row-major serpentine grid index order (boustrophedon) -> consecutive tiles are
    always adjacent, so each overlaps the previous one for register refinement."""
    for iy in range(ny):
        xs = range(nx) if iy % 2 == 0 else range(nx - 1, -1, -1)
        for ix in xs:
            yield ix, iy


def stitch_scan(bx, calib, *, grid: Tuple[int, int] = (2, 2),
                step_um: Optional[Tuple[float, float]] = None, overlap: float = 0.3,
                center: bool = False, square: bool = True, downsample: int = 1,
                settle: float = 0.3, refine: bool = True, refine_conf: float = 20.0,
                start_live: bool = True, autofocus: str = "off",
                af_z_range_um: float = 15.0, af_z_step_um: float = 2.0,
                af_track_range_um: float = 5.0, af_settle: float = 0.3,
                on_event: Optional[Callable[..., None]] = None) -> MosaicMap:
    """Scan a region by moving the stage over an ``nx x ny`` grid, grabbing a frame at each
    stop, and stitching them into a :class:`MosaicMap` (the headless analogue of the GUI
    **Map** tool). ``calib`` is the rig-measured camera<->stage map (2x3 ``M`` / dict /
    :class:`~beamxplorer.autodraw.CameraStageCalibration`); its 2x2 linear part places each
    tile at its predicted mosaic pixel. With ``refine`` (default), consecutive overlapping
    tiles are phase-correlated (``register``) and the measured residual nudges the paste
    (clamped, and only when the correlation is confident) -- M is the anchor, register the
    polish. Returns the stitched overview whose ``stage_of`` maps any mosaic pixel back to
    an absolute stage micron.

    ``center=False`` (default) scans from the current position toward +x / +y (grid index 0
    at the start); ``center=True`` centres the grid on the start position instead. ``square=True``
    (default) centre-crops every tile to a square (side = the shorter camera dimension) so the
    mosaic and the per-device fields are 1:1 -- most sensor frames are wide (e.g. 1936x1096).

    Moves the stage only; **no laser**. Needs texture (pads/flakes) in view to correlate.
    """
    _need_np()
    import time

    def ev(kind, **kw):
        if on_event is not None:
            on_event(kind, **kw)

    M_lin = M_lin_from_calib(calib)
    M_inv = np.linalg.inv(M_lin)
    nx, ny = int(grid[0]), int(grid[1])

    p0 = bx.get_position()
    s0 = np.array([float(p0.get("x", 0.0)), float(p0.get("y", 0.0))], float)
    if start_live:
        try:
            bx.start_live(); time.sleep(0.3)
        except Exception:
            pass

    img0, upp = _grab_fresh(bx, downsample=downsample, flush=1, settle=min(settle, 0.3))
    if square:
        img0 = _square_crop(img0)
    h, w = img0.shape
    centre = np.array([(w - 1) / 2.0, (h - 1) / 2.0], float)
    # tile pitch in stage microns: default a fraction of the field (so tiles overlap)
    if step_um is None:
        fov_x = abs(M_lin[0, 0]) * w or upp * w
        fov_y = abs(M_lin[1, 1]) * h or upp * h
        step_um = ((1.0 - overlap) * fov_x, (1.0 - overlap) * fov_y)
    step = np.asarray(step_um, float)

    order = list(_serpentine(nx, ny))
    cx0 = (nx - 1) / 2.0 if center else 0.0
    cy0 = (ny - 1) / 2.0 if center else 0.0

    def stage_of_tile(ix, iy):
        return s0 + np.array([(ix - cx0) * step[0], (iy - cy0) * step[1]], float)

    def do_af(rng=None):
        return _run_autofocus(bx, z_range_um=(af_z_range_um if rng is None else rng),
                              z_step_um=af_z_step_um, settle=af_settle, on_event=on_event)

    # AUTOFOCUS: 'per_tile' focuses at every tile (robust, slow); 'plane' focuses at the grid
    # corners once, fits a tilt plane z = a*x + b*y + c, and sets Z per tile from it (fast; assumes
    # a planar sample). Both are SOFTWARE contrast AF -- independent of the machine's failing AF.
    focus_plane = None
    if autofocus == "plane":
        corners = sorted({(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)})
        pts = []
        for (ix, iy) in corners:
            sc = stage_of_tile(ix, iy)
            try:
                bx.goto_wait(x=float(sc[0]), y=float(sc[1]))
                r = do_af()
                pts.append((sc[0], sc[1], r["z_best"]))
            except Exception as e:
                ev("autofocus", error=f"plane corner ({ix},{iy}): {e}")
        if len(pts) >= 3:
            A = np.array([[px, py, 1.0] for px, py, _ in pts], float)
            zb = np.array([pz for _, _, pz in pts], float)
            coef, *_ = np.linalg.lstsq(A, zb, rcond=None)
            focus_plane = coef                              # (a, b, c): z = a*x + b*y + c
            ev("focus_plane", coef=[round(float(c), 3) for c in coef], n=len(pts))
        else:
            ev("autofocus", error="plane fit needs >= 3 corners; falling back to per_tile")
            autofocus = "per_tile"

    # First pass: visit every tile, grab, and record its M-predicted mosaic-pixel offset.
    tiles = []
    prev_img = None
    prev_off = None
    prev_stage = None
    af_first = True                                          # first per_tile AF sweeps wide...
    ev("scan", grid=(nx, ny), n=len(order))
    for k, (ix, iy) in enumerate(order):
        s_k = stage_of_tile(ix, iy)
        try:
            bx.goto_wait(x=float(s_k[0]), y=float(s_k[1]))
        except Exception as e:
            ev("tile", index=k, ix=ix, iy=iy, error=str(e))
            continue
        if autofocus == "per_tile":                         # focus THIS tile before grabbing
            try:                                            # ...later tiles start near focus, so a
                do_af(None if af_first else af_track_range_um)  # small TRACK sweep is enough (fast)
                af_first = False
            except Exception as e:
                ev("autofocus", error=f"tile {k}: {e}")
        elif focus_plane is not None:                       # set Z from the fitted tilt plane
            try:
                zf = float(focus_plane[0] * s_k[0] + focus_plane[1] * s_k[1] + focus_plane[2])
                bx.goto_wait(x=float(s_k[0]), y=float(s_k[1]), z=zf)
            except Exception as e:
                ev("autofocus", error=f"plane set tile {k}: {e}")
        img_k, _ = _grab_fresh(bx, downsample=downsample, flush=1, settle=settle)
        if square:
            img_k = _square_crop(img_k)
        p_k = bx.get_position()
        s_meas = np.array([float(p_k.get("x", s_k[0])), float(p_k.get("y", s_k[1]))], float)
        # M-predicted mosaic pixel of THIS tile's centre: p = pix0 + M_inv @ (S - S0),
        # with pix0 (tile-0 centre) provisionally at the frame centre.
        pred_centre = centre + M_inv @ (s_meas - s0)
        off = pred_centre - centre                         # top-left paste offset (pre-canvas)
        refined = False
        if refine and prev_img is not None:
            # register measures the CONTENT shift (img_k = prev shifted by +[dcol,drow]);
            # a +content-shift means the tile's paste offset moves the OPPOSITE way, so the
            # register-measured paste-offset delta is -[dcol,drow].
            dcol, drow, conf = _phase_corr(prev_img, img_k)
            meas_rel = -np.array([dcol, drow], float)      # paste-offset delta from prev tile
            pred_rel = M_inv @ (s_meas - prev_stage)       # M-predicted paste-offset delta
            resid = meas_rel - pred_rel                    # register-vs-M disagreement
            clamp = 0.15 * min(h, w)
            if conf >= refine_conf and np.all(np.abs(resid) <= clamp):
                off = prev_off + meas_rel                  # register-refined, chained from prev
                refined = True
            # `refined` is recorded per tile because it decides what this scan can
            # be trusted for: a rejected tile is placed by M alone, so it inherits
            # whatever M gets wrong (see fit_M_lin_from_scan). On a periodic pad
            # lattice the correlation has many near-equal peaks and is usually
            # rejected here -- which is exactly when M must be a real calibration.
            ev("tile", index=k, ix=ix, iy=iy, conf=round(conf, 1),
               refined=refined,
               resid=(round(float(resid[0]), 2), round(float(resid[1]), 2)))
        else:
            ev("tile", index=k, ix=ix, iy=iy)
        tiles.append({"ix": ix, "iy": iy, "img": img_k, "off": off, "stage": s_meas,
                      "refined": refined})
        prev_img, prev_off, prev_stage = img_k, off, s_meas

    if not tiles:
        raise RuntimeError("stitch_scan: no tiles were grabbed (all moves failed?)")

    # Return the stage to where the scan started.
    try:
        bx.goto_wait(x=float(s0[0]), y=float(s0[1]))
    except Exception:
        pass

    # Second pass: lay every tile into one canvas (offsets shifted so the min corner is 0).
    offs = np.array([t["off"] for t in tiles], float)      # [col,row] top-left of each tile
    min_off = offs.min(axis=0)
    tl = np.round(offs - min_off).astype(int)              # integer top-left per tile
    W = int(tl[:, 0].max()) + w
    H = int(tl[:, 1].max()) + h
    canvas = np.zeros((H, W), np.uint8)
    for t, (cx, ry) in zip(tiles, tl):
        canvas[ry:ry + h, cx:cx + w] = t["img"]
    # tile 0 (grabbed at s0) centre pixel in the canvas -> the affine anchor
    i0 = next(i for i, t in enumerate(tiles) if np.allclose(t["stage"], tiles[0]["stage"]))
    pix_ref = tl[i0] + centre
    n_ref = sum(1 for t in tiles if t["refined"])
    ev("stitched", size=(W, H), tiles=len(tiles), refined=n_ref)
    if refine and len(tiles) > 1 and n_ref == 0:
        # Every tile was placed by M alone. That is fine IF M is a measured
        # calibration, and drift IF it is the scale-only stand-in -- so say so
        # rather than let the mosaic look equally trustworthy either way.
        ev("scan", warning=("phase correlation locked on no tile (periodic or "
                            "low-texture field): tile placement rests entirely "
                            "on the calibration M"))
    return MosaicMap(image=canvas, M_lin=M_lin, pix_ref=np.asarray(pix_ref, float),
                     stage_ref=tiles[0]["stage"], um_per_px=float(upp),
                     fov_hw=(int(h), int(w)),
                     tiles=[{k: v for k, v in t.items() if k != "img"} for t in tiles])


# ---------------------------------------------------------------- chip map + flakes

@dataclass
class Flake:
    """One detected flake on the mosaic. ``pixel`` is the centroid ``[col,row]`` (mosaic
    pixels), ``vertices`` the fitted 3x2 triangle (or ``None``), ``area`` its pixel area."""
    pixel: "np.ndarray"
    vertices: Optional["np.ndarray"] = None
    area: float = 0.0
    source: str = ""


@dataclass
class ChipPlan:
    """The recognised chip: the mosaic, the coordmap global pad lattice (indexed sites +
    alignment crosses), the detected flakes, and (after :func:`run_chip`) the selected
    devices."""
    mosaic: MosaicMap
    chipmap: object                       # beamxplorer.electrodes.coordmap.ChipMap
    flakes: List[Flake] = field(default_factory=list)
    devices: List = field(default_factory=list)   # selected Devices (filled by run_chip)
    msg: str = ""


def detect_flakes(image, *, method: str = "auto", min_sep_px: float = 40.0,
                  v1_kwargs: Optional[dict] = None,
                  v2_kwargs: Optional[dict] = None) -> List[Flake]:
    """Batch-detect flakes on a (mosaic) image and return de-duplicated :class:`Flake`
    centroids for device routing. ``method``: ``"v1"`` (well-isolated equilateral
    triangles), ``"v2"`` (robust ensemble, catches more/harder flakes), or ``"auto"`` (run
    both and merge). Spurious detections that cannot actually be routed are dropped later by
    :func:`select_devices` (it skips a flake whose routing fails), so this stage errs
    towards recall."""
    _need_np()
    from .electrodes.triangles_v1 import detect_material_triangles
    from .electrodes.triangles_v2 import detect_material_triangles_v2

    cands: List[Flake] = []
    if method in ("v1", "auto"):
        r = detect_material_triangles(image, **(v1_kwargs or {}))
        for i in range(int(r.count)):
            cands.append(Flake(pixel=np.asarray(r.centroids[i], float),
                               vertices=np.asarray(r.vertices[i], float),
                               area=float(r.areas[i]), source="v1"))
    if method in ("v2", "auto"):
        r = detect_material_triangles_v2(image, **(v2_kwargs or {}))
        for i in range(int(r.count)):
            cands.append(Flake(pixel=np.asarray(r.centroids[i], float),
                               vertices=np.asarray(r.vertices[i], float),
                               area=float(r.areas[i]), source="v2"))
    # de-duplicate by proximity, keeping the larger-area detection
    cands.sort(key=lambda f: -f.area)
    kept: List[Flake] = []
    for f in cands:
        if all(np.hypot(*(f.pixel - g.pixel)) > min_sep_px for g in kept):
            kept.append(f)
    return kept


def build_chip_plan(mosaic: MosaicMap, *, pad_thresh: float = 0.85,
                    pad_min_area_frac: Optional[float] = None, min_pad_um: float = 12.0,
                    detect_align: bool = True, flake_method: str = "auto",
                    flake_min_sep_px: float = 40.0,
                    v1_kwargs: Optional[dict] = None,
                    v2_kwargs: Optional[dict] = None) -> ChipPlan:
    """Recognise a :class:`MosaicMap`: run :func:`coordmap.scan_chip` for the global pad
    lattice + alignment crosses and :func:`detect_flakes` for the flakes. The pad lattice is
    best-effort (device routing re-detects pads per field anyway) -- a failed grid fit does
    not stop flake-based device selection.

    ``coordmap.scan_chip`` gates pads by ``pad_min_area_frac`` (a fraction of the WHOLE image
    area) which is calibrated for a single field, so a pad would be dropped on a big stitched
    mosaic (where it is a much smaller fraction of the frame). The default here instead sets a
    SCALE-AWARE floor: a real pad is at least ``min_pad_um`` microns across, i.e.
    ``(min_pad_um / um_per_px)^2`` pixels -- expressed as a fraction of the mosaic area. This
    holds across mosaic sizes and objectives. Pass ``pad_min_area_frac`` to override.
    """
    _need_np()
    from .electrodes import coordmap as cm
    scale_ppu = 1.0 / mosaic.um_per_px if mosaic.um_per_px else 1.97
    H, W = mosaic.image.shape
    if pad_min_area_frac is None:
        min_area_px = (float(min_pad_um) * scale_ppu) ** 2   # a pad is >= min_pad_um across
        pad_min_area_frac = min_area_px / float(H * W)
    chipmap = cm.scan_chip(mosaic.image, scale_ppu=scale_ppu, pad_thresh=pad_thresh,
                           pad_min_area_frac=pad_min_area_frac, detect_align=detect_align)
    flakes = detect_flakes(mosaic.image, method=flake_method, min_sep_px=flake_min_sep_px,
                           v1_kwargs=v1_kwargs, v2_kwargs=v2_kwargs)
    msg = "" if flakes else "no flakes detected"
    return ChipPlan(mosaic=mosaic, chipmap=chipmap, flakes=flakes, msg=msg)


# ------------------------------------------------------------------- device selection

@dataclass
class Device:
    """One selected, routable device: a flake, the stage micron position to expose it at
    (its centre driven under the camera/beam), and its routed metal in FIELD pixel
    coordinates (a camera-field crop centred on the flake -- ready for
    ``pixels_to_microns(..., origin='center')``)."""
    index: int
    flake: Flake
    stage_xy: Tuple[float, float]
    polys_px_field: List["np.ndarray"]
    field_shape: Tuple[int, int]
    label: str = ""
    field_origin: Tuple[int, int] = (0, 0)   # (x0, y0) crop top-left in MOSAIC pixels

    def polys_mosaic_px(self):
        """The routed polys mapped from field-pixel coords to MOSAIC-pixel coords."""
        _need_np()
        off = np.asarray(self.field_origin, float)
        return [np.asarray(p, float) + off for p in self.polys_px_field]


def _square_crop(img):
    """Centre-crop an image to a square (side = the shorter dimension). The per-pixel scale
    is unchanged, so the camera<->stage map still applies to the cropped frame."""
    _need_np()
    h, w = img.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def _crop_field(image, centre_xy, fov_hw):
    """Crop an ``fov_hw = (H, W)`` field centred on ``centre_xy = [col,row]`` from a mosaic,
    clamped to the image. Returns ``(field, click_xy_in_field, origin_xy)`` where
    ``origin_xy = (x0, y0)`` is the crop's top-left in mosaic pixels (so the caller can map
    the field's geometric centre back to a mosaic pixel -- which matters when the crop is
    clamped at an edge and the flake is therefore NOT at the field centre)."""
    _need_np()
    H, W = image.shape
    fh, fw = int(fov_hw[0]), int(fov_hw[1])
    fh, fw = min(fh, H), min(fw, W)
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    x0 = int(round(cx - fw / 2.0)); y0 = int(round(cy - fh / 2.0))
    x0 = max(0, min(x0, W - fw));   y0 = max(0, min(y0, H - fh))
    field = image[y0:y0 + fh, x0:x0 + fw]
    return field, (cx - x0, cy - y0), (x0, y0)


def _result_polys(res) -> List["np.ndarray"]:
    """Flatten a ``generate_electrode_polys`` result into metal polygons (contacts + leads +
    the inflated generated pads as rectangles). Same as the pipeline's rich-route packing."""
    _need_np()
    polys = list(res.get("contacts") or []) + list(res.get("leads") or [])
    for rect in (res.get("pads") or []):                    # generated pads are [x,y,w,h]
        x, y, w, h = [float(t) for t in rect]
        polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float))
    return [np.asarray(p, float) for p in polys if p is not None and len(p) >= 3]


def _select_coverage(plan: ChipPlan, *, pattern, target, max_attempts, min_flake_area_px,
                     obs_radius_px, max_pad_dist_px, pad_thresh, min_pad_um, geom,
                     on_event) -> List[Device]:
    """Sharing-aware, coverage-optimizing device selection -- a port of the dev-bench engine's
    ``_autogen_sequential`` (see auto_pattern ``recognize.py``). Detect ALL contact pads on the
    mosaic ONCE, then route flakes ONE AT A TIME (most-constrained first), COMMITTING each device
    so later ones treat its contacts + leads as obstacles and its pads as an occupied set. This
    enforces the electrode restrictions across devices -- no two leads cross, a lead never crosses
    a pad it isn't using, and two devices share AT MOST ONE pad (``device_pads`` -> the generator's
    ``_count_shared >= 2`` rejection) -- so the packing is CLEAN by construction.

    ``max_pad_dist_px`` keeps LEADS SHORT: a flake is only routed to pads within that radius, and a
    flake with fewer than 2 pads in range is skipped (it would otherwise route long, field-spanning
    leads to distant pads). Only committed obstacles within ``obs_radius_px`` of a flake are passed
    to its router, bounding per-flake cost as the set grows.

    Routes on the whole mosaic, so each device's polys are already in mosaic pixels.
    """
    _need_np()
    from .electrodes.pads import detect_contact_pads
    from .electrodes._imageops import read_gray
    from .electrodes import generate as gen

    mosaic = plan.mosaic
    upp = mosaic.um_per_px or 0.5
    u8, d = read_gray(mosaic.image)
    H, W = d.shape
    frac = ((float(min_pad_um) / upp) ** 2) / float(H * W)   # scale-aware pad-area floor
    pads = detect_contact_pads(d, pad_thresh, frac)
    pad_cen = [np.asarray(p.center, float) for p in pads]
    src = gen._ArraySource(u8)

    fov = mosaic.fov_hw or (H, W)
    if obs_radius_px is None:
        obs_radius_px = 1.5 * float(min(fov))
    if max_attempts is None:
        max_attempts = (5 * int(target)) if target else 60

    def ev(kind, **kw):
        if on_event is not None:
            on_event(kind, **kw)

    def near_pads_of(cen):                                   # pads a short lead can actually reach
        if max_pad_dist_px is None:                          # no cap -> route to every pad
            return pads
        return [p for p, c in zip(pads, pad_cen)
                if float(np.hypot(*(c - cen))) <= max_pad_dist_px]

    # keep only flakes that have >= 2 reachable pads (else the router would draw long leads)
    flakes = []
    n_skip_stranded = 0
    for f in plan.flakes:
        if f.vertices is None or f.area < min_flake_area_px:
            continue
        if len(near_pads_of(np.asarray(f.pixel, float))) < 2:
            n_skip_stranded += 1
            continue
        flakes.append(f)

    def n_near(f):                                           # reachable pads -> how constrained
        return len(near_pads_of(np.asarray(f.pixel, float)))
    flakes.sort(key=lambda f: (n_near(f), -f.area))          # hardest first, then biggest

    route_kw = dict(pattern=pattern)
    route_kw.update(geom)                                    # overhang_px/wire_px/gap_px/wide_mult/timeout_s

    obs_items: List[tuple] = []                              # (centroid, polygon) per committed lead/contact
    dev_items: List[tuple] = []                              # (flake_centroid, [pad centres]) per device
    chosen: List[Device] = []
    attempts = 0
    ev("select", n_flakes=len(flakes), target=target, stranded=n_skip_stranded)
    for f in flakes:
        if attempts >= max_attempts:
            ev("select_cap", attempts=attempts, chosen=len(chosen))
            break
        attempts += 1
        cen = np.asarray(f.pixel, float)
        near_obs = [p for (c, p) in obs_items if float(np.hypot(*(c - cen))) < obs_radius_px]
        near_dev = [dv for (c, dv) in dev_items if float(np.hypot(*(c - cen))) < obs_radius_px]
        try:
            res = gen.generate_electrode_polys(src, f.vertices, pads=near_pads_of(cen),
                                               obstacles=near_obs, device_pads=near_dev, **route_kw)
        except Exception as e:
            ev("skip", pixel=tuple(cen.tolist()), reason=f"{type(e).__name__}: {e}")
            continue
        if not res.get("leads"):
            ev("skip", pixel=tuple(cen.tolist()), reason=res.get("msg") or "no route")
            continue
        polys = _result_polys(res)
        # COMMIT: this device's metal becomes an obstacle; its pads an occupied set.
        for seq in (res.get("contacts") or [], res.get("leads") or []):
            for poly in seq:
                if poly is not None and len(poly) >= 3:
                    P = np.asarray(poly, float)
                    obs_items.append((P.mean(0), P))
        dev_items.append((cen, [(x + w / 2.0, y + h / 2.0)
                                for (x, y, w, h) in (res.get("detected") or [])]))
        s = mosaic.stage_of(cen)
        dev = Device(index=len(chosen), flake=f, stage_xy=(float(s[0]), float(s[1])),
                     polys_px_field=polys, field_shape=(int(H), int(W)), field_origin=(0, 0),
                     label=f"dev{len(chosen)}@({cen[0]:.0f},{cen[1]:.0f})")
        chosen.append(dev)
        ev("device", device=dev)
        if target is not None and len(chosen) >= int(target):
            break
    return chosen


def select_devices(plan: ChipPlan, *, pattern: str = "fet2", target: Optional[int] = None,
                   sharing_aware: bool = True,
                   fov_hw: Optional[Tuple[int, int]] = None,
                   device_min_sep_px: Optional[float] = None,
                   min_flake_area_px: float = 0.0, max_attempts: Optional[int] = None,
                   obs_radius_px: Optional[float] = None, max_pad_dist_px: Optional[float] = None,
                   pad_thresh: float = 0.85, min_pad_um: float = 12.0,
                   gen_kwargs: Optional[dict] = None,
                   on_event: Optional[Callable[..., None]] = None) -> List[Device]:
    """Select + route devices over the plan's flakes (proposal's coverage / target-N modes).
    ``target=N`` stops once N clean devices are placed (TARGET-N); ``target=None`` routes as many
    as it can (MAX-COVERAGE). Returns the selected :class:`Device` list.

    ``sharing_aware=True`` (default) uses the coverage-optimizing sequential-commit selector
    (:func:`_select_coverage`, ported from the dev-bench ``autogen``): all pads detected once,
    flakes routed one-at-a-time most-constrained-first, each COMMITTED as an obstacle so the
    electrode restrictions hold ACROSS devices (no crossing leads, <=1 shared pad). This packs
    devices densely on a shared pad array -- the right choice for real chips.

    ``sharing_aware=False`` uses the simpler one-device-per-FIELD selector: crop a camera field
    per flake, route it independently, and keep chosen devices ``>= device_min_sep_px`` apart
    (default ``0.5 * field``). Faster/simpler but not sharing-aware, so it under-covers a dense
    pad array.

    SPEED (a real chip has hundreds of flakes): ``min_flake_area_px`` drops tiny detections;
    ``max_attempts`` caps how many flakes are routed (default ``5*target`` or 60); a per-route
    ``timeout_s`` in ``gen_kwargs`` bounds a single hard flake.
    """
    _need_np()
    from .electrodes import detect_and_route
    from .electrodes.pipeline import AutodrawError

    gen_kwargs = gen_kwargs or {}
    mosaic = plan.mosaic

    if sharing_aware:                                        # coverage-optimizing (default)
        return _select_coverage(plan, pattern=pattern, target=target, max_attempts=max_attempts,
                                min_flake_area_px=min_flake_area_px, obs_radius_px=obs_radius_px,
                                max_pad_dist_px=max_pad_dist_px, pad_thresh=pad_thresh,
                                min_pad_um=min_pad_um, geom=gen_kwargs, on_event=on_event)

    # --- simple one-device-per-field selector (sharing_aware=False) ------------------------
    # detect_and_route uses its own param names -- translate the generate.py geometry keys.
    dr = dict(gen_kwargs)
    if "wire_px" in dr:
        dr["wire_width_px"] = dr.pop("wire_px")
    if "gap_px" in dr:
        dr["spacing_px"] = dr.pop("gap_px")
    if fov_hw is None:
        fov_hw = mosaic.fov_hw or (min(mosaic.image.shape[0], 960),
                                   min(mosaic.image.shape[1], 960))
    if device_min_sep_px is None:
        device_min_sep_px = 0.5 * min(fov_hw)
    if max_attempts is None:
        max_attempts = (5 * int(target)) if target else 60

    def ev(kind, **kw):
        if on_event is not None:
            on_event(kind, **kw)

    flakes = [f for f in plan.flakes if f.area >= min_flake_area_px]
    flakes.sort(key=lambda f: -f.area)                      # try the biggest flakes first
    chosen: List[Device] = []
    attempts = 0
    ev("select", n_flakes=len(flakes), target=target)
    for f in flakes:
        if any(np.hypot(*(f.pixel - d.flake.pixel)) < device_min_sep_px for d in chosen):
            continue                                        # too close to an already-chosen device
        if attempts >= max_attempts:
            ev("select_cap", attempts=attempts, chosen=len(chosen))
            break                                           # stop routing -- bound the wall-clock
        attempts += 1
        field, click, (x0, y0) = _crop_field(mosaic.image, f.pixel, fov_hw)
        try:
            polys = detect_and_route(field, click_xy=click, pattern=pattern, **dr)
        except AutodrawError as e:
            ev("skip", pixel=tuple(f.pixel.tolist()), reason=str(e))
            continue
        except Exception as e:                              # defensive: never abort the sweep
            ev("skip", pixel=tuple(f.pixel.tolist()), reason=f"{type(e).__name__}: {e}")
            continue
        # The route is converted with origin="center" (the field's geometric centre -> micron
        # (0,0)) and place_design_at pins THAT to stage_xy, so stage_xy must be the field
        # centre's stage position, not the flake's (they differ when the crop clamps at an edge).
        fh, fw = field.shape
        field_centre_px = (x0 + (fw - 1) / 2.0, y0 + (fh - 1) / 2.0)
        s = mosaic.stage_of(field_centre_px)
        dev = Device(index=len(chosen), flake=f,
                     stage_xy=(float(s[0]), float(s[1])),
                     polys_px_field=polys, field_shape=(int(fh), int(fw)),
                     field_origin=(int(x0), int(y0)),
                     label=f"dev{len(chosen)}@({f.pixel[0]:.0f},{f.pixel[1]:.0f})")
        chosen.append(dev)
        ev("device", device=dev)
        if target is not None and len(chosen) >= int(target):
            break
    return chosen


# --------------------------------------------------------------------------- run the chip

def _writefield_um(bx) -> Tuple[float, float]:
    """The exposure write-field size (µm) for the active objective, from getMagSettings
    (``writeFieldx`` = X, ``writeField`` = Y). Falls back to the typical 200x150 if unreadable."""
    try:
        f = bx.get_mag_settings()["fields"]
        wx, wy = float(f.get("writeFieldx", 200.0)), float(f.get("writeField", 150.0))
        if wx > 0 and wy > 0:
            return (wx, wy)
    except Exception:
        pass
    return (200.0, 150.0)


def _estimate_jobs(polys_um, wf) -> int:
    """Estimate how many write-fields (~= queue jobs) a design occupies: the bounding box of all
    polygons tiled by the write-field size. This is how the machine slices a design, so a design
    spread across the scan tiles into many fields even when the devices themselves are compact."""
    _need_np()
    if not polys_um:
        return 0
    allpts = np.vstack([np.asarray(p, float) for p in polys_um])
    w = float(allpts[:, 0].max() - allpts[:, 0].min())
    h = float(allpts[:, 1].max() - allpts[:, 1].min())
    wx, wy = float(wf[0]), float(wf[1])
    return int(np.ceil(max(w, 1e-9) / wx)) * int(np.ceil(max(h, 1e-9) / wy))


def _trim_to_job_budget(devices, mosaic, wf, max_jobs):
    """Drop the most spatially-outlying devices until the merged design's estimated write-field
    count fits ``max_jobs`` (the machine's queue cap). Returns ``(kept_devices, n_dropped, est)``.
    The kept devices are the most compact cluster -- shorter total extent -> fewer write-fields."""
    _need_np()
    dev_polys = [[mosaic.stage_of(p) for p in dev.polys_mosaic_px()] for dev in devices]
    cents = np.asarray([(np.vstack(sp).mean(0) if sp else np.zeros(2)) for sp in dev_polys], float)

    def est_for(idxs):
        polys = [p for i in idxs for p in dev_polys[i]]
        return _estimate_jobs(polys, wf)

    keep = list(range(len(devices)))
    est = est_for(keep)
    dropped = 0
    while len(keep) > 1 and est > max_jobs:
        c = cents[keep].mean(0)
        far = max(keep, key=lambda i: float(np.hypot(*(cents[i] - c))))
        keep.remove(far)
        dropped += 1
        est = est_for(keep)
    kept = [devices[i] for i in keep]
    for newi, dev in enumerate(kept):                        # re-index + relabel for a clean report
        dev.index = newi
        dev.label = f"dev{newi}@({dev.flake.pixel[0]:.0f},{dev.flake.pixel[1]:.0f})"
    return kept, dropped, est


def _run_global(bx, mosaic, devices, site_of, *, layer, dry_run, emit,
                registration_offset_um, slice_timeout, expose_timeout, ev):
    """Merge every device into ONE design (absolute stage microns), ``loadDesign`` it a single
    time and place it once -- so the app shows the whole set instead of only the last device.
    Returns a per-device :class:`SiteResult` list (they share the one global design)."""
    sites = [site_of(d) for d in devices]
    if not devices:
        return []

    # Each device's routed metal -> mosaic pixels -> absolute stage microns. Concatenated, this
    # is one design covering the whole scanned region (the affine preserves each device's shape;
    # its y-flip is the same image-y-down -> design-y-up flip pixels_to_microns applies).
    global_polys_um = []
    for dev in devices:
        for p_mosaic in dev.polys_mosaic_px():
            global_polys_um.append(mosaic.stage_of(p_mosaic))
    if not global_polys_um:
        return [SiteResult(s, "no_device", msg="no polygons to place") for s in sites]

    try:
        _info, off = ad.load_design_from_polys(bx, global_polys_um, layer=layer)
    except ImportError as e:
        return [SiteResult(s, "error", msg=f"global design not loaded (no GDS writer): {e}")
                for s in sites]
    except Exception as e:
        return [SiteResult(s, "error", msg=f"global load failed: {e}") for s in sites]

    # The polys are authored in ABSOLUTE stage microns, so restore that absolute placement:
    # place_design_at(off, (0,0)) translates by off - (align+datum), undoing the loader's
    # bbox-min normalisation while still compensating the alignOffset/waferDatum chain.
    try:
        ad.place_design_at(bx, off, (0.0, 0.0), registration_offset_um=registration_offset_um)
    except Exception as e:
        return [SiteResult(s, "error", design_offset_um=(float(off[0]), float(off[1])),
                           msg=f"global placement failed: {e}") for s in sites]

    offt = (float(off[0]), float(off[1]))
    n = [len(d.polys_px_field) for d in devices]

    if dry_run:                                              # GATE: whole design placed, not fired
        for s in sites:
            ev("placed", site=s)
        return [SiteResult(s, "placed", n_polys=n[i], design_offset_um=offt,
                           msg="global design (placed, not exposed)")
                for i, s in enumerate(sites)]

    if emit == "queue":                                     # one merged design -> queue N/A
        warnings.warn(
            "combine='global' loaded+placed ONE merged design; per-device queue_add does not "
            "apply. Fire the whole design from the GUI 'Expose!', or use combine='per_device' "
            "with emit='queue' to position one job per device.")
        for s in sites:
            ev("placed", site=s)
        return [SiteResult(s, "placed", n_polys=n[i], design_offset_um=offt,
                           msg="global design loaded; fire from GUI Expose!")
                for i, s in enumerate(sites)]

    ev("expose", site=sites[0])                             # emit == "expose": fire the whole set
    bx.slice(timeout=slice_timeout)
    bx.expose(timeout=expose_timeout)
    return [SiteResult(s, "exposed", n_polys=n[i], design_offset_um=offt,
                       msg="global design (single exposure)") for i, s in enumerate(sites)]


def run_chip(bx, mosaic: MosaicMap, *, pattern: str = "fet2", target: Optional[int] = None,
             dry_run: bool = True, layer: int = 1, combine: str = "global",
             registration_offset_um: Tuple[float, float] = (0.0, 0.0),
             emit: str = "queue", goto_each: bool = False,
             sharing_aware: bool = True, fov_hw: Optional[Tuple[int, int]] = None,
             device_min_sep_px: Optional[float] = None, obs_radius_px: Optional[float] = None,
             max_pad_dist_um: Optional[float] = 200.0, min_flake_area_px: float = 0.0,
             max_attempts: Optional[int] = None,
             max_jobs: int = 300, writefield_um: Optional[Tuple[float, float]] = None,
             overhang_um: float = 5.0, wire_um: float = 2.0, gap_um: Optional[float] = None,
             wide_mult: float = 5.0, route_timeout_s: float = 2.0,
             gen_kwargs: Optional[dict] = None,
             pad_thresh: float = 0.85, pad_min_area_frac: Optional[float] = None,
             min_pad_um: float = 12.0, detect_align: bool = True, flake_method: str = "auto",
             dose: Optional[float] = None, focus: float = 0.0,
             slice_timeout: float = 300.0, expose_timeout: float = 3600.0,
             on_event: Optional[Callable[..., None]] = None
             ) -> Tuple[ChipPlan, List[SiteResult]]:
    """Recognise the chip, select devices, and place them for exposure.

    Each device is routed in a camera field cropped from the mosaic, then converted to microns.
    ``place_design_at`` folds in the galvoOffset/alignOffset/waferDatum chain via
    ``get_placement_info``. **Emission is gated by ``dry_run``** (default ``True``): everything is
    routed, loaded and *placed* in the app -- ready to inspect / hand to the GUI -- but nothing
    focuses, slices or fires.

    ``combine`` chooses how the selected devices become a design:
      * ``"global"`` (default) -- merge EVERY device into ONE design in absolute stage microns
        and ``loadDesign`` it a single time, so the app shows the whole set at once. (Per-device
        loading overwrites, so only the last device would remain -- this is why global is the
        default.) Live (``dry_run=False``) ``slice`` + ``expose`` the whole design ONCE.
      * ``"per_device"`` -- load + place each device separately (each ``loadDesign`` overwrites
        the previous). Use with ``emit="queue"`` to position one job per device and let the GUI
        Job Queue fire them.

    ``emit`` (per_device live only): ``"queue"`` (``queue_add`` a job per device, GUI fires --
    recommended while MATLAB issue #1 the API-exposure freeze stands) or ``"expose"`` (``slice`` +
    ``expose`` over the API -- fires the laser, freezes the camera ~10 s/field).

    Electrode geometry (in microns, converted to px via the mosaic scale): ``overhang_um`` (pad
    overlap, default 5), ``wire_um`` (lead width), ``wide_mult`` (how much leads widen toward the
    pad), ``gap_um`` (lead-lead clearance; ``None`` keeps the engine default). Speed knobs:
    ``min_flake_area_px``, ``max_attempts``, ``route_timeout_s`` (see :func:`select_devices`).

    A per-device problem never aborts the run. Returns ``(chip_plan, results)``;
    ``SiteResult.status`` in {``placed``, ``queued``, ``exposed``, ``no_device``, ``error``}.
    """
    _need_np()

    def ev(kind, **kw):
        if on_event is not None:
            on_event(kind, **kw)

    if emit not in ("queue", "expose"):
        raise ValueError("emit must be 'queue' or 'expose'")
    if combine not in ("global", "per_device"):
        raise ValueError("combine must be 'global' or 'per_device'")

    # Build the electrode-geometry kwargs (um -> px via the mosaic scale), in generate.py's param
    # names; the field-crop selector translates them for detect_and_route. Explicit gen_kwargs win.
    upp = mosaic.um_per_px or 0.5
    geom: dict = {"wide_mult": float(wide_mult), "timeout_s": float(route_timeout_s)}
    if wire_um:
        geom["wire_px"] = float(wire_um) / upp
    if overhang_um is not None:
        geom["overhang_px"] = float(overhang_um) / upp
    if gap_um:
        geom["gap_px"] = float(gap_um) / upp
    geom.update(gen_kwargs or {})

    # For the live queue path each job needs a dose; resolve a None dose from the machine's
    # current expose parameters once, up front (so we fail loudly here, not per device).
    if not dry_run and emit == "queue" and dose is None:
        try:
            dose = float(bx.get_expose_parameters().get("dose"))
        except Exception:
            dose = None

    plan = build_chip_plan(mosaic, pad_thresh=pad_thresh, pad_min_area_frac=pad_min_area_frac,
                           min_pad_um=min_pad_um, detect_align=detect_align,
                           flake_method=flake_method)
    ev("mapped", plan=plan)
    devices = select_devices(plan, pattern=pattern, target=target, sharing_aware=sharing_aware,
                             fov_hw=fov_hw, device_min_sep_px=device_min_sep_px,
                             obs_radius_px=obs_radius_px,
                             max_pad_dist_px=(float(max_pad_dist_um) / upp if max_pad_dist_um else None),
                             min_flake_area_px=min_flake_area_px, max_attempts=max_attempts,
                             pad_thresh=pad_thresh, min_pad_um=min_pad_um,
                             gen_kwargs=geom, on_event=on_event)

    # JOB-COUNT GUARD (combine='global'): the machine slices the whole design bbox into write-fields
    # and caps the queue at ~300. A design spread over the scan tiles into far more than that, so
    # trim the most-outlying devices until the merged design fits (report what was dropped).
    if combine == "global" and devices:
        wf = writefield_um or _writefield_um(bx)
        devices, dropped, est = _trim_to_job_budget(devices, mosaic, wf, int(max_jobs))
        plan.devices = devices
        if dropped:
            ev("job_trim", kept=len(devices), dropped=dropped, est_jobs=est, max_jobs=int(max_jobs))
            warnings.warn(
                f"combine='global': the full set would slice into ~{est} write-fields (> the "
                f"{int(max_jobs)}-job machine limit); kept the {len(devices)} most-compact devices "
                f"and dropped {dropped}. Scan a smaller region, lower --target, or expose in batches "
                f"for the rest.")
    plan.devices = devices                   # expose for overlays / inspection

    def _site(d):
        return Site(index=d.index, stage_xy=d.stage_xy, label=d.label,
                    pixel=(float(d.flake.pixel[0]), float(d.flake.pixel[1])))

    # ---- GLOBAL: merge every device into ONE design, load + place once --------------------
    if combine == "global":
        return plan, _run_global(bx, mosaic, devices, _site, layer=layer, dry_run=dry_run,
                                 emit=emit, registration_offset_um=registration_offset_um,
                                 slice_timeout=slice_timeout, expose_timeout=expose_timeout,
                                 ev=ev)

    # ---- PER-DEVICE: load + place (+ optionally queue/expose) each -------------------------
    results: List[SiteResult] = []
    for dev in devices:
        site = _site(dev)
        ev("device_run", site=site)

        if goto_each:
            try:
                bx.goto_wait(x=dev.stage_xy[0], y=dev.stage_xy[1])
            except Exception as e:
                results.append(SiteResult(site, "error", msg=f"goto failed: {e}"))
                continue

        # Author this device in ABSOLUTE stage microns (same model as combine='global', but one
        # design at a time), so both selectors' devices place correctly: mosaic pixels -> stage.
        polys_um = [mosaic.stage_of(p) for p in dev.polys_mosaic_px()]
        try:
            info, off = ad.load_design_from_polys(bx, polys_um, layer=layer)
        except ImportError as e:                            # no GDS writer available
            results.append(SiteResult(site, "error", n_polys=len(dev.polys_px_field),
                                      msg=f"design not loaded (no GDS writer): {e}"))
            continue
        except Exception as e:
            results.append(SiteResult(site, "error", n_polys=len(dev.polys_px_field),
                                      msg=f"load failed: {e}"))
            continue

        try:
            ad.place_design_at(bx, off, (0.0, 0.0),
                               registration_offset_um=registration_offset_um)
        except Exception as e:
            results.append(SiteResult(site, "error", n_polys=len(dev.polys_px_field),
                                      design_offset_um=(float(off[0]), float(off[1])),
                                      msg=f"placement failed: {e}"))
            continue

        if dry_run:                                          # GATE: routed + loaded + placed
            results.append(SiteResult(site, "placed", n_polys=len(dev.polys_px_field),
                                      design_offset_um=(float(off[0]), float(off[1])),
                                      msg="dry run (placed, not exposed)"))
            ev("placed", site=site)
            continue

        if emit == "queue":                                  # position a job; GUI fires later
            if dose is None:
                results.append(SiteResult(site, "error", n_polys=len(dev.polys_px_field),
                                          design_offset_um=(float(off[0]), float(off[1])),
                                          msg="no dose for queue_add: pass dose= (the machine "
                                              "reported none)"))
                continue
            try:
                bx.queue_add(x=dev.stage_xy[0], y=dev.stage_xy[1], dose=dose, focus=focus,
                             enabled=True)
            except Exception as e:
                results.append(SiteResult(site, "error", n_polys=len(dev.polys_px_field),
                                          design_offset_um=(float(off[0]), float(off[1])),
                                          msg=f"queue_add failed: {e}"))
                continue
            results.append(SiteResult(site, "queued", n_polys=len(dev.polys_px_field),
                                      design_offset_um=(float(off[0]), float(off[1]))))
            ev("queued", site=site)
            continue

        ev("expose", site=site)                              # emit == "expose": LIVE laser
        bx.slice(timeout=slice_timeout)
        bx.expose(timeout=expose_timeout)
        results.append(SiteResult(site, "exposed", n_polys=len(dev.polys_px_field),
                                  design_offset_um=(float(off[0]), float(off[1]))))

    if emit == "queue" and not dry_run and any(r.status == "queued" for r in results):
        warnings.warn(
            "run_chip queued devices but did NOT call queue_start -- start the run from the "
            "GUI (Job Queue) after verifying the placement overlay. Only the LAST-loaded "
            "design is resident; confirm the queue's per-job placement convention on the rig "
            "(MATLAB issue #2) before firing."
        )
    return plan, results


def scan_and_run_chip(bx, calib=None, *, mosaic_image=None, mosaic_stage_ref=(0.0, 0.0),
                      mosaic_pix_ref=None, mosaic_um_per_px: Optional[float] = None,
                      grid: Tuple[int, int] = (2, 2),
                      step_um: Optional[Tuple[float, float]] = None, overlap: float = 0.3,
                      center: bool = False, square: bool = True, settle: float = 0.3,
                      refine: bool = True, downsample: int = 1, autofocus: str = "off",
                      af_z_range_um: float = 15.0, af_z_step_um: float = 2.0,
                      af_track_range_um: float = 5.0, af_settle: float = 0.3,
                      pattern: str = "fet2",
                      target: Optional[int] = None, dry_run: bool = True,
                      on_event: Optional[Callable[..., None]] = None,
                      **run_kwargs) -> Tuple[ChipPlan, List[SiteResult]]:
    """End-to-end headless whole-chip loop.

    Build a :class:`MosaicMap` either by SCANNING (stage-move ``grid`` + register stitch via
    :func:`stitch_scan`) or by INGESTING a supplied ``mosaic_image`` (a machine **Map**
    mosaic; needs ``mosaic_um_per_px`` and the ``mosaic_stage_ref``/``mosaic_pix_ref``
    anchor), then run :func:`run_chip`. ``calib`` is the rig-measured camera<->stage map
    (2x3 ``M`` / dict / :class:`~beamxplorer.autodraw.CameraStageCalibration`), required for
    both paths. Emission stays gated by ``dry_run``. Returns ``(chip_plan, results)``.
    """
    if calib is None:
        raise ValueError("scan_and_run_chip needs a camera<->stage calibration (calib=); "
                         "measure one with examples/phase1_calib.py")
    if mosaic_image is not None:
        if mosaic_um_per_px is None:
            raise ValueError("ingesting a mosaic_image needs mosaic_um_per_px")
        mosaic = mosaic_from_image(mosaic_image, calib, um_per_px=mosaic_um_per_px,
                                   pix_ref=mosaic_pix_ref, stage_ref=mosaic_stage_ref)
    else:
        mosaic = stitch_scan(bx, calib, grid=grid, step_um=step_um, overlap=overlap,
                             center=center, square=square, settle=settle, refine=refine,
                             downsample=downsample, autofocus=autofocus,
                             af_z_range_um=af_z_range_um, af_z_step_um=af_z_step_um,
                             af_track_range_um=af_track_range_um, af_settle=af_settle,
                             on_event=on_event)
    return run_chip(bx, mosaic, pattern=pattern, target=target, dry_run=dry_run,
                    on_event=on_event, **run_kwargs)


# ------------------------------------------------------------------ dataset collection

def collect_dataset(plan: ChipPlan, results=None, outdir: str = "dataset", *,
                    stamp: Optional[str] = None, crops: bool = True, crop_px: int = 256,
                    extra_meta: Optional[dict] = None) -> str:
    """Quietly append ONE scan to a growing training dataset -- the raw material for a future AI
    flake detector, gathered passively during normal runs (NO extra machine time).

    Saves, under ``outdir`` with a unique ``stamp``:
      * ``<stamp>_mosaic.png`` -- the stitched overview (the raw frame; re-label with masks / the
        auto_pattern DL recogniser OFFLINE anytime);
      * ``crops/<stamp>_f###.png`` -- a native-res window around each detected flake (the training
        unit), if ``crops``;
      * ``<stamp>.json`` -- the manifest: the pixel<->stage transform + scale, every DETECTED flake
        (weak labels: pixel / area / source / triangle / bbox), the pad boxes, and the SELECTED
        devices (GOLD labels -- flakes the router/operator confirmed routable). Merge ``extra_meta``
        (objective, sample id, dose, notes...).

    Returns the manifest JSON path. Offline, convert the manifests to YOLO-seg / COCO to train.
    """
    _need_np()
    import json
    import os
    import time as _time
    from PIL import Image

    os.makedirs(outdir, exist_ok=True)
    if crops:
        os.makedirs(os.path.join(outdir, "crops"), exist_ok=True)
    if stamp is None:
        stamp = str(int(_time.time() * 1000))

    mosaic = plan.mosaic
    img = np.asarray(mosaic.image)
    H, W = img.shape
    Image.fromarray(img).save(os.path.join(outdir, f"{stamp}_mosaic.png"))

    flakes = []
    for i, f in enumerate(plan.flakes):
        cx, cy = float(f.pixel[0]), float(f.pixel[1])
        rec = {"id": i, "pixel": [cx, cy], "area": float(f.area), "source": f.source,
               "vertices": (np.asarray(f.vertices, float).tolist()
                            if f.vertices is not None else None)}
        if crops:
            half = int(crop_px // 2)
            x0 = max(0, min(int(cx) - half, W - min(crop_px, W)))
            y0 = max(0, min(int(cy) - half, H - min(crop_px, H)))
            sub = img[y0:y0 + min(crop_px, H), x0:x0 + min(crop_px, W)]
            cpath = os.path.join("crops", f"{stamp}_f{i:03d}.png")
            Image.fromarray(sub).save(os.path.join(outdir, cpath))
            rec["crop"] = {"path": cpath, "origin": [x0, y0]}
        flakes.append(rec)

    selected = []
    for r in (results or []):
        if r.site.pixel is None:
            continue
        selected.append({"label": r.site.label, "pixel": list(r.site.pixel),
                         "stage_xy": list(r.site.stage_xy), "status": r.status})

    manifest = {
        "stamp": stamp,
        "image": f"{stamp}_mosaic.png",
        "image_shape": [int(H), int(W)],
        "um_per_px": float(mosaic.um_per_px),
        "transform": {"M_lin": mosaic.M_lin.tolist(), "pix_ref": mosaic.pix_ref.tolist(),
                      "stage_ref": mosaic.stage_ref.tolist()},
        "n_pads": plan.chipmap.n_pads,
        "pads": [{"pixel": list(s["pixel"]), "bbox": list(s["bbox"])} for s in plan.chipmap.sites],
        "flakes": flakes,                      # weak labels (classical detector)
        "selected_devices": selected,          # gold labels (router/operator-confirmed)
        "meta": dict(extra_meta or {}),
    }
    path = os.path.join(outdir, f"{stamp}.json")
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    return path
