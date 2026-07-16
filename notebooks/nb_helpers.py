"""Helpers for the BeamXplorer AutoDraw notebook bench (lives in the merged app).

Jobs:
* ``bootstrap()`` -- put this merged SDK on ``sys.path`` so ``import beamxplorer`` (client +
  ``autorun`` whole-chip API + ``autodraw`` + the vendored ``electrodes`` engine incl. the DL
  recogniser) resolves, and locate the auto_pattern dev repo (only the labeled ``label_dataset``
  + the ``review_dataset.py`` GUI live there).
* ``start_sim()`` -- an in-process position-aware big-chip simulator, **inlined here** (no
  dependency on an ``examples/`` script) over ``beamxplorer.gui.simserver``.
* inline matplotlib overlays + a mosaic save/load + dataset loaders.

Everything drives the **merged** package; nothing here talks to a real rig (the notebook cells
make the SDK calls explicitly so the API usage stays visible).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- paths

def bootstrap(auto_pattern_dir: str | None = None, verbose: bool = True) -> dict:
    """Put the merged SDK on ``sys.path`` and locate the auto_pattern dev repo (for the
    dataset + review GUI). ``auto_pattern_dir`` overrides the default / ``$AUTO_PATTERN_DIR``.
    Idempotent. Returns the resolved dirs."""
    sdk_dir = Path(__file__).resolve().parents[1]                 # .../beamxplorer_merged
    ap = (auto_pattern_dir or os.environ.get("AUTO_PATTERN_DIR")
          or r"C:\Users\Nanyte\Desktop\auto_pattern")
    ap_dir = Path(ap)
    if str(sdk_dir) not in sys.path:
        sys.path.insert(0, str(sdk_dir))                          # -> import beamxplorer (merged)
    dirs = {"sdk": sdk_dir, "auto_pattern": ap_dir}
    if verbose:
        for name, d in dirs.items():
            print(f"{name:12s}: {d}  {'(ok)' if Path(d).exists() else '(MISSING!)'}")
    return dirs


# ----------------------------------------------------------------- in-process simulator
#  A position-aware big-chip SimServer (inlined from the SDK's scan_and_run fixture): an
#  (ncell+1)^2 bright pad lattice with a dark equilateral flake per cell, served as
#  position-dependent camera crops so a stage-move scan reconstructs the chip. Runs entirely
#  on beamxplorer.gui.simserver -- no rig, no examples/ script.

def _sim():
    from beamxplorer.gui import simserver as ss
    return ss


def synth_chip_image(ncell: int = 4, pitch: int = 320, pad: int = 90, margin: int = 110,
                     tri: int = 120, seed: int = 7):
    """A synthetic whole-chip overview: an ``(ncell+1)^2`` bright pad lattice with a dark
    equilateral flake centred in each of the ``ncell^2`` cells. Returns
    ``(image, flake_centres, pad_centres)`` in pixel coords."""
    rng = np.random.default_rng(seed)
    npad = ncell + 1
    W = H = margin * 2 + ncell * pitch
    yy, xx = np.mgrid[0:H, 0:W]
    base = 112 + 22 * xx / W + 10 * yy / H + rng.integers(-5, 6, size=(H, W))
    img = np.clip(base, 0, 255).astype(np.uint8)
    pads = []
    for i in range(npad):
        for j in range(npad):
            x0, y0 = margin + i * pitch, margin + j * pitch
            img[y0:y0 + pad, x0:x0 + pad] = 235
            pads.append([x0 + pad / 2.0, y0 + pad / 2.0])
    flakes = []
    c30, s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
    for i in range(ncell):
        for j in range(ncell):
            cx = margin + (i + 0.5) * pitch + pad / 2.0
            cy = margin + (j + 0.5) * pitch + pad / 2.0
            verts = [(cx, cy - tri), (cx - tri * c30, cy + tri * s30),
                     (cx + tri * c30, cy + tri * s30)]
            _fill_tri(img, verts, 45)
            flakes.append([cx, cy])
    return img, flakes, pads


def _fill_tri(img, verts, value):
    ys = [v[1] for v in verts]
    for y in range(int(min(ys)), int(max(ys)) + 1):
        xs = []
        for k in range(3):
            x1, y1 = verts[k]
            x2, y2 = verts[(k + 1) % 3]
            if y1 == y2:
                continue
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        if len(xs) >= 2:
            xs.sort()
            img[y, int(math.ceil(xs[0])):int(xs[-1]) + 1] = value


def _make_chip_sim(ncell=4, mag="20", sensor=960, start_z=5006.0, **synth_kwargs):
    ss = _sim()

    class ChipSimServer(ss.SimServer):
        """A SimServer whose camera returns a crop of a big synthetic chip centred on the
        current stage position -- so a stage-move scan grid reconstructs the chip.
        M_lin = diag(upp, -upp) (stage y up, image y down), the reflected form phase1_calib fits."""

        def __init__(self, big_img, upp, origin, *, sensor=960, mag="20", focus_z=5000.0,
                     start_z=5006.0, **kw):
            super().__init__(**kw)
            self._big = np.asarray(big_img, np.uint8)
            self._upp = float(upp)
            self._origin = np.asarray(origin, float)
            self._sensor = int(sensor)
            self.mag = mag
            self._focus_z = float(focus_z)
            self.az = ss._Axis(float(start_z), ss._Z_SPEED)

        def M_lin(self):
            return np.array([[self._upp, 0.0], [0.0, -self._upp]], float)

        def _frame(self, downsample):
            d = max(1, int(downsample))
            pos = self._pos()
            bp = self._origin + np.array([pos["x"] / self._upp, -pos["y"] / self._upp])
            s = self._sensor
            x0 = int(round(bp[0] - s / 2.0))
            y0 = int(round(bp[1] - s / 2.0))
            H, W = self._big.shape
            crop = np.full((s, s), 118, np.uint8)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(W, x0 + s), min(H, y0 + s)
            if sx1 > sx0 and sy1 > sy0:
                crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self._big[sy0:sy1, sx0:sx1]
            defocus = abs(pos["z"] - self._focus_z)
            if defocus > 0.5:
                from scipy.ndimage import gaussian_filter
                crop = gaussian_filter(crop, sigma=min(8.0, defocus / 6.0)).astype(np.uint8)
            px = crop.tobytes()
            if d > 1:
                return ss._downsample_avg(px, s, s, d)
            return px, s, s

    big_img, flakes, _pads = synth_chip_image(ncell=ncell, **synth_kwargs)
    upp = ss._UM_PER_PX[mag]
    H, W = big_img.shape
    s0 = (1500.0, -800.0)
    big_centre = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    origin = big_centre - np.array([s0[0] / upp, -s0[1] / upp])
    srv = ChipSimServer(big_img, upp, origin, sensor=sensor, mag=mag, start_z=start_z, port=0)
    return srv, big_img, flakes, upp, origin


def start_sim(ncell: int = 4, **kw):
    """Start the in-process position-aware big-chip simulator. Returns
    ``(server, port, M_lin, big_img, flake_centres, um_per_px)``. Stop with ``server.stop()``."""
    srv, big_img, flakes, upp, _origin = _make_chip_sim(ncell=ncell, **kw)
    srv.start()
    return srv, srv.port, srv.M_lin(), big_img, flakes, upp


# -------------------------------------------------------------------- mosaic save/load

def save_mosaic(mosaic, outdir):
    """Persist a ``MosaicMap`` as ``mosaic.png`` + ``mosaic.json`` (pixel->stage transform +
    scale + fov). Scan now, recognise/route later without re-scanning. Returns the dir."""
    import json
    from PIL import Image
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    img = np.asarray(mosaic.image)
    Image.fromarray(img).save(outdir / "mosaic.png")
    meta = {
        "M_lin": np.asarray(mosaic.M_lin, float).tolist(),
        "pix_ref": np.asarray(mosaic.pix_ref, float).tolist(),
        "stage_ref": np.asarray(mosaic.stage_ref, float).tolist(),
        "um_per_px": float(mosaic.um_per_px),
        "fov_hw": (list(mosaic.fov_hw) if mosaic.fov_hw else None),
        "shape": [int(img.shape[0]), int(img.shape[1])],
        "n_tiles": len(getattr(mosaic, "tiles", []) or []),
    }
    (outdir / "mosaic.json").write_text(json.dumps(meta, indent=2))
    return outdir


def load_mosaic(outdir):
    """Rebuild a ``MosaicMap`` saved by :func:`save_mosaic` (offline recognition / routing)."""
    import json
    from PIL import Image
    from beamxplorer import autorun as ar
    outdir = Path(outdir)
    img = np.asarray(Image.open(outdir / "mosaic.png").convert("L"))
    meta = json.loads((outdir / "mosaic.json").read_text())
    return ar.mosaic_from_image(
        img, np.array(meta["M_lin"], float), um_per_px=meta["um_per_px"],
        pix_ref=meta["pix_ref"], stage_ref=meta["stage_ref"],
        fov_hw=(tuple(meta["fov_hw"]) if meta["fov_hw"] else None))


# ------------------------------------------------------------------------- dataset

def find_label_dataset(dirs=None):
    """Locate the auto_pattern labeled dataset (``samples/data base/label_dataset``)."""
    if dirs and "auto_pattern" in dirs:
        ap = Path(dirs["auto_pattern"])
    else:
        ap = Path(os.environ.get("AUTO_PATTERN_DIR")
                  or r"C:\Users\Nanyte\Desktop\auto_pattern")
    return ap / "samples" / "data base" / "label_dataset"


def load_dataset(ds_dir):
    """Walk ``<class>/<stem>.png (+ _mask.png + .json)`` -> ``(records, counts)``."""
    import json
    from collections import Counter
    ds_dir = Path(ds_dir)
    records, counts = [], Counter()
    for cdir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
        cls = cdir.name
        for png in sorted(cdir.glob("*.png")):
            if png.name.endswith("_mask.png"):
                continue
            stem = png.stem
            jp = cdir / f"{stem}.json"
            feats, tags = {}, []
            if jp.exists():
                try:
                    meta = json.loads(jp.read_text())
                    feats = meta.get("features", {}) or {}
                    tags = meta.get("tags", []) or []
                except Exception:
                    pass
            records.append({"cls": cls, "stem": stem, "crop": png,
                            "mask": cdir / f"{stem}_mask.png",
                            "features": feats, "tags": tags})
            counts[cls] += 1
    return records, counts


def montage(records, cls, n=12, cols=6, mask=False, figsize_scale=1.7):
    """A deterministic grid of up to ``n`` crops for class ``cls`` (optionally mask-overlaid)."""
    import matplotlib.pyplot as plt
    recs = [r for r in records if r["cls"] == cls]
    idx = list(range(len(recs)))
    if len(idx) > n:
        step = len(idx) / float(n)
        idx = [int(i * step) for i in range(n)]
    recs = [recs[i] for i in idx]
    rows = max(1, (len(recs) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * figsize_scale, rows * figsize_scale))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.set_axis_off()
    for ax, r in zip(axes, recs):
        ax.imshow(plt.imread(str(r["crop"])), cmap="gray")
        if mask and r["mask"].exists():
            m = plt.imread(str(r["mask"]))
            m = m[..., 0] if m.ndim == 3 else m
            ax.imshow(np.ma.masked_where(m < 0.5, np.ones_like(m)),
                      cmap="autumn", alpha=0.35, vmin=0, vmax=1)
        tag = f" +{len(r['tags'])}" if r["tags"] else ""
        ax.set_title(r["stem"] + tag, fontsize=7)
    fig.suptitle(f"{cls}  ({len(recs)} of "
                 f"{sum(1 for x in records if x['cls']==cls)} shown)", fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------- plotting

def _ax(ax, figsize):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def show_gray(img, title=None, ax=None, figsize=(6, 6)):
    ax = _ax(ax, figsize)
    ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    return ax


def plot_chip(plan, results=None, devices=None, ax=None, figsize=(8, 8),
              show_pads=True, show_flakes=True, show_devices=True, title=None):
    """Inline chip overlay: pad boxes (cyan), flakes (yellow), routed metal (orange), device
    labels (green placed / red skipped). ``devices`` defaults to ``plan.devices``."""
    from matplotlib.patches import Rectangle, Circle, Polygon as MplPolygon
    ax = _ax(ax, figsize)
    ax.imshow(np.asarray(plan.mosaic.image), cmap="gray", vmin=0, vmax=255)
    if show_pads:
        for s in plan.chipmap.sites:
            x, y, w, h = s["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#4dccff", lw=1.2))
    if show_flakes:
        for f in plan.flakes:
            cx, cy = f.pixel
            ax.add_patch(Circle((cx, cy), 8, fill=False, ec="#ffd21a", lw=1.2))
    devs = devices if devices is not None else getattr(plan, "devices", [])
    if show_devices:
        for dev in devs:
            for poly in dev.polys_mosaic_px():
                pts = np.asarray(poly, float)
                if len(pts) >= 3:
                    ax.add_patch(MplPolygon(pts, closed=True, fill=False, ec="#ff8c00", lw=1.0))
    if results:
        placed = {r.site.label for r in results
                  if r.status in ("placed", "queued", "exposed")}
        for r in results:
            if r.site.pixel is None:
                continue
            cx, cy = r.site.pixel
            ax.text(cx + 10, cy + 10, r.site.label.split("@")[0], fontsize=8,
                    color="#2ecc5a" if r.site.label in placed else "#f0554a")
    n_dev = len(devs)
    ax.set_title(title or f"chip: {plan.chipmap.n_pads} pads (cyan) | "
                          f"{len(plan.flakes)} flakes (yellow) | {n_dev} devices (orange)")
    ax.set_axis_off()
    return ax


def show_segmentation(crop, seg, ax=None, figsize=(4, 4), title=None):
    """Overlay a ``recognizer.segment_flake`` result: mask (warm), router triangle (cyan)."""
    from matplotlib.patches import Polygon as MplPolygon
    ax = _ax(ax, figsize)
    ax.imshow(np.asarray(crop), cmap="gray", vmin=0, vmax=255)
    mask = getattr(seg, "mask", None)
    if mask is not None:
        ax.imshow(np.ma.masked_where(~np.asarray(mask, bool), np.ones_like(mask)),
                  cmap="autumn", alpha=0.35, vmin=0, vmax=1)
    tri = getattr(seg, "triangle", None)
    if tri is not None:
        ax.add_patch(MplPolygon(np.asarray(tri, float), closed=True, fill=False,
                                ec="#00e5ff", lw=1.6))
    label = getattr(seg, "label", "?")
    backend = getattr(seg, "backend", "?")
    ax.set_title(title or f"{backend}: {label}", fontsize=9)
    ax.set_axis_off()
    return ax


def event_collector():
    """A ``(events, on_event)`` pair; pass ``on_event`` to ``run_chip`` / ``select_devices``."""
    events: list[tuple] = []

    def on_event(kind, **kw):
        events.append((kind, kw))
    return events, on_event


def skip_table(events):
    """From collected events, return ``{pixel, reason}`` rows for skipped flakes."""
    rows = []
    for kind, kw in events:
        if kind == "skip":
            rows.append({"pixel": tuple(round(v) for v in kw.get("pixel", ())),
                         "reason": (kw.get("reason") or "")[:70]})
    return rows
