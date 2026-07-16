"""Benchmark contact-pad detection: legacy global threshold vs the cv2 ensemble
vs the cv2 ensemble + lattice recovery.

There is no pad ground truth, but the pads ARE a manufactured lattice, which
gives strong proxies:

  * pads     : how many pads were returned (coverage)
  * grid     : did a 2-D lattice fit at all (coordmap.fit_grid)
  * resid    : RMS lattice fit residual in px -- ACCURACY. A detector returning
               junk cannot fit a tight lattice, so a LOW residual on a HIGH pad
               count is hard to fake.
  * occ%     : occupied lattice nodes / (cols*rows) -- COVERAGE against the
               chip's own periodic structure, the closest thing to recall here.
  * pred     : pads recovered from the lattice (source="grid")
  * time     : wall-clock detect time (s)

A method is better when it raises occ% and pad count WITHOUT raising resid
(more pads, still a consistent lattice = real pads, not false positives).

ASCII stdout (cp936-safe).

Usage:
    PYTHONIOENCODING=utf-8 python tools/pad_benchmark.py --images sample,4,5,1 --crop 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import recognize as rz                                        # noqa: E402
import beamxplorer.electrodes as ad                           # noqa: E402
from beamxplorer.electrodes import _imageops as io            # noqa: E402
from beamxplorer.electrodes import pads as P                  # noqa: E402
from beamxplorer.electrodes.coordmap import fit_grid          # noqa: E402

SAMPLE = Path(ad.__file__).resolve().parent / "data" / "sample_chip.bmp"
BASE = Path(r"C:\Users\Nanyte\Desktop\auto_pattern\samples\data base")
TARGETS = {"1": "20260609_mapping/1.bmp", "4": "20260609_mapping/4.bmp",
           "5": "20260609_mapping/5.bmp", "2": "20260609_mapping/2.bmp",
           "3": "20260609_mapping/3.bmp", "6": "20260609_mapping/6.bmp"}


def _resolve(key):
    if key == "sample":
        return SAMPLE if SAMPLE.is_file() else None
    if key in TARGETS:
        p = BASE / TARGETS[key]
        return p if p.is_file() else None
    p = Path(key)
    return p if p.is_file() else None


def measure(pads):
    """Lattice-consistency proxies over a pad list.

    The lattice is fitted on WHOLE pads only (a clipped pad's centroid is its
    visible fragment's, which would inflate the residual and make a detector
    that finds MORE edge pads look worse) -- but occupancy counts every pad.
    """
    n = len(pads)
    pred = sum(1 for p in pads if p.source == "grid")
    clip = sum(1 for p in pads if p.clipped)
    base = dict(n=n, grid=False, resid=float("nan"), occ=float("nan"),
                pred=pred, clip=clip, dims="-")
    if n < 4:
        return base
    whole = [p for p in pads if not p.clipped]
    fit_on = whole if len(whole) >= 4 else pads
    g = fit_grid(np.array([p.center for p in fit_on], float))
    if g is None:
        return base
    nodes = max(1, g.cols * g.rows)
    taken = set()
    for p in pads:
        try:
            taken.add(g.index_of(p.center))
        except Exception:
            pass
    inside = [t for t in taken if 0 <= t[0] < g.cols and 0 <= t[1] < g.rows]
    return dict(n=n, grid=True, resid=float(g.residual_px),
                occ=len(inside) / nodes, pred=pred, clip=clip,
                dims=f"{g.cols}x{g.rows}")


def run(img_d, method):
    rows, cols = img_d.shape
    min_area = 0.004 * rows * cols
    t0 = time.perf_counter()
    if method == "legacy":
        pads = P._detect_threshold(img_d, 0.70, min_area)
    elif method == "cv2":
        pads = P.detect_contact_pads(img_d, 0.70, 0.004, predict_grid=False)
    else:
        pads = P.detect_contact_pads(img_d, 0.70, 0.004, predict_grid=True)
    dt = time.perf_counter() - t0
    r = measure(pads)
    r["time"] = dt
    return r, pads


def overlay(arr, pads, out_path):
    from PIL import Image, ImageDraw
    u8 = io._to_uint8(arr)
    im = Image.fromarray(np.repeat(u8[:, :, None], 3, 2).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for p in pads:
        x, y, w, h = [float(v) for v in p.bbox]
        # magenta = measured, green = recovered from the lattice
        col = (60, 255, 60) if p.source == "grid" else (255, 60, 255)
        dr.rectangle([x, y, x + w, y + h], outline=col, width=3)
    im.save(str(out_path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="benchmark contact-pad detection")
    ap.add_argument("--images", default="sample,4,5,1")
    ap.add_argument("--crop", type=int, default=2000)
    ap.add_argument("--out-dir", default=None, dest="out_dir")
    args = ap.parse_args(argv)

    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    print(f"pad benchmark: crop={args.crop} cv2={io.cv2_backend_status()['version']}")
    print(f"{'img':<7} {'method':<10} {'pads':>5} {'clip':>5} {'dims':>6} {'resid':>7} "
          f"{'occ%':>6} {'pred':>5} {'time_s':>7}")
    print("-" * 74)
    for k in [s.strip() for s in args.images.split(",")]:
        path = _resolve(k)
        if path is None:
            print(f"{k:<7}  (unavailable - skipped)")
            continue
        arr, _ = rz.load_image(str(path), crop=args.crop)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(2)
        _, img_d = io.read_gray(arr)
        for method in ("legacy", "cv2", "cv2+grid"):
            try:
                r, pads = run(img_d, method)
            except Exception as e:
                print(f"{k:<7} {method:<10} ERR {type(e).__name__}: {e}")
                continue
            occ = "  n/a" if not np.isfinite(r["occ"]) else f"{r['occ']*100:5.0f}"
            res = "    n/a" if not np.isfinite(r["resid"]) else f"{r['resid']:7.2f}"
            print(f"{k:<7} {method:<10} {r['n']:>5} {r['clip']:>5} {r['dims']:>6} {res} "
                  f"{occ}% {r['pred']:>5} {r['time']:>7.2f}")
            if args.out_dir:
                overlay(arr, pads, Path(args.out_dir) / f"{k}_pads_{method}.png")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
