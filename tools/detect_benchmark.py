"""Benchmark the flake detector / image-op backend on real wafer maps.

Merged-folder port of ``auto_pattern/tools/detect_benchmark.py`` (imports rewired
to ``beamxplorer.electrodes``), extended with a ``--cv2`` switch so the OpenCV
backend in :mod:`beamxplorer.electrodes._imageops` can be A/B'd per function
against the numpy/skimage path.

For each image it runs V2 (or V1) on a fixed native-res crop and reports:

  * count      : triangles accepted (the "number of targets found" = COVERAGE)
  * equi%      : fraction near-equilateral (side ratio < 1.3 AND every angle in
                 45-75 deg) -- a precision proxy for these CVD equilateral flakes
  * good%      : equi AND dark-contrast (a stricter target proxy = ACCURACY)
  * med_side   : median side length (px)
  * dup%       : fraction of detections overlapping another (IoU>0.3), ~0 wanted
  * time       : wall-clock detect time (s)

No ground truth exists, so equi%/good%/dup% are proxies; the overlay PNGs
(``<stem>_bench_<method>.png``) are the visual check. ASCII stdout (cp936-safe).

Usage:
    PYTHONIOENCODING=utf-8 python tools/detect_benchmark.py \
        --crop 2000 --method v2 --images 4,5,1 --cv2 all --out-dir <scratch>
    ... --cv2 none                 # force the numpy/skimage reference path
    ... --cv2 imresize,median3     # only these functions on cv2
    ... --images sample            # the bundled sample_chip.bmp only
    ... --json out.json            # machine-readable rows (for A/B diffing)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The cv2 backend reads its default from the environment at import time, so the
# --cv2 switch must be applied BEFORE beamxplorer.electrodes is first imported.
_argv = sys.argv[1:]
for _i, _a in enumerate(_argv):
    if _a == "--cv2" and _i + 1 < len(_argv):
        os.environ["BX_IMAGEOPS_CV2"] = _argv[_i + 1]
    elif _a.startswith("--cv2="):
        os.environ["BX_IMAGEOPS_CV2"] = _a.split("=", 1)[1]

import recognize as rz                                    # noqa: E402
import beamxplorer.electrodes as ad                       # noqa: E402
from beamxplorer.electrodes import _imageops as io        # noqa: E402

# Real 129MP wafer maps live in the upstream dev bench (read-only reference).
# This is a DEV tool, not shipped app code -- the path is a default, overridable
# with --base, and missing images are skipped rather than fatal.
BASE = Path(os.environ.get(
    "BX_SAMPLE_BASE", r"C:\Users\Nanyte\Desktop\auto_pattern\samples\data base"))

TARGETS = {
    "1": "20260609_mapping/1.bmp", "4": "20260609_mapping/4.bmp",
    "5": "20260609_mapping/5.bmp", "3": "20260609_mapping/3.bmp",
    "2": "20260609_mapping/2.bmp", "6": "20260609_mapping/6.bmp",
    "2-1": "20260612_MAPPING/2-1.bmp", "2-2": "20260612_MAPPING/2-2.bmp",
    "2-3": "20260612_MAPPING/2-3.bmp", "2-4": "20260612_MAPPING/2-4.bmp",
    "3-1": "20260617_mapping/3-1.bmp", "3-2": "20260617_mapping/3-2.bmp",
}
# The bundled portable chip image -- always available, no external dependency.
SAMPLE = Path(ad.__file__).resolve().parent / "data" / "sample_chip.bmp"


def _angles_deg(v):
    v = np.asarray(v, float)
    a = []
    for i in range(3):
        p0 = v[i]; p1 = v[(i + 1) % 3]; p2 = v[(i + 2) % 3]
        u = p1 - p0; w = p2 - p0
        cs = np.dot(u, w) / (np.hypot(*u) * np.hypot(*w) + 1e-9)
        a.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
    return np.array(a)


def _sides(v):
    v = np.asarray(v, float)
    return np.array([np.hypot(*(v[i] - v[(i + 1) % 3])) for i in range(3)])


def _iou_tri(a, b):
    from beamxplorer.electrodes.triangles_v2 import _convex_intersection_area
    inter = _convex_intersection_area(a, b)
    ua = io.polyarea(a[:, 0], a[:, 1]); ub = io.polyarea(b[:, 0], b[:, 1])
    uni = ua + ub - inter
    return inter / uni if uni > 0 else 0.0


def quality(verts, img_d, grid_thresh=0.80):
    """Per-detection quality proxies over a list of 3x2 vertices."""
    if len(verts) == 0:
        return dict(n=0, equi=0.0, good=0.0, med_side=0.0, dup=0.0)
    non_grid = img_d[img_d < grid_thresh]
    sub = float(np.percentile(non_grid, 80)) if non_grid.size > 1000 else float(np.median(img_d))
    equi = np.zeros(len(verts), bool)
    good = np.zeros(len(verts), bool)
    sides_all = []
    for i, v in enumerate(verts):
        s = _sides(v); sides_all.append(np.mean(s))
        ang = _angles_deg(v)
        is_equi = (s.max() / max(s.min(), 1e-6) < 1.3) and np.all((ang > 45) & (ang < 75))
        equi[i] = is_equi
        # dark-contrast proxy: interior mean darker than substrate
        cx, cy = int(np.clip(v[:, 0].mean(), 0, img_d.shape[1] - 1)), \
            int(np.clip(v[:, 1].mean(), 0, img_d.shape[0] - 1))
        dark = img_d[cy, cx] < sub - 0.02
        good[i] = is_equi and dark
    dup = 0
    n = len(verts)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(np.mean(_sides(verts[i])) - np.mean(_sides(verts[j]))) > \
               2 * max(np.mean(_sides(verts[i])), np.mean(_sides(verts[j]))):
                continue
            if _iou_tri(verts[i], verts[j]) > 0.3:
                dup += 1
                break
    return dict(n=n, equi=float(equi.mean()), good=float(good.mean()),
                med_side=float(np.median(sides_all)), dup=dup / max(1, n))


def run_one(name, path, *, crop, center, method, out_dir, repeat=1):
    arr, info = rz.load_image(str(path), crop=crop, center=center)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(2)
    _, img_d = io.read_gray(arr)
    best = None
    dt = float("inf")
    for _ in range(max(1, repeat)):
        t0 = time.time()
        if method == "v1":
            r = ad.detect_material_triangles(arr)
        else:
            r = ad.detect_material_triangles_v2(arr)
        dt = min(dt, time.time() - t0)      # min over repeats = least noisy timing
        best = r
    verts = list(best.vertices)
    q = quality(verts, img_d)
    if out_dir:
        _overlay(arr, verts, Path(out_dir) / f"{name}_bench_{method}.png")
    return dict(name=name, crop=list(arr.shape), time=dt, **q)


def _overlay(arr, verts, out_path):
    from PIL import Image, ImageDraw
    u8 = io._to_uint8(arr)
    im = Image.fromarray(np.repeat(u8[:, :, None], 3, 2).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for v in verts:
        pts = [(float(x), float(y)) for x, y in v]
        dr.line(pts + [pts[0]], fill=(255, 60, 255), width=2)
    im.save(str(out_path))


def _resolve(key):
    """Map an --images key to a path (or None if unavailable)."""
    if key == "sample":
        return SAMPLE if SAMPLE.is_file() else None
    if key in TARGETS:
        p = BASE / TARGETS[key]
        return p if p.is_file() else None
    p = Path(key)
    return p if p.is_file() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="benchmark the flake detector on real maps")
    ap.add_argument("--images", default="sample,4,5,1",
                    help="comma keys from TARGETS, 'sample', 'all', or paths")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--crop", type=int, default=2000)
    ap.add_argument("--center", type=int, nargs=2, default=None)
    ap.add_argument("--method", default="v2", choices=["v1", "v2"])
    ap.add_argument("--out-dir", default=None, dest="out_dir")
    ap.add_argument("--repeat", type=int, default=1, help="detect N times, report the min time")
    ap.add_argument("--cv2", default=None,
                    help="cv2 backend: all | none | comma-separated function names "
                         "(applied via BX_IMAGEOPS_CV2 before import)")
    ap.add_argument("--json", default=None, help="write the rows to this JSON file")
    ap.add_argument("--label", default=None, help="tag for the JSON rows (e.g. 'baseline')")
    args = ap.parse_args(argv)

    keys = list(TARGETS) if (args.all or args.images == "all") else \
        [k.strip() for k in args.images.split(",")]
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    st = io.cv2_backend_status()
    print(f"detector benchmark: method={args.method} crop={args.crop} repeat={args.repeat}")
    print(f"cv2: available={st['available']} version={st['version']} "
          f"enabled={sorted(st['enabled']) if st['enabled'] else '(none)'}")
    print(f"{'img':<7} {'count':>5} {'equi%':>6} {'good%':>6} {'medS':>5} "
          f"{'dup%':>5} {'time_s':>7}")
    print("-" * 48)
    rows = []
    for k in keys:
        path = _resolve(k)
        if path is None:
            print(f"{k:<7}  (unavailable - skipped)")
            continue
        try:
            r = run_one(k, path, crop=args.crop, center=args.center,
                        method=args.method, out_dir=args.out_dir, repeat=args.repeat)
        except Exception as e:
            print(f"{k:<7}  ERR {type(e).__name__}: {e}")
            continue
        r["label"] = args.label or ""
        r["cv2"] = sorted(st["enabled"])
        rows.append(r)
        print(f"{r['name']:<7} {r['n']:>5} {r['equi']*100:>5.0f}% {r['good']*100:>5.0f}% "
              f"{r['med_side']:>5.0f} {r['dup']*100:>4.0f}% {r['time']:>7.1f}")
    if rows:
        print("-" * 48)
        print(f"{'TOT':<7} {sum(r['n'] for r in rows):>5} "
              f"{np.mean([r['equi'] for r in rows])*100:>5.0f}% "
              f"{np.mean([r['good'] for r in rows])*100:>5.0f}% "
              f"{'':>5} {np.mean([r['dup'] for r in rows])*100:>4.0f}% "
              f"{sum(r['time'] for r in rows):>7.1f}")
        # the headline coverage number: good triangles actually found
        print(f"good triangles (count*good%): "
              f"{sum(r['n'] * r['good'] for r in rows):.0f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
