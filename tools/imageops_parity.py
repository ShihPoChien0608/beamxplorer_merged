"""Per-function A/B of the cv2 backend in ``beamxplorer.electrodes._imageops``.

The end-to-end detector benchmark (``tools/detect_benchmark.py``) says whether a
cv2 swap changes the ANSWER; this says whether it changes the INTERMEDIATE, and
by how much, plus what it buys in time. Together they decide which swaps stay on.

Every input is produced by replaying the real V2 pipeline stages on a real crop,
so each op sees exactly the data it sees in production (not synthetic noise).

Agreement is reported per return kind:
  * bool mask  -> IoU and the number of differing pixels
  * float img  -> max / mean absolute difference
  * scalar     -> absolute difference
  * labels     -> component count + identical foreground partition
  * points     -> vertex count + max nearest-neighbour distance

ASCII stdout (cp936-safe).

Usage:
    PYTHONIOENCODING=utf-8 python tools/imageops_parity.py --image sample --crop 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import recognize as rz                                    # noqa: E402
import beamxplorer.electrodes as ad                       # noqa: E402
from beamxplorer.electrodes import _imageops as io        # noqa: E402

SAMPLE = Path(ad.__file__).resolve().parent / "data" / "sample_chip.bmp"
BASE = Path(r"C:\Users\Nanyte\Desktop\auto_pattern\samples\data base")
TARGETS = {"1": "20260609_mapping/1.bmp", "4": "20260609_mapping/4.bmp",
           "5": "20260609_mapping/5.bmp"}


def _time(fn, *a, **kw):
    """(result, best-of-3 seconds)."""
    best = float("inf")
    out = None
    for _ in range(3):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        best = min(best, time.perf_counter() - t0)
    return out, best


def _agree(ref, got):
    """Describe how closely `got` matches `ref`, per return kind."""
    if isinstance(ref, tuple):                       # label8 -> (labels, n)
        rl, rn = ref
        gl, gn = got
        same_fg = bool(np.array_equal(rl > 0, gl > 0))
        return f"n={rn}/{gn} fg_identical={same_fg}", (same_fg and rn == gn)
    if np.isscalar(ref) or (isinstance(ref, float)):
        d = abs(float(ref) - float(got))
        return f"|d|={d:.2e}", d < 1e-3
    ref = np.asarray(ref)
    got = np.asarray(got)
    if ref.dtype == bool:
        if ref.shape != got.shape:
            return f"SHAPE {ref.shape}!={got.shape}", False
        inter = np.logical_and(ref, got).sum()
        union = np.logical_or(ref, got).sum()
        iou = inter / union if union else 1.0
        diff = int((ref != got).sum())
        return f"IoU={iou:.6f} ndiff={diff}", iou > 0.9999
    if ref.ndim == 2 and got.ndim == 2 and ref.shape == got.shape:
        d = np.abs(ref.astype(float) - got.astype(float))
        return f"max|d|={d.max():.3e} mean|d|={d.mean():.3e}", d.max() < 1e-6
    # point lists (longest_boundary / convex_hull_xy)
    if ref.ndim == 2 and ref.shape[1] == 2:
        from scipy.spatial import cKDTree
        if len(got) == 0 or len(ref) == 0:
            return f"n={len(ref)}/{len(got)}", False
        d, _ = cKDTree(ref).query(got)
        return f"n={len(ref)}/{len(got)} max_nn={d.max():.3f}px", d.max() < 1e-6
    return f"shape {ref.shape} vs {got.shape}", False


def build_inputs(img_d):
    """Replay the V2 pipeline to get a realistic input for every op."""
    rows, cols = img_d.shape
    ref = io.imresize.reference
    raw_bright = img_d > 0.80
    grid_mask = io.box_any.reference(raw_bright, 41)
    img_small = ref(img_d, (max(1, round(rows / 8)), max(1, round(cols / 8))))
    bg_small = io.grey_dilate_disk.reference(img_small, 5)
    bg = ref(bg_small, (rows, cols))
    img_bh = io.median3.reference(np.maximum(0.0, bg - img_d))
    img_half = ref(img_bh, (max(1, round(rows / 2)), max(1, round(cols / 2))))
    n_tiles = np.maximum([2, 2], np.round(np.array(img_half.shape) / 100)).astype(int)
    img_enh = ref(io.adapthisteq.reference(img_half, tuple(n_tiles), 0.02), (rows, cols))
    m = io.adaptive_binarize_bright.reference(img_enh, 0.55)
    m[grid_mask] = False
    m = io.area_open.reference(m, 30)
    # a single clean component, for the boundary tracer
    lbl, n = io.label8.reference(m)
    comp = None
    if n:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        comp = (lbl == int(np.argmax(sizes)))
    return dict(img_d=img_d, img_small=img_small, bg_small=bg_small, img_bh=img_bh,
                img_half=img_half, img_enh=img_enh, mask=m, comp=comp,
                raw_bright=raw_bright, rows=rows, cols=cols, n_tiles=tuple(n_tiles))


def cases(x):
    """(name, args) per accelerated function, with production-realistic inputs."""
    rows, cols = x["rows"], x["cols"]
    cy, cx = rows // 2, cols // 2
    out = [
        ("box_any", (x["raw_bright"], 41)),
        ("grey_dilate_disk", (x["img_small"], 5)),
        ("binary_open_disk", (x["mask"], 3)),
        ("fill_holes", (x["mask"],)),
        ("area_open", (x["mask"], 30)),
        ("label8", (x["mask"],)),
        ("distance_transform", (x["mask"],)),
        ("imresize", (x["bg_small"], (rows, cols))),
        ("median3", (np.maximum(0.0, x["img_bh"]),)),
        ("adapthisteq", (x["img_half"], x["n_tiles"], 0.02)),
        ("adaptive_binarize_bright", (x["img_enh"], 0.55)),
        ("otsu", (x["img_bh"],)),
        ("flood", (x["img_d"], cy, cx, 0.05)),
    ]
    if x["comp"] is not None:
        out.append(("longest_boundary", (x["comp"],)))
        pts = np.column_stack(np.nonzero(x["comp"])[::-1]).astype(float)
        if len(pts) > 3:
            out.append(("convex_hull_xy", (pts,)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="per-function cv2 vs reference parity")
    ap.add_argument("--image", default="sample")
    ap.add_argument("--crop", type=int, default=2000)
    args = ap.parse_args(argv)

    st = io.cv2_backend_status()
    if not st["available"]:
        print("cv2 not available - nothing to compare")
        return 1
    path = SAMPLE if args.image == "sample" else (
        BASE / TARGETS[args.image] if args.image in TARGETS else Path(args.image))
    if not path.is_file():
        print(f"image unavailable: {path}")
        return 1

    arr, _ = rz.load_image(str(path), crop=args.crop)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(2)
    _, img_d = io.read_gray(arr)
    print(f"imageops parity: {path.name} crop={img_d.shape} cv2={st['version']}")
    print(f"{'function':<26} {'ref_s':>7} {'cv2_s':>7} {'x':>5}  {'agreement':<34} ok")
    print("-" * 92)

    x = build_inputs(img_d)
    exact = []
    drift = []
    for name, a in cases(x):
        pub = getattr(io, name)
        ref_impl = getattr(pub, "reference", pub)
        cv_impl = io._CV2_IMPLS.get(name)
        if cv_impl is None:
            print(f"{name:<26}  (no cv2 impl registered)")
            continue
        try:
            r_out, r_t = _time(ref_impl, *a)
        except Exception as e:
            print(f"{name:<26}  REF ERR {type(e).__name__}: {e}")
            continue
        try:
            c_out, c_t = _time(cv_impl, *a)
        except Exception as e:
            print(f"{name:<26}  CV2 ERR {type(e).__name__}: {e}")
            continue
        desc, ok = _agree(r_out, c_out)
        speed = r_t / c_t if c_t > 0 else float("inf")
        print(f"{name:<26} {r_t:>7.3f} {c_t:>7.3f} {speed:>4.1f}x  {desc:<34} "
              f"{'EXACT' if ok else 'drift'}")
        (exact if ok else drift).append(name)

    print("-" * 92)
    print(f"exact ({len(exact)}): {', '.join(exact) or '-'}")
    print(f"drift ({len(drift)}): {', '.join(drift) or '-'}")
    print("drift is not automatically bad -- detect_benchmark.py decides those on "
          "end-to-end accuracy/coverage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
