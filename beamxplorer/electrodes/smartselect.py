"""Smart-select + feature pre-classification + dataset bootstrapping.

Dependency-free (numpy / scipy / scikit-image / Pillow only — no ML deps):

- ``smart_select(img, seed_xy)``  click -> object boundary mask. Flood region-grow
  with an auto tolerance, using the "multi-seed -> fuse" trick (the verified pattern
  behind one-touch phone selection: grow from the click PLUS a ring of nearby seeds
  on the same object, union, then keep the click's connected component) so the result
  is robust to exactly where you click.
- ``object_features(mask, img)``  regionprops shape + intensity descriptors.
- ``classify_object(features)``  RULE-BASED pre-classifier over those features ->
  (label, confidence, scores). Tune the thresholds as the dataset grows; later this
  can be swapped for a trained sklearn classifier on the same feature vectors.
- ``save_to_dataset(img, mask, label, ...)``  writes a crop PNG + mask PNG + JSON
  sidecar into ``<dataset>/<label>/`` (the folder-per-class / ImageFolder convention).

All operate on a small uint8 grayscale CROP around the click (the GUI passes a
native-resolution window via the memmap reader) — never the full ~129 MP frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

# Default classes offered in the GUI save picker. Domain terms from the 2026-07-01
# labelling: the irregular heterogeneous objects on transferred material are RESIST
# REMNANT (contamination to avoid when routing), not crystal flakes; pads come in clean /
# with-particles / edge variants. Users can still type any custom class.
CLASSES = ["pad", "pad_with_particles", "resist_remnant", "alignment_mark",
           "triangle", "flake", "substrate"]


def local_background(img, seed_xy, *, radii=(40, 120)):
    """Median intensity of an annulus around the click — the substrate NEXT TO the
    object, which is what "background" has to mean for a click-local decision.

    ``np.median(img)`` is not that. On a dense flake map the whole-image median is
    taken over a field of flakes, pads and marks, so on a bright-ish substrate it
    lands close to the seed value, the seed->background gap collapses, the
    tolerance floors out, and the fill walks from flake to flake across the frame.
    Measured on a real 129 MP map: one click grew a polygon spanning 112.8 M px —
    87% of the image — and the caller's only guard (does the outline contain the
    triangle's centroid?) passes trivially at that size.

    Falls back to the global median only when the annulus lands outside the image.
    """
    img = np.asarray(img)
    H, W = img.shape[:2]
    sx = int(round(seed_xy[0])); sy = int(round(seed_xy[1]))
    r_in, r_out = float(radii[0]), float(radii[1])
    y, x = np.ogrid[:H, :W]
    d2 = (x - sx) ** 2 + (y - sy) ** 2
    ring = (d2 >= r_in * r_in) & (d2 <= r_out * r_out)
    vals = img[ring]
    if vals.size < 32:                          # annulus off the edge — no better idea
        return float(np.median(img))
    # Median, not mean: the annulus WILL clip neighbouring flakes on a dense map,
    # and the median shrugs those off as long as they are under half of it.
    return float(np.median(vals))


def smart_select(img, seed_xy, *, tolerance=None, seed_radius=4, n_seeds=8,
                 close_iter=2, min_area=12, max_area_frac=0.7, max_area_px=None,
                 bg_radii=(40, 120)):
    """Click -> boolean object mask (or ``None`` if the fill ran away / is empty).

    ``img`` is a 2D uint8 grayscale array; ``seed_xy`` is ``(col, row)`` in it.

    ``max_area_frac`` is relative to the image GIVEN, so it only bounds anything
    if you hand this a click-local crop — on a full frame 0.7 permits a blob 70%
    of the map. Prefer ``max_area_px``: an absolute ceiling in pixels, which is
    the only bound that means the same thing at any crop size. A caller that
    knows the scale (µm/px, expected flake size) should always pass one.
    """
    from skimage.segmentation import flood
    from scipy import ndimage as ndi

    img = np.asarray(img)
    if img.ndim != 2:
        img = np.asarray(img)[..., 0]
    H, W = img.shape
    sx = int(round(seed_xy[0])); sy = int(round(seed_xy[1]))
    sx = min(max(sx, 0), W - 1); sy = min(max(sy, 0), H - 1)
    v0 = float(img[sy, sx])

    if tolerance is None:                       # auto: ~half the seed->background gap
        bg = local_background(img, (sx, sy), radii=bg_radii)
        tolerance = float(min(60.0, max(12.0, 0.55 * abs(v0 - bg))))

    # multi-seed: the click + a ring of nearby points that are on the SAME object
    seeds = [(sy, sx)]
    for k in range(n_seeds):
        a = 2.0 * np.pi * k / n_seeds
        ry = int(round(sy + seed_radius * np.sin(a)))
        rx = int(round(sx + seed_radius * np.cos(a)))
        if 0 <= ry < H and 0 <= rx < W and abs(float(img[ry, rx]) - v0) <= tolerance:
            seeds.append((ry, rx))

    mask = np.zeros((H, W), bool)
    for (ry, rx) in seeds:
        mask |= flood(img, (ry, rx), tolerance=tolerance)

    if close_iter:                              # bridge gaps, fill interior holes
        mask = ndi.binary_closing(mask, iterations=close_iter)
    mask = ndi.binary_fill_holes(mask)

    lbl, n = ndi.label(mask)                    # keep the component under the click
    keep = lbl[sy, sx]
    if keep == 0:
        return None
    mask = lbl == keep
    area = int(mask.sum())
    if area < min_area:
        return None
    ceiling = max_area_frac * H * W
    if max_area_px is not None:                 # absolute beats relative: see docstring
        ceiling = min(ceiling, float(max_area_px))
    if area > ceiling:                          # leaked into the substrate
        return None
    return mask


def object_features(mask, img):
    """Shape + intensity descriptors for a single-object boolean ``mask``."""
    from skimage import measure
    from scipy import ndimage as ndi

    mask = np.asarray(mask, bool)
    img = np.asarray(img, float)
    if not mask.any():
        return {}
    props = measure.regionprops(mask.astype(int), intensity_image=img)[0]
    area = float(props.area)
    per = float(props.perimeter) or 1.0
    major = float(props.axis_major_length) or 1.0   # skimage >=0.19 names
    minor = float(props.axis_minor_length) or 1e-6
    circularity = float(min(1.0, 4.0 * np.pi * area / (per * per)))
    aspect = float(major / max(minor, 1e-6))

    verts = 0                                   # corner count via Douglas-Peucker
    conts = measure.find_contours(mask.astype(float), 0.5)
    if conts:
        c = max(conts, key=len)
        approx = measure.approximate_polygon(c, tolerance=max(2.0, 0.035 * per))
        verts = max(0, len(approx) - 1)         # closed contour repeats first point

    inside = float(img[mask].mean())
    ring = ndi.binary_dilation(mask, iterations=6) & ~mask
    surround = float(img[ring].mean()) if ring.any() else inside

    return dict(area=area, solidity=float(props.solidity),
                eccentricity=float(props.eccentricity), extent=float(props.extent),
                circularity=circularity, aspect=aspect, vertices=int(verts),
                intensity=inside, contrast=inside - surround,
                major=major, minor=minor)


def classify_object(f, *, bright=10.0, dark=-10.0):
    """RULE-BASED pre-classifier -> (label, confidence, scores). Heuristic v1 over
    ``object_features``; refine the thresholds (or train a classifier) as data grows."""
    if not f:
        return "substrate", 0.0, {}
    is_bright = f["contrast"] > bright
    is_dark = f["contrast"] < dark
    flat = abs(f["contrast"]) <= abs(bright)
    solid = f["solidity"] > 0.85
    squarish = (0.62 <= f["circularity"] <= 0.92) and f["aspect"] < 1.4
    triangleish = f["vertices"] == 3 and f["solidity"] > 0.8 and f["aspect"] < 1.7
    irregular = f["solidity"] < 0.8

    s = {
        "pad": 2 * is_bright + 2 * squarish + solid + (4 <= f["vertices"] <= 6),
        "triangle": 2 * is_dark + 3 * triangleish + (f["aspect"] < 1.6),
        "flake_other": 2 * is_dark + solid + (not triangleish) - 2 * irregular,
        "particle": 2 * irregular + is_bright + (f["area"] < 400),
        "substrate": 2 * flat + irregular + (f["solidity"] < 0.6),
    }
    s = {k: float(max(0.0, v)) for k, v in s.items()}
    label = max(s, key=s.get)
    ordered = sorted(s.values(), reverse=True)
    top = ordered[0]; second = ordered[1] if len(ordered) > 1 else 0.0
    conf = 0.0 if top <= 0 else round((top - second) / top, 2)
    return label, conf, s


def select_and_classify(img, seed_xy, **kw):
    """Convenience: click -> (mask, features, label, confidence). ``mask`` is None on
    failure."""
    mask = smart_select(img, seed_xy, **kw)
    if mask is None:
        return None, {}, None, 0.0
    feats = object_features(mask, img)
    label, conf, _ = classify_object(feats)
    return mask, feats, label, conf


def _safe(name):
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name)) or "x"


def class_description(dataset_dir, label):
    """Read the stored per-class description (empty string if none)."""
    f = Path(dataset_dir) / _safe(label) / "_class.json"
    if f.is_file():
        try:
            return str(json.loads(f.read_text()).get("description", ""))
        except Exception:
            return ""
    return ""


def set_class_description(dataset_dir, label, description):
    """Persist a description for a class (what objects in this folder look like)."""
    d = Path(dataset_dir) / _safe(label)
    d.mkdir(parents=True, exist_ok=True)
    (d / "_class.json").write_text(json.dumps({"class": label,
                                               "description": description or ""}, indent=2))


def save_to_dataset(img, mask, label, *, dataset_dir, source_name="img",
                    features=None, margin=8, offset=(0, 0), comment="", description=None):
    """Write the object's crop + mask + JSON metadata into ``<dataset_dir>/<label>/``
    and return the crop path. ``offset`` = (col, row) of the crop in the full image
    (for locating the object on the source). ``comment`` is a per-object note stored in
    the sidecar; ``description`` (if given) is persisted as the CLASS description."""
    from PIL import Image

    img = np.asarray(img); mask = np.asarray(mask, bool)
    d = Path(dataset_dir) / _safe(label)
    d.mkdir(parents=True, exist_ok=True)
    if description is not None:
        set_class_description(dataset_dir, label, description)
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise ValueError("empty mask")
    y0 = max(0, int(ys.min()) - margin); y1 = min(mask.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin); x1 = min(mask.shape[1], int(xs.max()) + margin + 1)
    crop = img[y0:y1, x0:x1].astype(np.uint8)
    mcrop = (mask[y0:y1, x0:x1] * 255).astype(np.uint8)

    stem = _safe(source_name)
    k = 1
    while (d / f"{stem}_{k:04d}.png").exists():
        k += 1
    base = d / f"{stem}_{k:04d}"
    Image.fromarray(crop).save(str(base) + ".png")
    Image.fromarray(mcrop).save(str(base) + "_mask.png")
    meta = {
        "class": label, "source": source_name,
        "comment": comment or "",
        "class_description": class_description(dataset_dir, label),
        "bbox_in_crop": [x0, y0, x1 - x0, y1 - y0],
        "bbox_in_image": [int(offset[0]) + x0, int(offset[1]) + y0, x1 - x0, y1 - y0],
        "features": {k2: (round(v, 4) if isinstance(v, float) else v)
                     for k2, v in (features or {}).items()},
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(str(base) + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return str(base) + ".png"


def dataset_counts(dataset_dir):
    """How many crops are stored per class -> {class: n} (for the Dataset panel)."""
    d = Path(dataset_dir)
    out = {}
    if d.is_dir():
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            out[sub.name] = len([p for p in sub.glob("*.png") if not p.name.endswith("_mask.png")])
    return out
