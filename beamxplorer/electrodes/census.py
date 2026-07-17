"""Batch object census: detect + feature + cluster every object across the wafer maps.

The unsolved 'particle' problem is that a single deposited particle / material patch spans
a WIDE grayscale range (dark core, lighter body, bright specks), so a seed-similarity flood
(``smartselect.smart_select``) only grabs the sub-region near the click. This module segments
by **deviation from the local substrate** instead of similarity to a seed, so it captures the
whole heterogeneous object regardless of internal grey variation:

  bright pads / specks -> intensity ABOVE the substrate level;
  dark material / particles -> intensity BELOW it.

It then extracts **morphology + grayscale-RANGE** features (the heterogeneity itself becomes a
discriminator: material = high grey spread + irregular; pad = bright + square + flat) and
**clusters** them (scipy k-means, no ML deps) to PROPOSE classes across the whole database.
Feeds the same folder-per-class dataset as ``smartselect.save_to_dataset``.

Dependency-free: numpy / scipy / scikit-image / Pillow. Never loads the full ~129 MP frame --
detection runs on a memory-bounded downscaled read via ``imsource.open_source().region(step=)``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Cluster palette (RGB) for overlays -- distinct, colour-blind-ish.
_PALETTE = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163],
                     [255, 127, 0], [255, 255, 51], [166, 86, 40], [247, 129, 191],
                     [153, 153, 153], [0, 206, 209]], np.uint8)


def _point_in_triangle(p, v) -> bool:
    """True if point ``p=(x,y)`` lies inside triangle ``v`` (3x2). Self-contained
    (avoids importing the top-level ``recognize`` script)."""
    (x, y) = p
    (x1, y1), (x2, y2), (x3, y3) = np.asarray(v, float)
    d1 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d2 = (x - x3) * (y2 - y3) - (x2 - x3) * (y - y3)
    d3 = (x - x1) * (y3 - y1) - (x3 - x1) * (y - y1)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def load_downscaled(source, target_mp=5.0):
    """Read the WHOLE frame at ~``target_mp`` megapixels via the memmap region reader
    (never the full 129 MP). Returns ``(img_uint8, step)`` -- ``step`` maps downscaled
    px back to native (native = downscaled * step)."""
    H, W = source.shape
    step = max(1, int(round(((H * W) / (target_mp * 1e6)) ** 0.5)))
    return np.asarray(source.region(0, W, 0, H, step)), step


def _substrate_level(img):
    """Robust background (substrate) grey level = the histogram mode of the mid-range,
    ignoring the bright-pad and pure-black tails."""
    v = img[(img > 8) & (img < 250)]
    if v.size == 0:
        return float(np.median(img))
    hist = np.bincount(v.astype(np.intp), minlength=256)
    return float(np.argmax(hist))


def otsu_threshold(gray):
    """Otsu's threshold on a float image in [0,1] (auto grayscale split). Pure numpy so it
    stays dependency-light. Returns the threshold in [0,1]."""
    g = np.asarray(gray, float).ravel()
    g = g[np.isfinite(g)]
    if g.size == 0:
        return 0.5
    hist, edges = np.histogram(g, bins=256, range=(0.0, 1.0))
    hist = hist.astype(float)
    w = np.cumsum(hist); wb = w; wf = w[-1] - w
    centers = 0.5 * (edges[:-1] + edges[1:])
    csum = np.cumsum(hist * centers)
    tot = csum[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mb = csum / wb
        mf = (tot - csum) / wf
        between = wb * wf * (mb - mf) ** 2
    between[~np.isfinite(between)] = 0.0
    return float(centers[int(np.argmax(between))])


def polygonize_threshold(gray, thresh=None, *, bright=True, min_area=20, approx_tol=1.5,
                         close_r=1):
    """Threshold a grayscale image (float [0,1] or uint8) and return each feature's OUTLINE as
    a simplified ``[col,row]`` polygon -- e.g. to turn the substrate grid / pads / cross-marks in
    a chip image into an ALIGNMENT layer for maskless-litho registration. ``bright=True`` keeps
    features ABOVE ``thresh`` (bright squares/grid), ``bright=False`` keeps those BELOW (dark
    marks). ``thresh`` None -> Otsu auto. Components under ``min_area`` px are dropped; contours
    are Douglas-Peucker simplified by ``approx_tol`` px. GUI-free (numpy/scipy/scikit-image)."""
    from scipy import ndimage as ndi
    from skimage import measure
    g = np.asarray(gray, float)
    if g.max() > 1.5:                                   # uint8 -> [0,1]
        g = g / 255.0
    thr = otsu_threshold(g) if thresh is None else float(thresh)
    mask = (g >= thr) if bright else (g <= thr)
    if close_r > 0:                                     # bridge 1px gaps in the grid
        mask = ndi.binary_closing(mask, iterations=int(close_r))
    lab, n = ndi.label(mask)
    out = []
    for i in range(1, n + 1):
        comp = lab == i
        if int(comp.sum()) < min_area:
            continue
        cs = measure.find_contours(comp.astype(float), 0.5)
        if not cs:
            continue
        cnt = max(cs, key=len)                           # (row, col) sub-pixel outline
        poly = np.column_stack([cnt[:, 1], cnt[:, 0]])   # -> [col, row]
        if approx_tol > 0 and len(poly) > 4:
            poly = measure.approximate_polygon(poly, float(approx_tol))
        if len(poly) >= 3:
            out.append(poly.astype(float))
    return out


def segment_objects(img, *, min_area=25, max_area_frac=0.25, dark_k=0.55, bright_k=0.55,
                    close_r=2):
    """Salient objects = pixels that deviate from the substrate level (dark material /
    particles below it, bright pads / specks above it). Morphological close merges the
    heterogeneous parts of one particle into a single blob. Returns an int label image
    (0 = background) on the SAME grid as ``img``."""
    from scipy import ndimage as ndi
    from skimage import morphology

    img = np.asarray(img)
    sub = _substrate_level(img)
    hi = float(img.max()); lo = float(img.min())
    dark = img < sub - dark_k * max(1.0, sub - lo)          # below substrate
    bright = img > sub + bright_k * max(1.0, hi - sub)      # above substrate
    sal = dark | bright
    if close_r > 0:
        sal = ndi.binary_closing(sal, morphology.disk(close_r))
    sal = ndi.binary_fill_holes(sal)
    lbl0, n0 = ndi.label(sal)                              # drop components < min_area
    if n0:                                                 # (scipy: version-proof, no
        sizes0 = np.bincount(lbl0.ravel())                #  deprecated remove_small_objects)
        keep0 = np.flatnonzero(sizes0 >= int(min_area)); keep0 = keep0[keep0 != 0]
        sal = np.isin(lbl0, keep0)
    lbl, n = ndi.label(sal)
    if n == 0:
        return lbl
    # drop anything that leaked into a substrate-sized region (whole-frame smears)
    big = int(max_area_frac * img.size)
    sizes = np.bincount(lbl.ravel())
    for i in np.where(sizes > big)[0]:
        if i != 0:
            lbl[lbl == i] = 0
    return ndi.label(lbl > 0)[0]


def detect_particles(source, cx, cy, win, *, exclude_tri=None, min_area=40, max_area=150,
                     dark_k=0.65, bright_k=0.6, grow=2):
    """Small deviating blobs in a native-res window around ``(cx, cy)`` = **particles**:
    substrate fragments (from cutting) or airborne dust — CANNOT be plasma-etched, so the
    router must route AROUND them. These are usually DARKER than substrate and SMALL, so
    the defaults are tuned tight: ``min_area`` drops substrate speckle, ``max_area`` drops
    flake-/pad-sized objects (so other triangles aren't mistaken for dust), ``dark_k`` is
    fairly strict. (Measured: loose settings over-detect on dense triangle maps and crush
    coverage — see PROJECT_SUMMARY.) Returns obstacle polygons (full-image ``[col,row]``,
    grown by ``grow`` px). Drops anything whose centroid falls in the target flake
    ``exclude_tri`` (3x2) -- the device's own material, not a particle."""
    from scipy import ndimage as ndi
    from skimage import measure
    H, W = source.shape
    x0 = max(0, int(cx - win)); x1 = min(W, int(cx + win))
    y0 = max(0, int(cy - win)); y1 = min(H, int(cy + win))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = np.ascontiguousarray(source.region(x0, x1, y0, y1, 1))
    if crop.ndim != 2:
        crop = crop[..., 0]
    labels = segment_objects(crop, min_area=min_area, max_area_frac=0.5,
                             dark_k=dark_k, bright_k=bright_k)
    tri = np.asarray(exclude_tri, float) if exclude_tri is not None else None
    out = []
    for sl_i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels[sl] == sl_i
        area = int(m.sum())
        if not (min_area <= area <= max_area):          # pads / whole flakes excluded
            continue
        ys, xs = np.where(m)
        ccx = float(xs.mean() + sl[1].start + x0); ccy = float(ys.mean() + sl[0].start + y0)
        if tri is not None:
            if _point_in_triangle((ccx, ccy), tri):
                continue                                # the device's own flake
        full = np.zeros(labels.shape, bool); full[sl] = m
        if grow > 0:
            full = ndi.binary_dilation(full, iterations=int(grow))
        cs = measure.find_contours(full.astype(np.float64), 0.5)
        if not cs:
            continue
        cnt = max(cs, key=len)
        out.append(np.column_stack([cnt[::2, 1] + x0, cnt[::2, 0] + y0]))
    return out


def select_by_deviation(img, seed_xy, *, snap_frac=0.04, **seg_kw):
    """Particle-mode click -> object mask. Segments the crop by deviation-from-substrate
    (``segment_objects``) and returns the object under the click, snapping to the nearest
    object within ``snap_frac`` of the crop if the click just misses. Captures a
    HETEROGENEOUS particle whole, where ``smartselect.smart_select``'s seed-similarity
    flood grabs only the click's grey band (or leaks). Returns a bool mask or ``None``."""
    img = np.asarray(img)
    labels = segment_objects(img, **seg_kw)
    H, W = labels.shape
    sx = min(max(int(round(seed_xy[0])), 0), W - 1)
    sy = min(max(int(round(seed_xy[1])), 0), H - 1)
    lab = int(labels[sy, sx])
    if lab == 0:                                            # click missed -> snap to nearest
        ys, xs = np.where(labels > 0)
        if xs.size == 0:
            return None
        d2 = (xs - sx) ** 2 + (ys - sy) ** 2
        j = int(np.argmin(d2))
        if d2[j] > (snap_frac * max(H, W)) ** 2:
            return None
        lab = int(labels[ys[j], xs[j]])
    return labels == lab


def object_features(mask, img):
    """Morphology + GRAYSCALE-RANGE descriptors for one object mask. Extends
    ``smartselect.object_features`` with the spread stats that separate a heterogeneous
    particle (wide range / high std / high entropy) from a flat pad or clean substrate."""
    from . import smartselect
    from scipy import ndimage as ndi

    base = smartselect.object_features(mask, img)
    if not base:
        return {}
    base["aspect"] = float(min(base.get("aspect", 1.0), 20.0))   # clamp degenerate minor->0
    vals = np.asarray(img, float)[np.asarray(mask, bool)]
    if vals.size == 0:
        return base
    p10, p90 = np.percentile(vals, [10, 90])
    h = np.bincount(np.clip(vals, 0, 255).astype(np.intp), minlength=256).astype(float)
    p = h / max(1.0, h.sum()); nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum())              # grey-histogram entropy
    ring = ndi.binary_dilation(np.asarray(mask, bool), iterations=4) & ~np.asarray(mask, bool)
    sub = float(img[ring].mean()) if ring.any() else float(vals.mean())
    base.update(gray_min=float(vals.min()), gray_max=float(vals.max()),
                gray_std=float(vals.std()), gray_range=float(vals.max() - vals.min()),
                gray_iqr=float(p90 - p10), gray_entropy=entropy,
                darker_than_sub=float(vals.mean() < sub))
    return base


# Feature vector used for clustering (order matters -> stable columns).
_FEATCOLS = ["area", "solidity", "circularity", "aspect", "extent", "eccentricity",
             "vertices", "intensity", "contrast", "gray_std", "gray_range", "gray_iqr",
             "gray_entropy", "darker_than_sub"]


def _matrix(records):
    return np.array([[float(r["features"].get(c, 0.0)) for c in _FEATCOLS]
                     for r in records], float)


def cluster_objects(records, k=6, seed=0):
    """Normalise the feature matrix and k-means it (scipy) -> a cluster id per record.
    Robust z-score (median / MAD) so a few huge objects don't dominate. ``k`` is capped
    at the object count. Mutates each record with ``r['cluster']`` and returns the ids."""
    from scipy.cluster.vq import kmeans2
    X = _matrix(records)
    if len(X) == 0:
        return []
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826
    mad[mad < 1e-6] = 1.0
    Z = (X - med) / mad
    Z = np.clip(Z, -6, 6)
    kk = int(min(max(1, k), len(X)))
    np.random.seed(seed)                                    # deterministic init
    _, ids = kmeans2(Z, kk, minit="++", seed=seed)
    for r, c in zip(records, ids):
        r["cluster"] = int(c)
    return ids


def census_image(source, name, *, target_mp=5.0, max_objects=4000, **seg_kw):
    """Detect + describe every object in one map. Returns
    ``(records, img_ds, labels, step)``; each record has native-coord bbox + features.
    Features are computed on a per-object CROP (bbox + margin), never the whole frame, so
    thousands of objects stay cheap. If detection returns more than ``max_objects``, the
    min-area floor is raised until it fits (noise speckle suppression)."""
    from skimage import measure
    from scipy import ndimage as ndi
    img, step = load_downscaled(source, target_mp)
    kw = dict(seg_kw)
    labels = segment_objects(img, **kw)
    n = int(labels.max())
    while n > max_objects:                                  # too much speckle -> coarser
        kw["min_area"] = int(kw.get("min_area", 25) * 1.8) + 5
        labels = segment_objects(img, **kw)
        n = int(labels.max())
    H, W = img.shape
    objs = ndi.find_objects(labels)                         # bbox slice per label
    records = []
    for lab, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        r0 = max(0, sl[0].start - 6); r1 = min(H, sl[0].stop + 6)
        c0 = max(0, sl[1].start - 6); c1 = min(W, sl[1].stop + 6)
        mask = labels[r0:r1, c0:c1] == lab
        feats = object_features(mask, img[r0:r1, c0:c1])
        if not feats:
            continue
        records.append({
            "source": name, "label": lab,
            "bbox_ds": [int(c0), int(r0), int(c1 - c0), int(r1 - r0)],
            "bbox_image": [int(c0 * step), int(r0 * step),
                           int((c1 - c0) * step), int((r1 - r0) * step)],
            "features": feats,
        })
    return records, img, labels, step


def render_overlay(img, labels, records, out_path, *, title=""):
    """Save a PNG: the map with each object outlined + filled by its cluster colour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb = np.stack([img] * 3, -1).astype(np.uint8)
    # per-pixel colour LUT: index 0 = background, 1..P = palette rows (vectorised, no loop)
    idx = np.zeros(int(labels.max()) + 1, np.intp)          # label -> colour index
    for r in records:
        idx[r["label"]] = 1 + (r.get("cluster", 0) % len(_PALETTE))
    color_lut = np.vstack([[0, 0, 0], _PALETTE]).astype(np.uint8)   # (P+1, 3)
    cl_img = idx[labels]                                    # (H, W) colour index per pixel
    colored = color_lut[cl_img]
    over = np.where((cl_img[..., None] > 0), colored, rgb).astype(np.uint8)
    blend = (0.5 * rgb + 0.5 * over).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(blend); ax.set_title(title or "object census"); ax.axis("off")
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def cluster_summary(records):
    """Per-cluster: count + mean of the most telling features (to name the clusters)."""
    out = {}
    for r in records:
        out.setdefault(r.get("cluster", 0), []).append(r["features"])
    rows = {}
    for c, fs in sorted(out.items()):
        m = lambda key: float(np.mean([f.get(key, 0.0) for f in fs]))
        rows[c] = dict(n=len(fs), area=round(m("area")), solidity=round(m("solidity"), 2),
                       circularity=round(m("circularity"), 2), aspect=round(m("aspect"), 2),
                       intensity=round(m("intensity")), gray_range=round(m("gray_range")),
                       gray_entropy=round(m("gray_entropy"), 2),
                       darker=round(m("darker_than_sub"), 2))
    return rows


def propose_names(rows):
    """Auto-suggest a class name per cluster from its feature means (a starting point the
    user renames). Domain terms (from labelling 2026-07-01): a bright flat square is a
    ``pad``; an irregular, heterogeneous, darker object is **``resist_remnant``** (transfer
    residue / contamination to AVOID when routing), not a crystal flake."""
    names = {}
    for c, v in rows.items():
        if v["intensity"] > 200 and v["gray_entropy"] < 0.9 and v["solidity"] > 0.9 \
                and v["aspect"] < 2.0:
            n = "pad"                                       # bright, square, flat
        elif (v["solidity"] < 0.85 and v["gray_entropy"] > 2.3) or v["darker"] > 0.15:
            n = "resist_remnant"                            # irregular/heterogeneous residue
        elif v["intensity"] > 200 and v["gray_range"] > 130:
            n = "pad_with_particles"                        # bright pad + material on/around
        elif v["area"] < 60:
            n = "speck"                                     # tiny
        else:
            n = f"cluster{c}"
        names[c] = n
    return names


def cluster_exemplars(records, n_per=8):
    """Up to ``n_per`` representative record indices per cluster (nearest to the cluster
    mean in normalised feature space) -> {cluster: [idx, ...]}."""
    X = _matrix(records)
    if len(X) == 0:
        return {}
    med = np.median(X, axis=0); mad = np.median(np.abs(X - med), axis=0) * 1.4826
    mad[mad < 1e-6] = 1.0
    Z = np.clip((X - med) / mad, -6, 6)
    out = {}
    for c in sorted({r.get("cluster", 0) for r in records}):
        idx = [i for i, r in enumerate(records) if r.get("cluster", 0) == c]
        if not idx:
            continue
        centre = Z[idx].mean(0)
        idx.sort(key=lambda i: float(np.sum((Z[i] - centre) ** 2)))
        out[c] = idx[:n_per]
    return out


def render_exemplars(records, per_map, out_path, *, n_per=8, names=None, cell=64):
    """Montage: one row per cluster, a strip of representative object crops (from the
    downscaled maps). Lets the user NAME each cluster at a glance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ex = cluster_exemplars(records, n_per)
    names = names or {}
    clusters = sorted(ex)
    fig, axes = plt.subplots(len(clusters), n_per, figsize=(n_per * 1.4, len(clusters) * 1.5),
                             squeeze=False)
    for ri, c in enumerate(clusters):
        for ci in range(n_per):
            ax = axes[ri][ci]; ax.axis("off")
            if ci >= len(ex[c]):
                continue
            r = records[ex[c][ci]]
            img = per_map.get(r["source"], (None, None))[0]
            if img is None:
                continue
            x, y, w, h = r["bbox_ds"]
            crop = np.asarray(img)[y:y + h, x:x + w]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=255)
        lab = names.get(c, f"cluster{c}")
        axes[ri][0].set_ylabel(f"c{c}: {lab}\n(n={sum(1 for r in records if r.get('cluster') == c)})",
                               rotation=0, ha="right", va="center", fontsize=9)
        axes[ri][0].axis("on"); axes[ri][0].set_xticks([]); axes[ri][0].set_yticks([])
    fig.suptitle("cluster exemplars - name each cluster")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def apply_labels(records, names, per_map, dataset_dir, *, per_class_cap=60, margin=6):
    """Save each object's crop + mask + features into ``dataset_dir/<name>/`` (folder-per-
    class, reusing ``smartselect.save_to_dataset``), capped at ``per_class_cap`` per class
    so the pad-heavy classes don't explode. ``names`` maps cluster id -> class name.
    Returns per-class saved counts."""
    from . import smartselect
    from collections import Counter
    saved = Counter()
    for r in records:
        cls = names.get(r.get("cluster", 0), f"cluster{r.get('cluster', 0)}")
        if saved[cls] >= per_class_cap:
            continue
        img, labels = per_map.get(r["source"], (None, None))
        if img is None:
            continue
        mask = labels == r["label"]
        try:
            smartselect.save_to_dataset(img, mask, cls, dataset_dir=dataset_dir,
                                        source_name=r["source"], features=r["features"],
                                        margin=margin, offset=(0, 0))
            saved[cls] += 1
        except Exception:
            continue
    return dict(saved)


def run_census(pairs, out_dir, *, k=6, target_mp=5.0, names=None, dataset_dir=None,
               per_class_cap=60, **seg_kw):
    """``pairs`` = list of ``(name, path)``. Detect objects in each map, pool them, cluster
    jointly (so a class means the same thing across maps), render per-map overlays + a
    cluster-exemplar montage, write a manifest, and (if ``names`` + ``dataset_dir`` given)
    apply the labels to the dataset. Returns ``(all_records, rows, proposed_names)``."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    from . import imsource                       # the reader lives in the engine: no reaching up
    per_map = {}                                 # into the recognize front-end just to read a BMP
    all_records = []
    for name, path in pairs:
        src = imsource.open_source(path)
        recs, img, labels, step = census_image(src, name, target_mp=target_mp, **seg_kw)
        per_map[name] = (img, labels)
        all_records.extend(recs)
    cluster_objects(all_records, k=k)
    rows = cluster_summary(all_records)
    proposed = propose_names(rows)
    use_names = names or proposed
    for name, (img, labels) in per_map.items():
        recs = [r for r in all_records if r["source"] == name]
        render_overlay(img, labels, recs, out / f"census_{name}.png",
                       title=f"{name}: {len(recs)} objects")
    render_exemplars(all_records, per_map, out / "cluster_exemplars.png", names=use_names)
    manifest = {"clusters": {str(c): {**v, "proposed": proposed.get(c)}
                             for c, v in rows.items()},
                "objects": [{k2: r[k2] for k2 in ("source", "bbox_image", "cluster")}
                            | {"features": {c: round(r["features"].get(c, 0.0), 3)
                                            for c in _FEATCOLS}}
                            for r in all_records]}
    (out / "census_manifest.json").write_text(json.dumps(manifest, indent=2))
    if names and dataset_dir:
        manifest["saved"] = apply_labels(all_records, names, per_map, dataset_dir,
                                          per_class_cap=per_class_cap)
        (out / "census_manifest.json").write_text(json.dumps(manifest, indent=2))
    return all_records, rows, proposed
