"""Feature-based flake CLASSIFIER trained on the labelled crop dataset
(``samples/data base/label_dataset/<class>/*.json``). Pure numpy -- a diagonal-Gaussian
(naive-Bayes) model over the ``census.object_features`` vector -- so it ships with the head-less
core (no scikit-learn). This is the "train a real classifier" swap the label_dataset README points
at: it replaces the hand-tuned ``smartselect.classify_object`` thresholds with a model FIT on the
1059 reviewed crops.

Used by ``recognize.autogen``'s ``--include-class`` target gate: classify each detected flake and
keep only ``crystalline_flake`` (+ any opted-in classes). Feature order mirrors ``census._FEATCOLS``
so a saved model and a fresh ``census.object_features`` dict always align.

    python flake_classifier.py            # train on the dataset, print CV accuracy, save the model
    python flake_classifier.py --report   # + per-class recall + confusion
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASET = HERE / "samples" / "data base" / "label_dataset"
MODEL_PATH = HERE / "flake_classifier.json"

# The census.object_features keys, FIXED order = the model input vector (mirrors census._FEATCOLS).
FEATURE_KEYS = ["area", "solidity", "circularity", "aspect", "extent", "eccentricity",
                "vertices", "intensity", "contrast", "gray_std", "gray_range", "gray_iqr",
                "gray_entropy", "darker_than_sub"]


def _vec(feats, keys=FEATURE_KEYS):
    return np.array([float(feats.get(k, 0.0)) for k in keys], float)


def load_dataset(root=DATASET):
    """Read every ``<class>/<crop>.json`` -> (X feature matrix, y class labels). Skips ``_*`` files
    (tags / logs) and mask/crop PNGs; the class is the JSON's ``class`` (or its folder name)."""
    X, y = [], []
    for jf in sorted(Path(root).glob("*/*.json")):
        if jf.name.startswith("_"):
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:                               # noqa: BLE001 - skip an unreadable crop
            continue
        feats = d.get("features")
        if not feats:
            continue
        X.append(_vec(feats))
        y.append(str(d.get("class") or jf.parent.name))
    return np.asarray(X, float), np.asarray(y)


def train(X, y):
    """Fit a diagonal-Gaussian naive-Bayes model in STANDARDISED feature space. Returns a JSON-able
    dict: the feature keys, the standardisation (mean/std), and per-class (mean, var, log-prior)."""
    X = np.asarray(X, float)
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    y = np.asarray(y)
    model = {"features": list(FEATURE_KEYS), "mean": mu.tolist(), "std": sd.tolist(), "classes": {}}
    n = len(y)
    for c in sorted(set(y.tolist())):
        Zc = Z[y == c]
        var = Zc.var(0) + 1e-3                          # floor: constant / single-sample features
        model["classes"][c] = {"mean": Zc.mean(0).tolist(), "var": var.tolist(),
                               "log_prior": float(np.log(max(1, len(Zc)) / n)), "n": int(len(Zc))}
    return model


def _score_z(model, z):
    """Per-class diagonal-Gaussian log-likelihood for one STANDARDISED vector ``z``."""
    out = {}
    for c, p in model["classes"].items():
        m = np.asarray(p["mean"]); v = np.asarray(p["var"])
        out[c] = float(-0.5 * np.sum(np.log(2 * np.pi * v) + (z - m) ** 2 / v) + p["log_prior"])
    return out


def classify(feats, model=None):
    """Classify a ``census.object_features`` dict -> ``(label, scores)``. Loads (or trains) the
    saved model when none is given."""
    model = model or get_model()
    mu = np.asarray(model["mean"]); sd = np.asarray(model["std"])
    z = (_vec(feats, model["features"]) - mu) / np.where(sd == 0, 1.0, sd)
    scores = _score_z(model, z)
    return (max(scores, key=scores.get) if scores else "other"), scores


_PAD = 8                                                # capture the surround ring (dilation<=6)


def _classify_object(m, sub, model):
    """Features + classify for a boolean mask ``m`` over the local crop ``sub``."""
    from . import census

    if not m.any():
        return "other", {}
    feats = census.object_features(m, sub)
    return classify(feats, model) if feats else ("other", {})


def classify_triangle(img, verts, model=None):
    """Rasterise a DETECTED triangle (``verts`` = 3x2 [col,row]) on its local bbox, compute
    ``census.object_features``, and classify. This is the autogen ``--include-class`` gate's
    entry point. Returns ``(label, scores)``."""
    from skimage.draw import polygon as _poly

    img = np.asarray(img, float)
    v = np.asarray(verts, float)
    x0 = max(0, int(v[:, 0].min()) - _PAD); x1 = min(img.shape[1], int(v[:, 0].max()) + _PAD + 1)
    y0 = max(0, int(v[:, 1].min()) - _PAD); y1 = min(img.shape[0], int(v[:, 1].max()) + _PAD + 1)
    if x1 <= x0 or y1 <= y0:
        return "other", {}
    sub = img[y0:y1, x0:x1]
    rr, cc = _poly(v[:, 1] - y0, v[:, 0] - x0, shape=sub.shape)
    m = np.zeros(sub.shape, bool); m[rr, cc] = True
    return _classify_object(m, sub, model)


def classify_mask(img, mask, offset=(0, 0), model=None):
    """:func:`classify_triangle` for an object given by its MASK instead of a fitted triangle.

    ``mask`` is a bbox-local boolean crop and ``offset`` is ``(x, y) == (col, row)`` of its
    ``(0,0)`` in ``img``, i.e. exactly what a v2 ``Candidate`` carries. Used by :mod:`scan` for
    NON-triangular targets, where rasterising the triangle proxy would hand the classifier a
    region the object does not actually cover. It is also the closer match to how the model was
    trained -- ``census`` builds its labelled crops from real object masks, not from triangles.
    Returns ``(label, scores)``.
    """
    img = np.asarray(img, float)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return "other", {}
    ox = int(round(float(offset[0]))); oy = int(round(float(offset[1])))
    rr, cc = np.nonzero(mask)
    rr = rr + oy; cc = cc + ox                          # -> image coords
    y0 = max(0, int(rr.min()) - _PAD); y1 = min(img.shape[0], int(rr.max()) + _PAD + 1)
    x0 = max(0, int(cc.min()) - _PAD); x1 = min(img.shape[1], int(cc.max()) + _PAD + 1)
    if x1 <= x0 or y1 <= y0:
        return "other", {}
    sub = img[y0:y1, x0:x1]
    yy = rr - y0; xx = cc - x0
    keep = (yy >= 0) & (yy < sub.shape[0]) & (xx >= 0) & (xx < sub.shape[1])
    m = np.zeros(sub.shape, bool); m[yy[keep], xx[keep]] = True
    return _classify_object(m, sub, model)


def save_model(model, path=MODEL_PATH):
    Path(path).write_text(json.dumps(model, indent=1), encoding="utf-8")


def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


_CACHE = {}


def get_model(path=MODEL_PATH):
    """Cached model accessor: load the saved JSON; if missing, TRAIN from the dataset and save it
    (so ``--include-class`` works out of the box on a fresh checkout). Cached per process."""
    key = str(path)
    if key not in _CACHE:
        try:
            _CACHE[key] = load_model(path)
        except Exception:                               # noqa: BLE001 - not trained yet
            X, y = load_dataset()
            model = train(X, y)
            try:
                save_model(model, path)
            except Exception:                           # noqa: BLE001 - read-only fs is fine
                pass
            _CACHE[key] = model
    return _CACHE[key]


def cross_val(X, y, k=5, seed=0):
    """Stratified k-fold CV -> (overall accuracy, per-class recall, predictions). An HONEST number
    (the model never sees its own test fold), unlike train-set accuracy."""
    X = np.asarray(X, float); y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for c in sorted(set(y.tolist())):                   # stratify: spread each class across folds
        idx = np.where(y == c)[0]; rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    pred = np.empty(len(y), object)
    for f in range(k):
        tr, te = fold != f, fold == f
        if not te.any() or not tr.any():
            continue
        m = train(X[tr], y[tr])
        mu = np.asarray(m["mean"]); sd = np.asarray(m["std"])
        for i in np.where(te)[0]:
            z = (X[i] - mu) / np.where(sd == 0, 1.0, sd)
            s = _score_z(m, z); pred[i] = max(s, key=s.get) if s else "other"
    acc = float(np.mean([pred[i] == y[i] for i in range(len(y))]))
    per = {}
    for c in sorted(set(y.tolist())):
        mask = y == c
        per[c] = float(np.mean([pred[i] == c for i in np.where(mask)[0]])) if mask.any() else 0.0
    return acc, per, pred


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    X, y = load_dataset()
    if len(X) == 0:
        print("no crops found under", DATASET); return 1
    classes = sorted(set(y.tolist()))
    print("dataset: %d crops, %d classes: %s" % (len(X), len(classes), ", ".join(classes)))
    acc, per, pred = cross_val(X, y, k=5)
    print("5-fold CV accuracy: %.1f%%" % (100 * acc))
    for c in classes:
        n = int((y == c).sum())
        print("  %-18s recall %5.1f%%  (n=%d)" % (c, 100 * per[c], n))
    model = train(X, y)                                 # final model on ALL data
    save_model(model)
    print("saved model -> %s (%d features)" % (MODEL_PATH.name, len(model["features"])))
    if "--report" in argv:
        labels = classes
        idx = {c: i for i, c in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), int)
        for t, p in zip(y, pred):
            if p in idx:
                cm[idx[t], idx[p]] += 1
        print("\nconfusion (rows=true, cols=pred):")
        print("        " + " ".join("%5s" % c[:5] for c in labels))
        for i, c in enumerate(labels):
            print("%-8s" % c[:8] + " ".join("%5d" % v for v in cm[i]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
