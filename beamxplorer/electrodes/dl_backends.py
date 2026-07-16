"""Optional deep-learning / prompt-based segmentation backends for AutoDraw.

These are the *alternative* recognizers to the classical triangle fitters
(``triangles_v1`` / ``triangles_v2``). Each backend takes an image crop plus a
click ("prompt") and returns a **boolean flake mask** — an arbitrary shape, not
a triangle — which the shape-agnostic pieces of the pipeline (``recognizer`` +
the router) consume. This handles dense / overlapping / broken / irregular
flakes that the three-line triangle fit merges or mis-fits.

Everything here is **optional and import-guarded**: the head-less core
(``import autodraw``) never imports this module, and this module never imports
its heavy dependencies at module load. ``cv2`` (OpenCV), ``onnxruntime``,
``torch``, ``ultralytics`` and ``segment_anything`` are imported lazily inside
the backend that needs them, so ``pip install -e .`` (numpy/scipy/skimage/pillow
only) keeps working.

Backends
--------
* :class:`GrabCutSegmenter` — a zero-extra-weights click-prompt segmenter built
  on ``cv2.grabCut``. The always-available reference: it turns a click into a
  precise arbitrary-shape mask *today* (no model download), so the mask -> router
  path and the recogniser comparison are runnable on any machine that has
  OpenCV. It is a *classical* prompt segmenter, not a neural net — labelled as
  such everywhere — and is what ``method='dl'`` falls back to when no neural
  backend is configured.
* :class:`OnnxDnnSegmenter` — the OpenCV-DNN backend the user asked for:
  ``cv2.dnn`` running an ONNX **YOLOv8-seg** or **U-Net**. Needs no ``torch`` /
  ``onnxruntime`` (``cv2.dnn`` reads ONNX directly); point it at a model file via
  the ``model_path`` argument or ``$AUTODRAW_DL_MODEL``. The pre/post-processing
  (letterbox, YOLO-seg mask decode, U-Net threshold) is pure numpy and
  unit-tested without a real model; only ``net.forward`` needs the weights.
* :class:`SamSegmenter` / :class:`MobileSamSegmenter` — Segment-Anything /
  MobileSAM click-prompt (needs ``torch`` + ``segment_anything`` and a
  checkpoint via ``$AUTODRAW_SAM_CKPT``).
* :class:`FastSamSegmenter` — Ultralytics FastSAM (needs ``ultralytics`` + a
  ``FastSAM-s.pt``/``.onnx`` via ``$AUTODRAW_FASTSAM_MODEL``).

:func:`resolve_backend` picks the best *available* backend (neural first, the
classical GrabCut reference last) and reports which one ran.

All coordinates are ``[x, y] == [col, row]``, 0-based; masks are ``HxW`` bool in
the coordinate frame of the crop that was passed in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


class BackendUnavailable(RuntimeError):
    """Raised when a segmenter is asked to run but its deps/weights are missing.

    Carries an ASCII, actionable message (the user's console is cp936 — no
    fancy unicode)."""


# --------------------------------------------------------------------- helpers

def _to_bgr_u8(img) -> np.ndarray:
    """Normalise any image (path/PIL/ndarray, gray or colour, float or uint8) to
    an ``HxWx3`` uint8 BGR array — the format OpenCV backends want."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        a = arr.astype(np.float64)
        if a.max() <= 1.0 + 1e-6:
            a = a * 255.0
        arr = np.clip(a, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[2] == 3:
        # Callers pass RGB (PIL/numpy) or already-BGR; grabCut/dnn are colour
        # agnostic for our single-channel flakes, so a channel order swap here is
        # harmless. Keep as-is (treated as BGR).
        return np.ascontiguousarray(arr)
    raise ValueError(f"unsupported image shape {arr.shape}")


def _keep_click_component(mask: np.ndarray, click_xy) -> np.ndarray:
    """Keep only the connected component (8-connectivity) under the click; drop
    the rest. Returns an all-False mask if the click sits on background."""
    from scipy import ndimage as ndi
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask
    lbl, n = ndi.label(mask, structure=np.ones((3, 3), int))
    H, W = mask.shape
    cx = int(round(np.clip(click_xy[0], 0, W - 1)))
    cy = int(round(np.clip(click_xy[1], 0, H - 1)))
    comp = lbl[cy, cx]
    if comp == 0:
        # Snap to the nearest foreground pixel within a small radius.
        dist, inds = ndi.distance_transform_edt(~mask, return_indices=True)
        if dist[cy, cx] > 30:
            return np.zeros_like(mask)
        comp = lbl[int(inds[0][cy, cx]), int(inds[1][cy, cx])]
        if comp == 0:
            return np.zeros_like(mask)
    return lbl == comp


def _clean_mask(mask: np.ndarray, min_area: int = 40) -> np.ndarray:
    """Fill interior holes and drop specks — a single tidy object mask.

    Uses ``scipy.ndimage`` (already a core dep) for the small-object filter so we
    don't depend on the shifting ``skimage.morphology.remove_small_objects``
    signature."""
    from scipy import ndimage as ndi
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask
    mask = ndi.binary_fill_holes(mask)
    if min_area > 0:
        lbl, n = ndi.label(mask, structure=np.ones((3, 3), int))
        if n:
            sizes = np.bincount(lbl.ravel())
            keep = np.flatnonzero(sizes >= int(min_area))
            keep = keep[keep != 0]
            mask = np.isin(lbl, keep)
    return mask


# ============================================================ base + registry

@dataclass
class Segmenter:
    """Base prompt-segmenter. Subclasses set :attr:`name` and implement
    :meth:`_segment`. Never imports heavy deps at construction."""

    name: str = "base"

    # deps a subclass declares it needs, for a helpful unavailable() message
    requires: Tuple[str, ...] = ()

    def available(self) -> bool:  # pragma: no cover - overridden
        return False

    def why_unavailable(self) -> str:
        missing = [m for m in self.requires if not _module_installed(m)]
        if missing:
            return (f"{self.name}: missing {', '.join(missing)} "
                    f"(pip install autodraw-electrodes[dl] and/or provide weights)")
        return f"{self.name}: backend not configured (no model/weights)"

    def segment(self, img, click_xy) -> np.ndarray:
        """Prompt segmentation: return an ``HxW`` bool mask of the flake under
        ``click_xy``. Raises :class:`BackendUnavailable` if not runnable."""
        if not self.available():
            raise BackendUnavailable(self.why_unavailable())
        mask = self._segment(_to_bgr_u8(img), click_xy)
        mask = _keep_click_component(_clean_mask(mask), click_xy)
        return mask

    # subclasses implement this on a guaranteed HxWx3 uint8 BGR image
    def _segment(self, bgr: np.ndarray, click_xy) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def _module_installed(mod: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


# ------------------------------------------------------------- GrabCut (cv2)

class GrabCutSegmenter(Segmenter):
    """Click-prompt segmentation via ``cv2.grabCut`` — the always-available
    *classical* reference backend (no neural weights).

    Seeds a small sure-foreground disk at the click and a sure-background border,
    marks the very bright chip grid as background, then runs GrabCut's
    graph-cut energy minimisation. Produces a precise arbitrary-shape mask from a
    single click — the same *interaction* SAM offers — so the mask->router
    pipeline and the recogniser comparison run on any OpenCV install today.
    """

    def __init__(self, iters: int = 5, fg_radius: int = 10,
                 grid_thresh: int = 210):
        self.name = "grabcut"
        self.requires = ("cv2",)
        self.iters = int(iters)
        self.fg_radius = int(fg_radius)
        self.grid_thresh = int(grid_thresh)

    def available(self) -> bool:
        return _module_installed("cv2")

    def _segment(self, bgr: np.ndarray, click_xy) -> np.ndarray:
        import cv2
        H, W = bgr.shape[:2]
        cx = int(round(np.clip(click_xy[0], 0, W - 1)))
        cy = int(round(np.clip(click_xy[1], 0, H - 1)))

        gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
        # A generous probable-foreground box around the click.
        box = max(24, min(H, W) // 4)
        x0 = max(0, cx - box); x1 = min(W, cx + box + 1)
        y0 = max(0, cy - box); y1 = min(H, cy + box + 1)
        gc[y0:y1, x0:x1] = cv2.GC_PR_FGD

        # Sure foreground: a disk at the click.
        yy, xx = np.ogrid[:H, :W]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= self.fg_radius ** 2
        gc[disk] = cv2.GC_FGD

        # Sure background: the crop border ring + the bright litho grid.
        b = 2
        gc[:b, :] = cv2.GC_BGD; gc[-b:, :] = cv2.GC_BGD
        gc[:, :b] = cv2.GC_BGD; gc[:, -b:] = cv2.GC_BGD
        gray = bgr[..., 0] if bgr.ndim == 3 else bgr
        bright = gray >= self.grid_thresh
        bright[disk] = False                       # never override the click
        gc[bright] = cv2.GC_BGD

        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(bgr), gc, None, bgd, fgd,
                        self.iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return np.zeros((H, W), bool)
        return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)


# ------------------------------------------------------- OpenCV-DNN (ONNX)

def letterbox(img: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize ``img`` into a ``size x size`` square keeping aspect ratio, padding
    the remainder with 114 (YOLO convention). Returns ``(padded, scale, (padx,
    pady))`` so a detection at ``(x,y)`` in the letterboxed frame maps back to the
    original via ``((x - padx)/scale, (y - pady)/scale)``. Pure numpy — no cv2
    needed for the geometry (used by tests)."""
    arr = np.asarray(img)
    H, W = arr.shape[:2]
    scale = float(size) / max(H, W)
    nh, nw = int(round(H * scale)), int(round(W * scale))
    try:
        import cv2
        resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    except Exception:
        # numpy nearest fallback (keeps the geometry testable without cv2)
        ys = (np.linspace(0, H - 1, nh)).astype(int)
        xs = (np.linspace(0, W - 1, nw)).astype(int)
        resized = arr[ys][:, xs]
    if resized.ndim == 2:
        resized = resized[:, :, None]
    padx = (size - nw) // 2
    pady = (size - nh) // 2
    out = np.full((size, size, resized.shape[2]), 114, np.uint8)
    out[pady:pady + nh, padx:padx + nw] = resized
    return out, scale, (padx, pady)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> List[int]:
    """Greedy non-max suppression. ``boxes`` = Nx4 [x1,y1,x2,y2]. Pure numpy."""
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0]); keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def yoloseg_decode(pred: np.ndarray, proto: np.ndarray, size: int,
                   scale: float, pad: Tuple[int, int], orig_hw: Tuple[int, int],
                   *, conf_thr: float = 0.25, iou_thr: float = 0.5,
                   nm: int = 32) -> List[np.ndarray]:
    """Decode raw YOLOv8-seg outputs into full-resolution instance masks.

    ``pred``  : ``(no, 4+nc+nm)`` transposed detections (xywh + class scores +
                mask coeffs) — pass one image's predictions (the ``[1, C, no]``
                head, already ``.T`` to ``(no, C)``).
    ``proto`` : ``(nm, mh, mw)`` prototype masks.
    Returns a list of ``HxW`` bool masks in ORIGINAL-image coordinates, ordered by
    descending confidence. Pure numpy (used both live and by the unit tests)."""
    pred = np.asarray(pred, np.float32)
    proto = np.asarray(proto, np.float32)
    if pred.ndim != 2 or proto.ndim != 3:
        return []
    nm = int(nm)
    nc = pred.shape[1] - 4 - nm
    if nc <= 0:
        return []
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:4 + nc]
    coeffs = pred[:, 4 + nc:4 + nc + nm]
    conf = cls_scores.max(axis=1)
    keep0 = conf >= conf_thr
    if not keep0.any():
        return []
    boxes_xywh = boxes_xywh[keep0]; conf = conf[keep0]; coeffs = coeffs[keep0]
    # xywh (letterbox px) -> xyxy
    cxb, cyb, wb, hb = boxes_xywh.T
    xyxy = np.stack([cxb - wb / 2, cyb - hb / 2, cxb + wb / 2, cyb + hb / 2], axis=1)
    keep = _nms(xyxy, conf, iou_thr)
    if not keep:
        return []
    xyxy = xyxy[keep]; coeffs = coeffs[keep]

    nmc, mh, mw = proto.shape
    proto_flat = proto.reshape(nmc, mh * mw)
    masks_lb = _sigmoid(coeffs @ proto_flat).reshape(-1, mh, mw)  # (k, mh, mw)

    H0, W0 = orig_hw
    padx, pady = pad
    out = []
    for m, bb in zip(masks_lb, xyxy):
        # proto grid -> letterbox size -> unpad -> original size
        big = _resize_bool_grid(m, size, size)
        crop = big[pady:size - pady if pady else size,
                   padx:size - padx if padx else size]
        full = _resize_prob(crop, H0, W0) > 0.5
        # confine to the detection box (YOLO convention)
        bx1, by1, bx2, by2 = bb
        bx1 = int(np.clip((bx1 - padx) / scale, 0, W0)); bx2 = int(np.clip((bx2 - padx) / scale, 0, W0))
        by1 = int(np.clip((by1 - pady) / scale, 0, H0)); by2 = int(np.clip((by2 - pady) / scale, 0, H0))
        box_mask = np.zeros((H0, W0), bool)
        box_mask[by1:by2, bx1:bx2] = True
        out.append(full & box_mask)
    return out


def _resize_prob(a: np.ndarray, H: int, W: int) -> np.ndarray:
    """Bilinear-ish resize of a float map to (H, W). cv2 if present, else numpy
    nearest (fine for masks)."""
    a = np.asarray(a, np.float32)
    if a.shape == (H, W):
        return a
    try:
        import cv2
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    except Exception:
        ys = np.clip((np.linspace(0, a.shape[0] - 1, H)).astype(int), 0, a.shape[0] - 1)
        xs = np.clip((np.linspace(0, a.shape[1] - 1, W)).astype(int), 0, a.shape[1] - 1)
        return a[ys][:, xs]


def _resize_bool_grid(a: np.ndarray, H: int, W: int) -> np.ndarray:
    return _resize_prob(a, H, W)


class OnnxDnnSegmenter(Segmenter):
    """OpenCV-DNN (``cv2.dnn``) ONNX segmenter — YOLOv8-seg or U-Net.

    ``cv2.dnn`` reads ONNX directly (no ``onnxruntime``/``torch`` needed). Give a
    model file via ``model_path`` or ``$AUTODRAW_DL_MODEL``; ``task`` is
    ``'yoloseg'`` or ``'unet'`` (or ``$AUTODRAW_DL_TASK``). For a prompt, the
    instance/region whose mask contains the click is returned.
    """

    def __init__(self, model_path: Optional[str] = None, *, task: Optional[str] = None,
                 input_size: int = 640, conf_thr: float = 0.25, iou_thr: float = 0.5):
        self.name = "onnx"
        self.requires = ("cv2",)
        self.model_path = model_path or os.environ.get("AUTODRAW_DL_MODEL")
        self.task = (task or os.environ.get("AUTODRAW_DL_TASK") or "yoloseg").lower()
        self.input_size = int(os.environ.get("AUTODRAW_DL_SIZE", input_size))
        self.conf_thr = float(conf_thr)
        self.iou_thr = float(iou_thr)
        self._net = None

    def available(self) -> bool:
        return (_module_installed("cv2") and self.model_path is not None
                and os.path.isfile(self.model_path))

    def _load(self):
        if self._net is None:
            import cv2
            self._net = cv2.dnn.readNetFromONNX(self.model_path)
        return self._net

    def _segment(self, bgr: np.ndarray, click_xy) -> np.ndarray:
        import cv2
        net = self._load()
        H0, W0 = bgr.shape[:2]
        lb, scale, pad = letterbox(bgr, self.input_size)
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        net.setInput(blob)
        if self.task == "unet":
            out = net.forward()
            return self._unet_mask(out, H0, W0, scale, pad)
        # yoloseg: two outputs (detections, protos)
        names = net.getUnconnectedOutLayersNames()
        outs = net.forward(names)
        pred, proto = self._pick_yolo_outputs(outs)
        masks = yoloseg_decode(pred, proto, self.input_size, scale, pad, (H0, W0),
                               conf_thr=self.conf_thr, iou_thr=self.iou_thr)
        return _pick_mask_at_click(masks, click_xy, (H0, W0))

    @staticmethod
    def _pick_yolo_outputs(outs):
        """From cv2.dnn's output list, identify the detection head vs the mask
        prototypes by rank/shape, and return ``(pred (no, C), proto (nm, mh, mw))``."""
        outs = [np.asarray(o, np.float32) for o in outs]
        det = None; proto = None
        for o in outs:
            o = o[0] if o.ndim == 4 and o.shape[0] == 1 else o
            if o.ndim == 3 and det is None and min(o.shape) > 32:
                # detection head (1, C, no) -> squeeze already done; want (no, C)
                a = o[0] if o.shape[0] == 1 else o
                if a.ndim == 2:
                    det = a.T if a.shape[0] < a.shape[1] else a
            if o.ndim == 3 and o.shape[0] in (32,) :
                proto = o
        # fallbacks
        if det is None:
            two = [o for o in outs]
            two.sort(key=lambda a: a.ndim)
            a = np.squeeze(two[0])
            det = a.T if (a.ndim == 2 and a.shape[0] < a.shape[1]) else a
        if proto is None:
            for o in outs:
                s = np.squeeze(o)
                if s.ndim == 3:
                    proto = s
        return det, proto

    def _unet_mask(self, out, H0, W0, scale, pad):
        out = np.asarray(out, np.float32)
        out = out[0] if out.ndim == 4 else out          # (C, h, w) or (h, w)
        if out.ndim == 3:
            prob = _sigmoid(out[0]) if out.shape[0] == 1 else _softmax_fg(out)
        else:
            prob = _sigmoid(out)
        size = self.input_size
        big = _resize_prob(prob, size, size)
        padx, pady = pad
        crop = big[pady:size - pady if pady else size,
                   padx:size - padx if padx else size]
        return _resize_prob(crop, H0, W0) > 0.5


def _softmax_fg(logits: np.ndarray) -> np.ndarray:
    """Foreground prob = 1 - background prob for a multi-class U-Net (class 0 = bg)."""
    z = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=0, keepdims=True)
    return 1.0 - p[0]


def _pick_mask_at_click(masks: List[np.ndarray], click_xy, hw) -> np.ndarray:
    """Choose the instance mask that contains the click; else the nearest one."""
    H, W = hw
    if not masks:
        return np.zeros((H, W), bool)
    cx = int(round(np.clip(click_xy[0], 0, W - 1)))
    cy = int(round(np.clip(click_xy[1], 0, H - 1)))
    hits = [m for m in masks if m.shape == (H, W) and m[cy, cx]]
    if hits:
        return max(hits, key=lambda m: int(m.sum()))   # smallest-enclosing would over-fragment
    # nearest by centroid distance
    best = None; bestd = np.inf
    for m in masks:
        if m.shape != (H, W) or not m.any():
            continue
        ys, xs = np.nonzero(m)
        d = (xs.mean() - cx) ** 2 + (ys.mean() - cy) ** 2
        if d < bestd:
            bestd, best = d, m
    return best if best is not None else np.zeros((H, W), bool)


# ------------------------------------------------- Segment-Anything family

class SamSegmenter(Segmenter):
    """Segment-Anything / MobileSAM click-prompt segmenter.

    Needs ``torch`` + ``segment_anything`` and a checkpoint. Configure with
    ``$AUTODRAW_SAM_CKPT`` (path) and ``$AUTODRAW_SAM_TYPE`` (``vit_h`` / ``vit_l``
    / ``vit_b`` / ``vit_t`` for MobileSAM). Not runnable without torch — kept
    import-guarded so it drops in when the deps are installed."""

    def __init__(self, ckpt: Optional[str] = None, model_type: Optional[str] = None):
        self.name = "sam"
        self.requires = ("torch", "segment_anything")
        self.ckpt = ckpt or os.environ.get("AUTODRAW_SAM_CKPT")
        self.model_type = model_type or os.environ.get("AUTODRAW_SAM_TYPE", "vit_b")
        self._predictor = None

    def available(self) -> bool:
        return (all(_module_installed(m) for m in self.requires)
                and self.ckpt is not None and os.path.isfile(self.ckpt))

    def _load(self):
        if self._predictor is None:
            import torch  # noqa: F401
            from segment_anything import sam_model_registry, SamPredictor
            sam = sam_model_registry[self.model_type](checkpoint=self.ckpt)
            self._predictor = SamPredictor(sam)
        return self._predictor

    def _segment(self, bgr: np.ndarray, click_xy) -> np.ndarray:
        pred = self._load()
        rgb = bgr[..., ::-1] if bgr.ndim == 3 else np.repeat(bgr[..., None], 3, 2)
        pred.set_image(np.ascontiguousarray(rgb))
        pts = np.array([[float(click_xy[0]), float(click_xy[1])]], np.float32)
        lbls = np.array([1], np.int32)
        masks, scores, _ = pred.predict(point_coords=pts, point_labels=lbls,
                                         multimask_output=True)
        return np.asarray(masks[int(np.argmax(scores))], bool)


class MobileSamSegmenter(SamSegmenter):
    """MobileSAM: same API as SAM with the lightweight ``vit_t`` image encoder.
    Configure ``$AUTODRAW_SAM_CKPT`` to the MobileSAM checkpoint."""

    def __init__(self, ckpt: Optional[str] = None):
        super().__init__(ckpt=ckpt or os.environ.get("AUTODRAW_SAM_CKPT"),
                         model_type=os.environ.get("AUTODRAW_SAM_TYPE", "vit_t"))
        self.name = "mobilesam"


class FastSamSegmenter(Segmenter):
    """Ultralytics FastSAM click-prompt segmenter.

    Needs ``ultralytics`` and a ``FastSAM-s.pt`` / ``.onnx`` via
    ``$AUTODRAW_FASTSAM_MODEL``. Runs "everything", then the point prompt selects
    the mask under the click."""

    def __init__(self, model_path: Optional[str] = None, input_size: int = 1024):
        self.name = "fastsam"
        self.requires = ("ultralytics",)
        self.model_path = model_path or os.environ.get("AUTODRAW_FASTSAM_MODEL")
        self.input_size = int(input_size)
        self._model = None

    def available(self) -> bool:
        return (_module_installed("ultralytics") and self.model_path is not None
                and os.path.isfile(self.model_path))

    def _load(self):
        if self._model is None:
            from ultralytics import FastSAM
            self._model = FastSAM(self.model_path)
        return self._model

    def _segment(self, bgr: np.ndarray, click_xy) -> np.ndarray:
        from ultralytics.models.fastsam import FastSAMPrompt
        model = self._load()
        rgb = np.ascontiguousarray(bgr[..., ::-1]) if bgr.ndim == 3 else bgr
        results = model(rgb, retina_masks=True, imgsz=self.input_size,
                        conf=0.4, iou=0.9, verbose=False)
        prompt = FastSAMPrompt(rgb, results, device="cpu")
        ann = prompt.point_prompt(points=[[int(click_xy[0]), int(click_xy[1])]],
                                  pointlabel=[1])
        masks = _fastsam_masks(ann)
        return _pick_mask_at_click(masks, click_xy, bgr.shape[:2])


def _fastsam_masks(ann) -> List[np.ndarray]:
    out = []
    try:
        for a in ann:
            m = getattr(a, "masks", None)
            if m is None:
                continue
            data = m.data.cpu().numpy() if hasattr(m.data, "cpu") else np.asarray(m.data)
            for mm in data:
                out.append(np.asarray(mm, bool))
    except Exception:
        pass
    return out


# ------------------------------------------------------------- resolution

# Preference order: neural first, the classical GrabCut reference last.
_ORDER = ["onnx", "sam", "mobilesam", "fastsam", "grabcut"]

_FACTORIES = {
    "grabcut": GrabCutSegmenter,
    "onnx": OnnxDnnSegmenter,
    "sam": SamSegmenter,
    "mobilesam": MobileSamSegmenter,
    "fastsam": FastSamSegmenter,
}


def make_backend(name: str, **kw) -> Segmenter:
    """Construct a backend by name (does not check availability)."""
    name = name.lower()
    if name not in _FACTORIES:
        raise ValueError(f"unknown DL backend '{name}' (choose from {list(_FACTORIES)})")
    return _FACTORIES[name](**kw)


@dataclass
class BackendChoice:
    backend: Optional[Segmenter]
    name: str
    available: bool
    tried: List[Tuple[str, str]] = field(default_factory=list)  # (name, why-not)


def resolve_backend(name: Optional[str] = None, *, allow_classical: bool = True,
                    **kw) -> BackendChoice:
    """Pick the best *available* segmenter.

    * ``name`` (or ``$AUTODRAW_DL_BACKEND``) forces a specific backend — returned
      even if unavailable, so the caller can surface a clear error.
    * Otherwise try neural backends first (``onnx`` -> SAM family -> ``fastsam``)
      and fall back to the classical ``grabcut`` reference (unless
      ``allow_classical=False``).

    Returns a :class:`BackendChoice` naming what was picked and why the others
    were skipped."""
    forced = name or os.environ.get("AUTODRAW_DL_BACKEND")
    if forced:
        b = make_backend(forced, **kw)
        return BackendChoice(b, b.name, b.available(),
                             tried=[(b.name, "" if b.available() else b.why_unavailable())])
    tried = []
    for nm in _ORDER:
        if nm == "grabcut" and not allow_classical:
            continue
        try:
            b = make_backend(nm, **kw)
        except Exception as e:                          # pragma: no cover
            tried.append((nm, str(e))); continue
        if b.available():
            return BackendChoice(b, b.name, True, tried=tried + [(nm, "")])
        tried.append((nm, b.why_unavailable()))
    return BackendChoice(None, "none", False, tried=tried)


def available_backends(**kw) -> List[str]:
    """Names of the currently-runnable backends (for status/UI)."""
    out = []
    for nm in _ORDER:
        try:
            if make_backend(nm, **kw).available():
                out.append(nm)
        except Exception:
            pass
    return out
