"""Contact-pad detection — port of ``detectContactPads.m``.

Locates large, bright, rectangular contact pads in a microscopy image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _imageops as io


@dataclass
class Pad:
    """A detected contact pad.

    Attributes
    ----------
    center : (x, y) centroid
    bbox   : [x, y, w, h] axis-aligned bounding box
    area   : pixel count
    corners: 4x2 bbox corners (clockwise from top-left)
    """
    center: np.ndarray
    bbox: np.ndarray
    area: float
    corners: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))


def detect_contact_pads(img_d, bright_thresh: float = 0.70,
                        min_area_frac: float = 0.004):
    """Return a list of :class:`Pad`.

    Parameters mirror ``detectContactPads(img_d, brightThresh, minAreaFrac)``:
    bright pixels are filled, opened with a disk(3), and connected components
    that are large enough (``min_area_frac`` of the image) and solid enough
    (solidity ≥ 0.80) are kept.
    """
    img_d = np.asarray(img_d, float)
    rows, cols = img_d.shape
    min_area = min_area_frac * rows * cols

    bright = img_d > bright_thresh
    bright = io.fill_holes(bright)
    bright = io.binary_open_disk(bright, 3)

    pads = []
    for p in io.regionprops8(bright):
        if p.area < min_area:
            continue
        if p.solidity < 0.80:
            continue
        min_row, min_col, max_row, max_col = p.bbox
        w = max_col - min_col
        h = max_row - min_row
        cen_row, cen_col = p.centroid
        bbox = np.array([min_col, min_row, w, h], float)
        corners = np.array([
            [min_col,     min_row],
            [min_col + w, min_row],
            [min_col + w, min_row + h],
            [min_col,     min_row + h],
        ], float)
        pads.append(Pad(center=np.array([cen_col, cen_row], float),
                        bbox=bbox, area=float(p.area), corners=corners))
    return pads
