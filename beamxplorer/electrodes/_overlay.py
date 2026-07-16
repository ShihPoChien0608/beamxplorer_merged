"""Headless overlay rendering (no figure required).

Ports the ``drawLineBW`` / ``drawLineRGB`` Bresenham helpers and the
annotated-PNG output of ``detectMaterialTriangles.m`` /
``v2_detectMaterialTriangles.m`` (red edges + red vertex squares on a copy of
the grayscale frame).
"""

from __future__ import annotations

import numpy as np


def draw_line_rgb(img, p1, p2, colour=(255, 0, 0)):
    """Bresenham line on an ``HxWx3`` uint8 array (in place). ``p`` = [x, y]."""
    rows, cols = img.shape[:2]
    x0, y0 = int(round(p1[0])), int(round(p1[1]))
    x1, y1 = int(round(p2[0])), int(round(p2[1]))
    dx = abs(x1 - x0); dy = abs(y1 - y0)
    sx = np.sign(x1 - x0); sy = np.sign(y1 - y0)
    if sx == 0 and sy == 0:
        return img
    err = dx - dy
    while True:
        if 0 <= x0 < cols and 0 <= y0 < rows:
            img[y0, x0, :] = colour
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy; x0 += sx
        if e2 < dx:
            err += dx; y0 += sy
    return img


def render_triangles_overlay(img_u8, vertices_list, colour=(255, 0, 0)):
    """Return an RGB uint8 overlay: triangle edges + vertex markers.

    ``img_u8`` is the ``HxW`` grayscale frame; ``vertices_list`` is a sequence
    of ``3x2`` ``[x, y]`` vertex arrays.
    """
    img_u8 = np.asarray(img_u8)
    rgb = np.repeat(img_u8[:, :, None], 3, axis=2).astype(np.uint8)
    nr, nc = rgb.shape[:2]
    for v in vertices_list:
        v = np.round(np.asarray(v, float)).astype(int)
        for e in range(3):
            draw_line_rgb(rgb, v[e], v[(e + 1) % 3], colour)
        for k in range(3):
            cx, cy = v[k, 0], v[k, 1]
            r1 = max(0, cy - 3); r2 = min(nr, cy + 4)
            c1 = max(0, cx - 3); c2 = min(nc, cx + 4)
            rgb[r1:r2, c1:c2, 0] = colour[0]
            rgb[r1:r2, c1:c2, 1] = colour[1]
            rgb[r1:r2, c1:c2, 2] = colour[2]
    return rgb


def save_rgb(rgb, path):
    from PIL import Image
    Image.fromarray(np.asarray(rgb, np.uint8)).save(str(path))
    return str(path)
