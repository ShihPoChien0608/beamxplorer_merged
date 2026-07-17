"""Low-memory REGION SOURCES: read sub-regions of a huge image without decoding it.

The GUI never hands the whole image to matplotlib (AGG can't render arrays wider than 2**23 px
and a full 129 MP frame wastes memory); instead it reads only the visible region per zoom level.
:func:`scan.find_targets` does the same thing tile by tile. These "sources" expose a uniform
``region(x0, x1, y0, y1, step)`` over different backends. For a raw BMP the memmap source reads
sub-regions straight off disk (the OS pages in just the touched rows), so a crop costs ~its own
size in RAM no matter how big the file is -- the memory-bounded, no-resolution-loss path the
research recommends for flat BMPs (pyvips/OpenSlide/large_image need a tiled pyramid first;
Pillow's crop is eager). Anything the memmap can't map falls back to a full decode.

This lives in the ENGINE, not in ``recognize.py``, because the engine reads images too (``scan``,
``census``) and the engine must not import the root front-end. ``recognize`` re-exports the old
private names (``_ArraySource``, ``_BmpMemmapSource``, ``open_source``) and ``generate`` re-exports
``_ArraySource``, so every existing caller keeps working -- and ``recognize._ArraySource is
generate._ArraySource`` is now True, where they used to be two byte-identical copies.

The protocol a source must satisfy (duck-typed -- the SDK wraps a camera frame in
:class:`ArraySource`):

    ``shape``  -> ``(rows, cols)``
    ``region(x0, x1, y0, y1, step=1)`` -> uint8 ``[y0:y1:step, x0:x1:step]``
    ``full()`` -> the whole image as uint8
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class ArraySource:
    """Region reader backed by an in-memory 2-D uint8 array (for the stray-material bridge
    check; the SDK wraps the camera frame in this)."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)
        self.shape = self.arr.shape[:2]

    def region(self, x0, x1, y0, y1, step=1):
        return self.arr[y0:y1:step, x0:x1:step]

    def full(self):
        return self.arr


class BmpMemmapSource:
    """Region reader for an uncompressed 8-bit BMP via ``numpy.memmap``.

    Honors the BMP pixel-data offset, 4-byte row padding, bottom-up row order,
    and the (grayscale) palette, which is applied as a lookup table. Sets
    ``supported=False`` for anything it can't map (compressed, non-8-bit, OS/2
    header) so callers fall back to a full decode.
    """

    def __init__(self, path):
        import struct
        self.supported = False
        with open(path, "rb") as f:
            if f.read(2) != b"BM":
                return
            f.seek(10); (data_off,) = struct.unpack("<I", f.read(4))
            f.seek(14); (dib,) = struct.unpack("<I", f.read(4))
            if dib < 40:                       # OS/2 BITMAPCOREHEADER, unsupported
                return
            f.seek(18); width, height = struct.unpack("<ii", f.read(8))
            f.seek(28); (bpp,) = struct.unpack("<H", f.read(2))
            (compression,) = struct.unpack("<I", f.read(4))
            if bpp != 8 or compression != 0:   # only flat 8-bit BI_RGB
                return
            n_pal = (data_off - 14 - dib) // 4
            if n_pal <= 0:
                n_pal = 256
            f.seek(14 + dib)
            pal = np.frombuffer(f.read(n_pal * 4), np.uint8)
        pal = pal.reshape(-1, 4)[:, :3].astype(np.float64)        # B, G, R
        lum = np.clip(np.round(0.114 * pal[:, 0] + 0.587 * pal[:, 1]
                               + 0.299 * pal[:, 2]), 0, 255).astype(np.uint8)
        if lum.size < 256:                     # pad with identity just in case
            lum = np.concatenate([lum, np.arange(lum.size, 256, dtype=np.uint8)])
        self._lum = lum
        self._bottom_up = height > 0
        h = abs(height)
        stride = ((width * bpp + 31) // 32) * 4
        self._mm = np.memmap(path, dtype=np.uint8, mode="r",
                             offset=data_off, shape=(h, stride))
        self._w = width
        self.shape = (h, width)
        self.supported = True

    def _rows(self):
        rows = self._mm[:, :self._w]
        return rows[::-1] if self._bottom_up else rows

    def region(self, x0, x1, y0, y1, step=1):
        x0 = max(0, x0); x1 = min(self.shape[1], x1)
        y0 = max(0, y0); y1 = min(self.shape[0], y1)
        sub = self._rows()[y0:y1:step, x0:x1:step]
        return self._lum[sub]                  # LUT -> grayscale uint8 (copies region)

    def full(self):
        return self._lum[self._rows()]


def open_source(path):
    """Best region reader for ``path``: a disk-backed BMP memmap when possible,
    else a full in-memory decode (resolution preserved, bounded by RAM)."""
    if Path(path).suffix.lower() == ".bmp":
        try:
            s = BmpMemmapSource(path)
            if s.supported:
                return s
        except Exception:
            pass
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None              # mapping images dwarf PIL's bomb guard
    im = Image.open(str(path)).convert("L")
    return ArraySource(np.asarray(im))


def as_source(obj):
    """Coerce ``obj`` to a region source: an existing source is returned as-is, a path/str is
    opened with :func:`open_source`, and an array is wrapped in :class:`ArraySource`.

    Duck-typed on ``region`` + ``shape`` rather than isinstance, so a caller's own source (a
    pyramid reader, a camera stream) works without subclassing anything.
    """
    if hasattr(obj, "region") and hasattr(obj, "shape"):
        return obj
    if isinstance(obj, (str, Path)):
        return open_source(obj)
    return ArraySource(np.asarray(obj))
