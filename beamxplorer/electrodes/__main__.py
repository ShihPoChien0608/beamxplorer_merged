"""Launch the AutoDraw electrode tool: ``python -m beamxplorer.electrodes``.

Opens the interactive window (click a triangular flake → electrodes are routed;
the wire-width / spacing boxes re-route). This is the Python equivalent of
launching the MATLAB ``autodrawElectrodes`` GUI. With no image it uses a bundled
sample frame.

Examples
--------
    python -m beamxplorer.electrodes                       # interactive, sample image
    python -m beamxplorer.electrodes chip.bmp              # interactive on chip.bmp
    python -m beamxplorer.electrodes --method v2 --wire 4 --spacing 12
    python -m beamxplorer.electrodes --pick                # V2 click-and-fit harness
    python -m beamxplorer.electrodes --detect out.png      # head-less batch detection overlay
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m beamxplorer.electrodes",
        description="AutoDraw electrode routing (Python port of MATLAB dev/Autodraw).")
    ap.add_argument("image", nargs="?", default=None,
                    help="chip image (defaults to a bundled sample BMP)")
    ap.add_argument("--method", choices=["v1", "v2"], default="v1",
                    help="triangle picker: v1 grow-box (default) or v2 magic-wand")
    ap.add_argument("--wire", type=float, default=2.5, help="wire width in px")
    ap.add_argument("--spacing", type=float, default=6.0, help="uniform gap G in px")
    ap.add_argument("--pad-brightness", type=float, default=0.70,
                    help="contact-pad brightness threshold (0-1)")
    ap.add_argument("--pad-min-area-frac", type=float, default=0.004,
                    help="min pad area as a fraction of the image")
    ap.add_argument("--pick", action="store_true",
                    help="open the V2 click-and-fit triangle harness instead")
    ap.add_argument("--detect", metavar="OUT.png", nargs="?", const="detect_v2.png",
                    default=None,
                    help="head-less V2 batch detection; writes an overlay PNG and exits")
    args = ap.parse_args(argv)

    # Head-less batch detection: no GUI needed.
    if args.detect is not None:
        from . import detect_material_triangles_v2, default_image
        img = args.image or default_image()
        if img is None:
            print("No image given and no bundled samples found.", file=sys.stderr)
            return 2
        r = detect_material_triangles_v2(img, visualize=True, out_path=args.detect)
        print(f"detected {r.count} triangular flakes -> {args.detect}")
        return 0

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("The interactive tool needs matplotlib: pip install beamxplorer[autodraw]",
              file=sys.stderr)
        return 2

    from .harness import autodraw_interactive, pick_triangle_harness_v2
    try:
        if args.pick:
            pick_triangle_harness_v2(args.image)
        else:
            autodraw_interactive(args.image, wire_width_px=args.wire,
                                 spacing_px=args.spacing, method=args.method,
                                 pad_brightness=args.pad_brightness,
                                 pad_min_area_frac=args.pad_min_area_frac)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        print("Pass an image path: python -m beamxplorer.electrodes <image.bmp>",
              file=sys.stderr)
        return 2

    plt.show()   # block until the window is closed
    return 0


if __name__ == "__main__":
    sys.exit(main())
