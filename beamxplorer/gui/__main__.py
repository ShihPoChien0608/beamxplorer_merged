"""Entry point: ``python -m beamxplorer.gui`` (and the ``beamxplorer-gui``
console script). ``--sim`` spins up the in-process offline simulator on an
ephemeral port and connects to it.

DPI awareness is set BEFORE Tk initialises (Windows) so the cockpit renders
crisp on high-DPI displays and screenshots are 1:1.
"""

from __future__ import annotations

import argparse
import sys


def _set_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="beamxplorer-gui",
        description="NANYTE BEAM cockpit — desktop GUI over the BeamXplorer SDK")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None,
                    help="override port (default 5760 tcp / 5761 ws)")
    ap.add_argument("--transport", choices=("tcp", "ws"), default="tcp")
    ap.add_argument("--sim", action="store_true",
                    help="run against an in-process offline simulator")
    ap.add_argument("--no-autoconnect", action="store_true",
                    help="do not connect on launch")
    opts = ap.parse_args(argv)

    _set_dpi_awareness()

    sim = None
    host, port, transport = opts.host, opts.port, opts.transport
    autoconnect = not opts.no_autoconnect
    if opts.sim:
        from .simserver import SimServer
        sim = SimServer(port=0)
        sim.start()
        host, port, transport = "127.0.0.1", sim.port, "tcp"
        autoconnect = True
        print(f"[gui] offline sim on TCP:{sim.port}")

    import tkinter as tk
    from . import theme
    from .app import CockpitApp

    root = tk.Tk()
    theme.apply_ttk_style(root)
    app = CockpitApp(root, host=host, port=port, transport=transport,
                     autoconnect=autoconnect)
    try:
        root.mainloop()
    finally:
        if sim is not None:
            sim.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
