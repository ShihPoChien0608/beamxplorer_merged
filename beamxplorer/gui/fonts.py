"""Process-private brand font loading (Windows) with graceful fallback.

Loads the bundled Archivo + IBM Plex Mono TTFs via the Win32
``AddFontResourceExW`` with ``FR_PRIVATE`` so they are visible ONLY to this
process (no install, no admin, no system pollution). Family names are then
resolved by probing ``tkinter.font.families()`` — the bundled files were
name-normalized (see tools/patch_fonts.py) so each weight is its own family.

The loader NEVER raises: on any non-Windows OS, missing ctypes symbol,
missing file, or a family that fails to register, it falls back to Segoe UI
/ Consolas so the GUI still runs (just un-branded typographically).
"""

from __future__ import annotations

import os
import sys
from typing import Dict

_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "assets", "fonts")

# The families the bundled/normalized TTFs register as, mapped to theme roles.
_WANT = {
    "display": "Archivo ExtraBold",
    "bold": "Archivo Bold",
    "semibold": "Archivo SemiBold",
    "body": "Archivo Medium",
    "mono": "IBM Plex Mono",
    "mono_med": "IBM Plex Mono Medium",
}
_FALLBACK = {
    "display": "Segoe UI", "bold": "Segoe UI", "semibold": "Segoe UI",
    "body": "Segoe UI", "mono": "Consolas", "mono_med": "Consolas",
}

FR_PRIVATE = 0x10

_loaded_cache: Dict[str, str] = {}
_did_register = False


def _register_private_fonts() -> None:
    """AddFontResourceExW every bundled TTF (Windows). Best-effort."""
    global _did_register
    if _did_register or sys.platform != "win32":
        _did_register = True
        return
    try:
        import ctypes
        gdi32 = ctypes.windll.gdi32
    except Exception:
        _did_register = True
        return
    if os.path.isdir(_FONT_DIR):
        for fn in os.listdir(_FONT_DIR):
            if fn.lower().endswith(".ttf"):
                path = os.path.join(_FONT_DIR, fn)
                try:
                    gdi32.AddFontResourceExW(ctypes.c_wchar_p(path),
                                             FR_PRIVATE, 0)
                except Exception:
                    pass
    _did_register = True


def load_brand_fonts() -> Dict[str, str]:
    """Return {role: family_name}, registering the private fonts first.

    Cached after the first call. A role whose branded family did not become
    available (probed against tkinter.font.families()) falls back silently.
    """
    global _loaded_cache
    if _loaded_cache:
        return dict(_loaded_cache)

    _register_private_fonts()

    available = set()
    try:
        import tkinter.font as tkfont
        available = {f.lower() for f in tkfont.families()}
    except Exception:
        available = set()

    resolved: Dict[str, str] = {}
    for role, family in _WANT.items():
        if family.lower() in available:
            resolved[role] = family
        else:
            resolved[role] = _FALLBACK[role]
    _loaded_cache = resolved
    return dict(resolved)


def font_dir() -> str:
    return _FONT_DIR
