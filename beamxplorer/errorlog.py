"""Persistent error log — what went wrong, on disk, after the window is closed.

Until now a failure went to three places and survived in none: the status chip
(one line, overwritten by the next status), ``bridge.log`` → the Console tab
(which the operator is not looking at, and which dies with the process), and a
muted label in its own panel. So "it didn't work" could not be turned into
evidence — you had to reproduce it while watching.

Worse, **a crash inside a Tk callback was invisible**. Tk catches the exception,
calls ``report_callback_exception``, and the default implementation prints to
``sys.stderr`` — which for a windowed app launched from ``run.bat`` is nowhere.
A button handler could raise on every click and leave no trace anywhere.

What lands here:

* every ``bridge.log(..., level="warn"|"error")`` — the failures the app already
  reports, now durable;
* uncaught exceptions in Tk callbacks (the invisible ones), with traceback;
* uncaught exceptions on the main thread and in threads.

Deliberately NOT here: ``level="info"`` chatter. This file is meant to be read
by a human after something went wrong, so it stays signal. The Console tab keeps
showing everything, live.

Stdlib only, no GUI import, so headless autogen can use it too — same rule as
``prefs``. Nothing in here may raise: a logger that breaks the app it is meant to
diagnose is worse than no logger, so every entry point swallows its own errors.
"""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "beamxplorer"
MAX_BYTES = 1_000_000          # ~1 MB, then rotate
BACKUP_COUNT = 3               # keep errors.log.1 .. .3

_installed = False
_lock = threading.Lock()


def log_path() -> Path:
    """``<config dir>/errors.log`` — next to prefs, so one folder holds
    everything that is this operator's."""
    from . import prefs
    return prefs.config_dir() / "errors.log"


def _logger() -> logging.Logger:
    lg = logging.getLogger(LOGGER_NAME)
    if getattr(lg, "_bx_configured", False):
        return lg
    with _lock:
        if getattr(lg, "_bx_configured", False):
            return lg
        lg.setLevel(logging.WARNING)
        lg.propagate = False            # don't leak into a host app's root logger
        try:
            p = log_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            h = RotatingFileHandler(p, maxBytes=MAX_BYTES,
                                    backupCount=BACKUP_COUNT, encoding="utf-8")
            h.setFormatter(logging.Formatter(
                "%(asctime)s  %(levelname)-7s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S"))
            lg.addHandler(h)
        except Exception:
            # Read-only dir, locked file, no home — degrade to silence rather
            # than take the app down with us.
            lg.addHandler(logging.NullHandler())
        lg._bx_configured = True        # type: ignore[attr-defined]
    return lg


def record(message: str, *, level: str = "error", source: str = "",
           exc: BaseException | None = None) -> None:
    """Append one entry. Never raises.

    ``source`` is where it came from (e.g. ``"autodraw"``, ``"tk-callback"``) so
    a reader can tell an operator-facing refusal from a crash.
    """
    try:
        lg = _logger()
        # Map honestly: anything below a warning must fall UNDER the logger's
        # threshold and be dropped. Collapsing everything to WARNING would
        # persist info chatter and make the file not worth opening.
        lvl = {"critical": logging.CRITICAL, "error": logging.ERROR,
               "warn": logging.WARNING, "warning": logging.WARNING,
               "info": logging.INFO, "debug": logging.DEBUG,
               }.get(str(level).lower(), logging.ERROR)
        text = f"[{source}] {message}" if source else str(message)
        if exc is not None:
            tb = "".join(traceback.format_exception(type(exc), exc,
                                                    exc.__traceback__))
            text = f"{text}\n{tb.rstrip()}"
        lg.log(lvl, text)
    except Exception:
        pass


def tail(n: int = 40) -> str:
    """The last ``n`` lines, for showing the operator without leaving the app."""
    try:
        p = log_path()
        if not p.exists():
            return "(no errors logged)"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:]) if lines else "(no errors logged)"
    except Exception as e:                                  # noqa: BLE001
        # Must NOT call log_path() again here — if that is what raised, the
        # handler raises too and `tail` takes the caller down with it.
        return f"(could not read the error log: {e})"


def install(root=None) -> Path | None:
    """Route the invisible failures here. Idempotent; never raises.

    ``root`` is the Tk root — pass it and a crash inside ANY widget callback is
    logged instead of vanishing into a stderr nobody sees.
    """
    global _installed
    try:
        if _installed:
            return log_path()
        _installed = True

        # 1. Tk callback exceptions. THE important one: without this, an
        #    exception in any button/bind handler is swallowed by Tk and printed
        #    to a stderr a windowed app does not have.
        if root is not None:
            def _tk_hook(exc_type, exc_value, exc_tb):
                record("unhandled exception in a Tk callback",
                       source="tk-callback",
                       exc=exc_value if exc_value is not None
                       else exc_type(exc_tb))
            try:
                root.report_callback_exception = _tk_hook
            except Exception:
                pass

        # 2. Uncaught exceptions on the main thread — chain, don't clobber.
        prev = sys.excepthook

        def _hook(exc_type, exc_value, exc_tb):
            record("unhandled exception", source="main", exc=exc_value)
            try:
                prev(exc_type, exc_value, exc_tb)
            except Exception:
                pass
        sys.excepthook = _hook

        # 3. Uncaught exceptions in threads (routing runs on a compute thread,
        #    so its crashes would otherwise be silent too).
        if hasattr(threading, "excepthook"):
            prev_t = threading.excepthook

            def _thook(args):
                record(f"unhandled exception in thread {args.thread!r}",
                       source="thread", exc=args.exc_value)
                try:
                    prev_t(args)
                except Exception:
                    pass
            threading.excepthook = _thook

        record("--- session start ---", level="warning", source="errorlog")
        return log_path()
    except Exception:
        return None
