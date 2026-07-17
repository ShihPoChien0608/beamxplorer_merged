"""Failures reach disk, so "it didn't work" can become evidence.

Before this existed a failure went to three places and survived in none: the
status chip (one line, overwritten by the next status), the Console tab (which
the operator is not on, and which dies with the process), and a muted panel
label. You could not diagnose a report after the fact — only by reproducing it
while watching.

The case that matters most is the one nobody could see: **an exception inside a
Tk callback**. Tk catches it, calls ``report_callback_exception``, and the
default prints to ``sys.stderr`` — which for a windowed app launched from
``run.bat`` is nowhere. A handler could raise on every click and leave no trace.

Two properties are pinned here, and the second is as important as the first: the
log must stay SIGNAL (info chatter stays out, or nobody will read it), and the
logger must never take down the app it exists to diagnose.
"""
from __future__ import annotations

import pytest

from beamxplorer import errorlog


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Point the log at a scratch dir, and reset the module's one-shot state so
    each test installs cleanly."""
    monkeypatch.setenv("BEAMXPLORER_CONFIG", str(tmp_path))
    monkeypatch.setattr(errorlog, "_installed", False, raising=False)
    import logging
    lg = logging.getLogger(errorlog.LOGGER_NAME)
    for h in list(lg.handlers):
        lg.removeHandler(h)
    monkeypatch.setattr(lg, "_bx_configured", False, raising=False)
    return tmp_path


def test_an_error_reaches_the_file(cfg):
    errorlog.record("could not route leads", level="error", source="autodraw")
    text = errorlog.log_path().read_text(encoding="utf-8")
    assert "could not route leads" in text
    assert "autodraw" in text
    assert "ERROR" in text


def test_an_exception_is_logged_with_its_traceback(cfg):
    """A message without a traceback is nearly useless — pin the traceback."""
    try:
        raise ValueError("pads were not where the lattice said")
    except ValueError as e:
        errorlog.record("routing blew up", source="autodraw", exc=e)
    text = errorlog.log_path().read_text(encoding="utf-8")
    assert "pads were not where the lattice said" in text
    assert "ValueError" in text
    assert "Traceback" in text


def test_info_chatter_is_not_persisted(cfg):
    """The file is read by a human after something went wrong. If routine status
    lands here too, it stops being worth opening."""
    errorlog.record("grabbed a frame", level="info", source="camera")
    errorlog.record("real failure", level="error", source="camera")
    text = errorlog.log_path().read_text(encoding="utf-8")
    assert "real failure" in text
    assert "grabbed a frame" not in text


def test_recording_never_raises_even_when_the_log_is_unwritable(cfg, monkeypatch):
    """A logger that breaks the app it is meant to diagnose is worse than none."""
    def _boom():
        raise OSError("disk full")
    monkeypatch.setattr(errorlog, "log_path", _boom)
    errorlog.record("should not raise")          # must be silent, not fatal
    assert errorlog.tail(5).startswith("(")      # degrades to a readable note


def test_tail_is_safe_before_anything_is_logged(cfg):
    assert "no errors logged" in errorlog.tail()


# ------------------------------------------------- the invisible one

def _tk_root(tk):
    """A Tk root, retrying a transient Tcl start-up failure.

    Tk re-reads its theme scripts from disk for every new root, and under IO load
    that read intermittently fails for a file that is plainly there. Retry.

    Only a genuinely absent display may skip. Skipping on ANY exception is how a
    guard quietly stops running while pytest still reports success — the same
    reasoning as test_autodraw_tab's helper, and this test is the one that must
    not silently disappear.
    """
    import time
    last = None
    for _ in range(4):
        try:
            return tk.Tk()
        except Exception as e:                              # noqa: BLE001 — re-raised
            last = e
            if "display" in str(e).lower():
                pytest.skip(f"no Tk display: {e}")
            time.sleep(0.4)
    raise last


def test_a_crash_inside_a_tk_callback_is_captured(cfg):
    """THE reason this module exists. Without the hook Tk swallows this and
    prints to a stderr a windowed app does not have."""
    tk = pytest.importorskip("tkinter")
    root = _tk_root(tk)
    root.withdraw()
    try:
        errorlog.install(root)

        def boom():
            raise ValueError("crash inside a button handler")

        tk.Button(root, text="x", command=boom).invoke()
        root.update()
    finally:
        root.destroy()
    text = errorlog.log_path().read_text(encoding="utf-8")
    assert "tk-callback" in text
    assert "crash inside a button handler" in text, (
        "a Tk callback exception was not captured — it is invisible again")
    assert "ValueError" in text


def test_the_bridge_tees_failures_but_not_info(cfg):
    """Every tab funnels through bridge.log, so that is the one place worth
    teeing — and the one place a regression would go unnoticed."""
    from beamxplorer.gui.bridge import Bridge
    b = Bridge(host="127.0.0.1", port=5760, transport="tcp")
    b.log("a routing failure", "warn")
    b.log("just chatter", "info")
    text = errorlog.log_path().read_text(encoding="utf-8")
    assert "a routing failure" in text
    assert "just chatter" not in text
