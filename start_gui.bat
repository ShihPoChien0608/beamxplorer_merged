@echo off
REM ===================================================================
REM  start_gui.bat - one-click launch of the BeamXplorer cockpit for a
REM  general user. Connects to the rig at 127.0.0.1:5760 -- the same as
REM  choosing option 1 in run.bat's menu, but with no menu to read.
REM
REM  Just double-click this file (or the Desktop shortcut made by
REM  install_desktop_shortcut.bat). To run offline without a rig, use
REM  start_gui_sim.bat instead.
REM
REM  It calls run.bat, so it reuses the SAME interpreter search (including
REM  the fallback for a .venv whose base Python is gone) -- there is no
REM  second copy of that logic to drift.
REM ===================================================================
cd /d "%~dp0"
title BeamXplorer
call "%~dp0run.bat" gui
if errorlevel 1 (
    echo.
    echo [start_gui] The cockpit could not start - see the messages above.
    pause
)
