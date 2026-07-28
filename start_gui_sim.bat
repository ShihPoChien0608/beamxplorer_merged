@echo off
REM ===================================================================
REM  start_gui_sim.bat - launch the cockpit against the OFFLINE simulator
REM  (no rig needed). Same as run.bat's menu option 2. Use this to try the
REM  software or give a demo when the instrument is not connected.
REM ===================================================================
cd /d "%~dp0"
title BeamXplorer (simulator)
call "%~dp0run.bat" gui --sim
if errorlevel 1 (
    echo.
    echo [start_gui] The cockpit could not start - see the messages above.
    pause
)
