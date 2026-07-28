@echo off
REM ===================================================================
REM  install_desktop_shortcut.bat - put a "BeamXplorer" icon on YOUR
REM  Desktop that launches the cockpit (and a second one for the offline
REM  simulator). Double-click this once; run it again any time the
REM  checkout moves.
REM
REM  The shortcut points at start_gui.bat in THIS folder with the NANYTE
REM  icon. It is created here, on this machine, rather than shipped as a
REM  file, so it always carries the right path.
REM ===================================================================
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\make_shortcut.ps1" -Root "%~dp0"
echo.
pause
