@echo off
REM ===================================================================
REM  run.bat - the ONE launcher for the merged BeamXplorer package.
REM
REM  Double-click for a menu, or pass a sub-command:
REM      run.bat gui [args]         Cockpit GUI over the API (default: connect 127.0.0.1:5760;
REM                                 `run.bat gui --sim` for the offline simulator)
REM      run.bat recognize [args]   Recognition GUI: click flakes -> route electrodes
REM      run.bat pattern            Pattern-generation WIZARD: pick 2-term FET / N-term
REM                                 FET / 3-term FET / Hall bar and set the parameters,
REM                                 then auto-route on a whole map (headless)
REM      run.bat pattern <img> ...  Non-interactive: same as autogen (see below)
REM      run.bat autogen <img> ...  Headless auto-generate, all flags explicit, e.g.
REM                                 run.bat autogen map.bmp --pattern hall --wire 2 --gap 1.5
REM                                   --overhang 8 --widen 8 --scale 1.97 --optimize --out o.png
REM      run.bat electrodes [args]  AutoDraw electrode CLI (python -m beamxplorer.electrodes)
REM      run.bat shell              Open a prompt with the project venv active
REM
REM  Pattern flags (headless): --pattern fet2|fetn|fet3|hall|hallbar  --n-terminals N
REM      --wire um  --gap um  --overhang um  --widen x  --scale px/um  --pad-thresh f
REM      --optimize | --target N   --passes N  --timeout s  --min-side px  --crop px  --out png
REM
REM  Any other first argument is forwarded to the recognition GUI, so
REM  `run.bat chip.bmp` opens that image. First run creates a local .venv and
REM  installs everything (numpy/scipy/scikit-image/pillow/matplotlib/gdstk).
REM ===================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM --- Default rig connection for the cockpit GUI. Override per-launch with
REM     `run.bat gui --host H --port P`, or `run.bat gui --sim` for offline. ---
set "GUI_HOST=127.0.0.1"
set "GUI_PORT=5760"

REM --- Pick a Python launcher for first-time bootstrap. ---
set "PYEXE=python"
where py >nul 2>&1 && set "PYEXE=py"

REM --- First-time setup: create the venv and install the package + deps. ---
if not exist ".venv\Scripts\python.exe" (
    %PYEXE% --version >nul 2>&1
    if errorlevel 1 (
        echo [run] Python was not found on PATH.
        echo        Install Python 3.11 or 3.12 from https://www.python.org/downloads/
        echo        and tick "Add python.exe to PATH" during installation.
        pause
        exit /b 1
    )
    echo [run] First-time setup: creating virtual environment ...
    %PYEXE% -m venv .venv
    if errorlevel 1 goto :fail
    echo [run] Installing beamxplorer + AutoDraw dependencies - one-time, may take a few minutes ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -e ".[autodraw]"
    if errorlevel 1 goto :fail
)

REM --- Self-heal if a dependency is missing. ---
".venv\Scripts\python.exe" -c "import numpy, scipy, skimage, PIL, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [run] Installing missing dependencies ...
    ".venv\Scripts\python.exe" -m pip install -e ".[autodraw]"
    if errorlevel 1 goto :fail
)

set "PY=.venv\Scripts\python.exe"

REM --- Split off the sub-command, keep the rest of the args in REST. ---
REM    (label kept at top level - a label inside if(...) parens is mis-parsed by cmd.)
set "SUB=%~1"
set "REST="
if not "%~1"=="" shift
:collect
if "%~1"=="" goto :dispatch
set "REST=!REST! %1"
shift
goto :collect

:dispatch
if /i "%SUB%"=="gui"        goto :gui
if /i "%SUB%"=="recognize"  goto :recognize
if /i "%SUB%"=="pattern"    goto :pattern
if /i "%SUB%"=="autogen"    goto :autogen
if /i "%SUB%"=="electrodes" goto :electrodes
if /i "%SUB%"=="shell"      goto :shell
if "%SUB%"==""              goto :menu
REM Unknown first arg (e.g. an image path or a --flag) -> recognition GUI.
echo [run] Opening recognition GUI ...
"%PY%" recognize.py --gui %SUB% %REST%
goto :end

:menu
echo.
echo   ============== BeamXplorer (merged) ==============
echo     1^) Cockpit GUI            ^(connect rig %GUI_HOST%:%GUI_PORT%^)
echo     2^) Cockpit GUI            ^(offline simulator^)
echo     3^) Recognition GUI        ^(click flakes -^> electrodes^)
echo     4^) Generate pattern       ^(2/N-term FET, Hall bar - wizard^)
echo     5^) Electrode CLI          ^(python -m beamxplorer.electrodes^)
echo     6^) Project shell          ^(venv prompt^)
echo     0^) Quit
echo   =================================================
set "choice="
set /p "choice=  Select [0-6]: "
if "%choice%"=="1" ( "%PY%" -m beamxplorer.gui --host %GUI_HOST% --port %GUI_PORT% & goto :menu )
if "%choice%"=="2" ( "%PY%" -m beamxplorer.gui --sim & goto :menu )
if "%choice%"=="3" ( "%PY%" recognize.py --gui & goto :menu )
if "%choice%"=="4" ( call :do_pattern & goto :menu )
if "%choice%"=="5" ( "%PY%" -m beamxplorer.electrodes & goto :menu )
if "%choice%"=="6" goto :shell
if "%choice%"=="0" goto :end
echo   Please enter 0-6.
goto :menu

:gui
REM Default to connecting to the rig on the default port when no args are given
REM (use `run.bat gui --sim` for the offline simulator).
if "%REST%"=="" set "REST= --host %GUI_HOST% --port %GUI_PORT%"
echo [run] Launching cockpit GUI ...
"%PY%" -m beamxplorer.gui %REST%
goto :end

:recognize
echo [run] Opening recognition GUI ...
"%PY%" recognize.py --gui %REST%
goto :end

:pattern
REM With explicit flags -> behave like autogen; with no args -> interactive wizard.
if not "%REST%"=="" goto :autogen
call :do_pattern
goto :end

:autogen
echo [run] Running headless pattern generation ...
REM A bare first token (not a --flag) becomes --image for convenience.
set "A=%REST%"
set "A=%A:~1%"
if not "%A%"=="" if not "%A:~0,1%"=="-" set "REST= --image%REST%"
"%PY%" recognize.py --autogen %REST%
goto :end

:electrodes
echo [run] Launching AutoDraw electrode CLI ...
"%PY%" -m beamxplorer.electrodes %REST%
goto :end

:shell
if not exist ".venv\Scripts\activate.bat" goto :fail
echo Activating project venv. Run scripts with plain 'python'. Type 'deactivate' to exit.
cmd /k ".venv\Scripts\activate.bat"
goto :end

REM ================= pattern-generation wizard =================
REM Prompts for the pattern + its parameters (Enter accepts the [default]),
REM then runs `recognize.py --autogen` headlessly on a whole map.
:do_pattern
echo.
echo   ---- Generate electrode pattern ----
echo     1^) 2-term FET ^(parallel pair^)      [fet2]
echo     2^) N-term parallel FET             [fetn]
echo     3^) 3-term FET ^(2 parallel + 1 perp^) [fet3]
echo     4^) Hall bar ^(transverse pairs^)     [hall]
echo     5^) Hall bar + etched channel       [hallbar]
set "pchoice=1"
set /p "pchoice=  Pattern [1]: "
set "pat=fet2"
if "!pchoice!"=="2" set "pat=fetn"
if "!pchoice!"=="3" set "pat=fet3"
if "!pchoice!"=="4" set "pat=hall"
if "!pchoice!"=="5" set "pat=hallbar"

set "NARG="
if "!pat!"=="fetn" (
    set "nterm=4"
    set /p "nterm=  Number of terminals N [4]: "
    set "NARG= --n-terminals !nterm!"
)

echo   -- parameters ^(um; Enter = default^) --
set "scale=1.97"
set /p "scale=  Scale, pixels per um [1.97]: "
set "wire=1.0"
set /p "wire=  Contact/lead width, um [1.0]: "
set "gap=1.0"
set /p "gap=  Gap between leads, um [1.0]: "
set "overhang=7.0"
set /p "overhang=  Pad overhang, um [7.0]: "
set "widen=10.0"
set /p "widen=  Lead widen factor x wire [10.0]: "
set "timeout=5"
set /p "timeout=  Per-flake timeout, s [5]: "

echo   -- coverage mode --
echo     1^) coverage ^(default^)   2^) optimize ^(max coverage^)   3^) target N devices
set "mode=1"
set /p "mode=  Mode [1]: "
set "MODEARG="
if "!mode!"=="2" set "MODEARG= --optimize"
if "!mode!"=="3" (
    set "tn=10"
    set /p "tn=  Target clean device count [10]: "
    set "MODEARG= --target !tn!"
)

set "CROPARG="
set "crop=0"
set /p "crop=  Crop px for a huge map (0 = auto): "
if not "!crop!"=="0" if not "!crop!"=="" set "CROPARG= --crop !crop!"

set "OUTARG="
set "outp="
set /p "outp=  Overlay PNG out (blank = none): "
set "outp=!outp:"=!"
if not "!outp!"=="" set "OUTARG= --out "!outp!""

set "img="
set /p "img=  Image path (drag a file here): "
set "img=!img:"=!"
if "!img!"=="" ( echo   No image given - cancelled. & goto :eof )

echo.
echo [run] pattern=!pat!!NARG!  scale=!scale!  wire=!wire!  gap=!gap!  overhang=!overhang!  widen=!widen!!MODEARG!
"%PY%" recognize.py --autogen --image "!img!" --pattern !pat!!NARG! --scale !scale! --wire !wire! --gap !gap! --overhang !overhang! --widen !widen! --timeout !timeout!!MODEARG!!CROPARG!!OUTARG!
goto :eof

:end
echo.
echo [run] Done.
if "%SUB%"=="" pause
endlocal
exit /b 0

:fail
echo.
echo [run] Setup FAILED - see the messages above.
echo        Tip: if a package has no wheel for your Python version,
echo        install Python 3.12, delete the .venv folder, and retry.
pause
endlocal
exit /b 1
