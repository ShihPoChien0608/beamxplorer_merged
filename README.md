# BeamXplorer (merged)

A single package that combines two things that used to live in separate repos:

1. **`beamxplorer`** — the Python client for the BeamXplorer / LaserLitho external
   API, plus the **NANYTE cockpit GUI** (Control / Job Queue / AutoDraw workbench /
   Console). The core client is dependency-free; the GUI is stdlib Tkinter and runs
   fully offline against a built-in simulator.
2. **`beamxplorer.electrodes`** — the **AutoDraw** electrode-routing engine
   (Python port of the MATLAB `dev/Autodraw` R&D): point at a triangular
   2D-material flake, fit the triangle, and auto-route electrodes (fet2 / fetn /
   fet3 / hall / hallbar) to contact pads with collision-aware tapered/chamfered
   routes. Output is pixel `[col, row]` polygons.

The engine now lives in exactly **one** place (`beamxplorer.electrodes`); the old
standalone `auto_pattern/autodraw` duplicate has been folded in. The interactive
recognition front-end is `recognize.py` at the repo root.

## Layout

```
beamxplorer_merged/
  run.bat                     the ONE launcher (menu + sub-commands)
  pyproject.toml              one package, one venv
  recognize.py                interactive recognition GUI + headless autogen
  beamxplorer/
    client.py transport.py types.py errors.py     API client
    autodraw.py autorun.py _gdswrite.py           px->um, GDS, multi-site
    gui/                                           NANYTE cockpit (Tkinter)
    electrodes/                                    the single AutoDraw engine
      pipeline.py route.py assign.py pads.py geometry.py
      triangles_v1.py triangles_v2.py harness.py generate.py
      recognizer.py dl_backends.py                 pluggable v1/v2/dl recognisers
      coordmap.py hallbar.py census.py smartselect.py gdsexport.py testpattern.py
      data/sample_chip.bmp                         portable default image
```

## Install

```bash
pip install -e ".[autodraw]"     # engine + recognition GUI + cockpit AutoDraw tab
pip install -e .                 # core API client only (dependency-free)
# optional DL recogniser backends:
pip install -e ".[dl]"           # OpenCV-DNN ONNX (YOLOv8-seg / U-Net)
pip install -e ".[dl-sam]"       # Segment-Anything / MobileSAM
pip install -e ".[dl-fastsam]"   # Ultralytics FastSAM
```

`run.bat` self-bootstraps the `.venv` and installs `.[autodraw]` on first launch.

## Quick start (double-click, no command line)

For a general user who just wants to run the software:

1. Double-click **`install_desktop_shortcut.bat`** once — it puts a **BeamXplorer**
   icon (and a *BeamXplorer (simulator)* icon) on your Desktop.
2. Double-click the **BeamXplorer** icon to launch the cockpit connected to the rig
   at `127.0.0.1:5760`. Use *BeamXplorer (simulator)* to run offline with no rig.

`start_gui.bat` / `start_gui_sim.bat` are the launchers the icons point at; you can
double-click them directly too. Both just call `run.bat` (below), so they share its
one-time setup and interpreter search — there is nothing extra to install.

## Launch (Windows)

```bat
run.bat                     REM interactive menu
run.bat gui                 REM cockpit GUI, connects to the rig on 127.0.0.1:5760 (default)
run.bat gui --sim           REM cockpit GUI, offline simulator (no rig)
run.bat gui --port 5761 --transport ws       REM WebSocket transport
run.bat recognize           REM recognition GUI (click flakes -> electrodes)
run.bat recognize --image chip.bmp
run.bat pattern             REM pattern-generation WIZARD (pick pattern + parameters)
run.bat autogen map.bmp --optimize --out out.png    REM headless, all flags explicit
run.bat electrodes          REM AutoDraw electrode CLI
run.bat shell               REM venv prompt
```

## Pattern generation (2-term FET / N-term FET / Hall bar)

`run.bat pattern` opens a wizard that asks for the **pattern** and its
**parameters**, then auto-routes electrodes on a whole map (headless):

| Pattern | code | what it builds |
|---|---|---|
| 2-term FET | `fet2` | parallel pair; contacts cross + exceed the flake (default) |
| N-term parallel FET | `fetn` | N parallel contacts along one edge (`--n-terminals N`) |
| 3-term FET | `fet3` | 2 parallel + 1 perpendicular |
| Hall bar | `hall` | 1 longitudinal + 2 transverse pairs (6 leads) |
| Hall bar + etch | `hallbar` | etched channel (L/W>=3) + current + Hall arms |

Parameters (entered in µm, converted via `--scale` px/µm): contact/lead **width**,
process **gap** between leads, pad **overhang**, lead **widen** factor, plus
coverage mode (**coverage** / **optimize** max-coverage / **target** N devices).

The same patterns are available **interactively in the cockpit's AutoDraw tab**
(`run.bat gui`):

- **Full parameter set (µm), shown per pattern:** wire width, gap, pad overhang,
  lead widen, **N electrodes** (fetn), **Hall pairs** (hallbar transverse arms),
  channel width, Hall spacing, rotation, pad-thresh, timeout, etch-shorts,
  avoid-particles. Only the fields that apply to the selected pattern are shown
  (e.g. a FET hides the Hall-bar fields). All lengths are µm, converted to pixels
  via the µm/px **Scale** (from the camera on grab, or edited by hand).
- **Pan / zoom canvas (fills the window):** the viewer sizes to the window and
  screen resolution. Drag or middle-drag to pan, WASD / arrow keys to pan,
  mouse-wheel to zoom on the cursor, **F** to fit.
- **Multiple devices:** click flake after flake to route several patterns on one
  frame — each new device avoids the others' metal and won't share more than one
  pad. Click a placed flake to remove it; **Clear all** resets. Load Design
  exposes every placed device together.
- **In-situ placement:** in **Scan & Stitch** mode the mosaic is pinned to the
  stage, so Load Design places each routed device at its true stage coordinate
  (not the design origin) — the same in-situ behaviour as grab-from-camera.
- **ML flake gate (headless):** `run.bat autogen map.bmp --include-class ""`
  keeps only `crystalline_flake` (add comma-separated classes, e.g.
  `--include-class bilayer,polycrystal`), classified by the bundled
  `flake_classifier` model (no training data needed).

### Recognition methods (the tab's **Method** selector)

| Method | What it is | Best for | Deps |
|---|---|---|---|
| **v2** (default) | Robust *classical* ensemble (multi-threshold + watershed + RANSAC 3-line fit) | Clean / dense / touching triangles | base |
| **v1** | Simple *classical* threshold + centroid-angular vertex pick | Well-isolated equilateral flakes | base |
| **smart** | Click → flood segment → traced outline (`smartselect`) | **Non-triangle / irregular targets** (the router still gets a triangle proxy) | base |
| **opencv** | `cv2.grabCut` mask segmenter → triangle | Irregular / overlapping / broken flakes | `[dl]` |

v1 and v2 are both pure numpy/scipy/scikit-image (no OpenCV). **opencv** is the
`cv2.grabCut` click-to-mask segmenter (install with `pip install -e ".[dl]"`); if
OpenCV isn't installed the tab falls back to v2. It is slower (~1.5 s per click)
but recovers flakes the triangle fitters mis-handle.

**Benchmark (sample_chip + wafer maps 1/4/5, crop 2000).** v2 is the default
because it wins on **both** coverage and accuracy: it finds ~4–6× more triangles
than v1 at equal-or-higher near-equilateral precision, with a low duplicate rate;
the opencv/grabcut segmenter is a per-click tool (seed-bounded by v2 and far too
slow for whole-image detection). v2's batch defaults were then **coverage-tuned**
(`min_area=200`, `min_score=0.44`, `max_residual=4.6`) for **+27 % more good
(equilateral) triangles** with near-equilateral precision, duplicate rate, and
runtime essentially unchanged.
- **Scan & Stitch:** with a rig connected (or `--sim`), set a grid (e.g. `2x2`)
  and overlap, then **Scan Chip** moves the stage over the grid, grabs a frame
  per tile, and stitches a coordinate-anchored mosaic (moves the stage only — no
  laser). The mosaic loads into the canvas so you can pan/zoom and route across
  the whole scanned area; the mosaic carries the pixel↔stage map.

The `run.bat pattern` wizard is the headless whole-map batch equivalent.

Non-interactive equivalent (any flag can be passed directly):

```bat
run.bat autogen map.bmp --pattern hall --wire 2 --gap 1.5 --overhang 8 --widen 8 ^
        --scale 1.97 --optimize --out overlay.png
run.bat autogen map.bmp --pattern fetn --n-terminals 6 --target 20
```

Full flag list: `python recognize.py --help` (the `--autogen` group).

## Console entry points

```bash
beamxplorer-gui --sim        # cockpit GUI (offline)
python -m beamxplorer.gui    # same
python -m beamxplorer.electrodes   # AutoDraw electrode CLI
python recognize.py --gui    # recognition GUI
python recognize.py --autogen --image map.bmp --optimize   # headless
```

Coordinates are `[x, y] == [col, row]`, 0-based. Polygons are `Nx2`, last vertex
implicitly closing to the first.
