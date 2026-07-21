# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repository.

## What this is

**BeamXplorer (merged)** — one stand-alone app combining the BeamXplorer/LaserLitho **API client**,
the **NANYTE cockpit GUI** (Tk), and the **AutoDraw electrode engine**. User-facing docs are in
[`README.md`](README.md) (launcher, patterns, install); this file is the stuff that bites.

**This repo OWNS the electrode engine (since 2026-07-16).** `C:\Users\Nanyte\Desktop\auto_pattern`
is a **FROZEN REFERENCE** — read it for history/parity, never sync *from* it. Its
`tools/build_sdk_generate.py` used to vendor auto_pattern → here; that direction is now backwards and
would silently replace newer code with older (this repo's `_imageops.py` is 718 lines vs 350 there,
`pads.py` 379 vs 68, and `generate.py` would be regenerated from an `auto_pattern/recognize.py` that
has **zero** `ETCH_SHAPES`/`virtual_pads`). The script is retired and refuses to run. Moving engine
work the other way is a **hand port**.

## The stand-alone invariant

**`import autodraw` MUST FAIL from a clean env.** Same for the modules that were rewired during the
port: `census`, `smartselect`, `gdsexport`, `hallbar`, `coordmap`, `testpattern`, `flake_classifier`
— everything now under `beamxplorer/electrodes/`. The correct form is relative: `from . import census`.

**Two reasons a naive check reports a false PASS — both have already happened:**

1. **auto_pattern's venv cannot see a violation.** It has auto_pattern pip-installed *editable*, so
   `site-packages/__editable__.autodraw_electrodes-0.1.0.pth` puts a `_EditableFinder` on
   `sys.meta_path` mapping `autodraw` → the reference repo. `import autodraw` **always succeeds**
   there regardless of this repo's code. **This repo's own `.venv` is a clean env** and does raise
   `ImportError` — use it for the runtime half.
2. **Lazy imports evade any runtime check.** The real violation found on 2026-07-16 was
   `import census` *inside a function body* in `generate.py`, reached only when
   `avoid_particles=True`. No import smoke test executes it; it raises `ModuleNotFoundError` on a
   user's machine the first time they tick that box.

**`tests/test_standalone.py` is the guard — keep it green.** It checks the invariant two ways,
neither depending on the environment being clean: an **AST scan** for absolute imports of a ported
name at any nesting depth (catches the lazy ones), and a **subprocess check** that importing the app
pulls no ported module into `sys.modules` (catches dynamic imports the AST can't see, and stays
meaningful even where the name resolves, because it asks whether *we* import it). Relative imports
(`level > 0`) are the correct ported form. The forbidden list is **derived from the engine
directory** — never hand-maintain it, or it rots: an early hand-written list omitted `testpattern`
and missed the real `_gdswrite.py` violation for exactly that reason. Both historical violations are
verified to fail the test.

## Commands

`run.bat` is the single launcher and self-bootstraps `.venv` **on first launch only**:

```bat
run.bat                 REM interactive menu
run.bat gui [--sim]     REM cockpit GUI (--sim = offline simulator, no rig)
run.bat recognize       REM recognition GUI (click flakes -> electrodes)
run.bat pattern         REM pattern-generation wizard
run.bat autogen map.bmp --optimize --out overlay.png     REM headless batch
run.bat electrodes      REM AutoDraw electrode CLI
```

### Which venv

| | this repo's `.venv` | `auto_pattern\.venv` |
|---|---|---|
| `import autodraw` | **fails** (clean env) ✅ | **succeeds** (editable install) ❌ |
| `pytest` · `cv2` | present · present | present · present |

**Prefer this repo's `.venv`** — it is a clean env, so the stand-alone tests there check the real
thing. auto_pattern's venv also runs the suite green, but it can never fail the invariant (see
above), so a green run there proves less. **DO NOT delete `.venv`** (the user runs `run.bat`), and do
not delete `beamxplorer.egg-info` either — it is what makes the editable install resolve.

**`.venv` is machine-bound, and a BROKEN one is the single case `run.bat` cannot self-heal.** A venv
is not relocatable: `.venv/pyvenv.cfg` hard-codes its base interpreter and its creation path, here

```
home    = C:\Program Files\Python314
command = ...C:\Users\Nanyte\Desktop\beamxplorer_merged\.venv
```

so on a checkout under a *different* Windows profile, or one where Python 3.14 isn't installed at
that path, every `.venv\Scripts\python.exe` call dies with `did not find executable at
'C:\Program Files\Python314\python.exe'` — **before** running any code, so it looks nothing like a
Python error. Confirmed on the `rn487` profile 2026-07-21: the suite could not be run at all, and
the only interpreter on PATH was Anaconda, which has no `pytest`. `run.bat` bootstraps **only when
`.venv` is missing**, so a present-but-dead `.venv` gets skipped by the launcher *and* is protected
by the rule above.

**Do NOT resolve this by deleting `.venv` — that was tried on 2026-07-21 and is a trap twice over:**

1. **`run.bat` cannot rebuild it here.** It bootstraps with `py` if present, else `python`
   (`run.bat:36-37`). There is no `py`; `python` is **Anaconda 3.8.18**, and `pyproject.toml` sets
   `requires-python = ">=3.9"`, so `pip install -e ".[autodraw]"` (`run.bat:54`) refuses and the
   script falls straight to `:fail`. You would trade a venv that's merely unusable *here* for one
   that cannot install the package *anywhere*. The only registered interpreter is 3.8; the
   `WindowsApps\python3.exe` on PATH is a 0-byte Store stub.
2. **The repo lives inside OneDrive** (`C:\Users\rn487\OneDrive\Desktop\...`), so a delete **syncs
   to the rig PC**, where that same 381 MB venv is the one the operator actually runs `run.bat`
   with. It is not in git and cannot be restored.

**The working setup on a non-`Nanyte` profile is a side-by-side conda env — `.venv` untouched:**

```powershell
conda create -n bx python=3.12 -y
C:\Users\<you>\anaconda3\envs\bx\python.exe -m pip install -e ".[autodraw,dev]"
$env:PYTHONIOENCODING="utf-8"; C:\Users\<you>\anaconda3\envs\bx\python.exe -m pytest tests/ -q
```

Verified 2026-07-21 on the `rn487` profile: **376 passed, 2 xfailed, 2 xpassed in 9m23s**. It is a
genuine clean env — `import autodraw` raises `ModuleNotFoundError`, so `test_standalone.py` means
what it claims there — and `cv2_backend_status()` reports `available: True` with the documented 12
enabled / 3 reverted ops. Note `run.bat` still won't work on such a profile (it only ever looks for
`.venv`); use the conda interpreter directly for tests and headless runs.

**Working in a git worktree: `import beamxplorer` can silently be the MAIN repo.** `.venv` lives in
the main checkout and has this repo installed editable, so
`site-packages/__editable__.beamxplorer-0.4.0.pth` puts a finder on `sys.meta_path` pointing at
`Desktop\beamxplorer_merged`. That finder sits *after* `PathFinder`, so `sys.path[0]` normally wins
— and `python -m pytest` from the worktree sets `sys.path[0]` to the cwd, which is why the suite
does test the worktree. But `python C:\...\scratch\probe.py` sets `sys.path[0]` to the **script's**
directory, the finder wins, and you measure the main repo's code while editing the worktree's, with
no error. Pass `PYTHONPATH=<worktree>` for any script outside the tree, and print
`beamxplorer.__file__` before believing a measurement.

```bash
# tests (416 as of 2026-07-21, after adding the optics module + OPTICS tab;
#        416 passed / 2 xfailed / 2 xpassed, ~6-9 min. NB the full suite runs
#        subprocess import checks — do NOT run compileall or anything else that
#        writes __pycache__ CONCURRENTLY with it: a half-written .pyc makes
#        test_standalone's subprocess import fail, which looks exactly like a
#        real invariant violation and vanishes on re-run.)
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest tests/ -q

# one file / one test / by keyword -- the suite drives Tk and 129 MP images, so narrow it while
# iterating and run it whole before finishing
... -m pytest tests/test_standalone.py -q
... -m pytest "tests/test_standalone.py::test_no_absolute_ported_imports" -q
... -m pytest tests/ -q -k "overlap and not slow"
```

### Extras, and what breaks without them

`pyproject.toml` splits deps into six extras because **the core client is deliberately
dependency-free** (see Layers). Day-to-day work wants `pip install -e ".[autodraw,dev]"`.

| extra | pulls | absent ⇒ |
|---|---|---|
| `dev` | pytest, pytest-timeout | no suite |
| `autodraw` | numpy, pillow, scipy, scikit-image, matplotlib, **opencv-python** | engine/GUI won't import; cv2 alone degrades silently (above) |
| `gds` | gdstk | **nothing breaks** — `autodraw.write_gds` falls back to pure-Python `_gdswrite`. gdstk has **no wheel on Python 3.14**, which is exactly what `.venv` targets, so this extra is expected to be uninstallable here. That is why the fallback exists; don't "fix" it by making gdstk required. |
| `dl`, `dl-sam`, `dl-fastsam` | onnxruntime / torch+SAM / ultralytics | `method='dl'` only; all import-guarded |

**There is no linter configured** — no ruff/flake8/black section exists in `pyproject.toml`, and none
is wanted. `compileall` + the pytest suite *is* the check; don't go hunting for a lint config or add
one uninvited.

**If `cv2_backend_status()` says `available: False`, the venv is stale, not the code.** That was true
of the shipping venv until 2026-07-17: `pyproject.toml`'s `autodraw` extra declares
`opencv-python>=4.6`, but `.venv` predated it and `run.bat` only bootstraps when `.venv` is *missing*
— so every image op silently fell back to the scipy/skimage path and **none of the measured OpenCV
gain was active in the app as installed**. The fallback is by design and correct, just ~20% slower
with pad detection reverted to a global threshold (the configuration where map 4 finds **0** pads
instead of 13). Re-run `pip install -e ".[autodraw,dev]"` after any dependency change, and check
`cv2_backend_status()` before trusting a timing measurement.

Always `compileall` before finishing; clean `__pycache__`/`egg-info`; keep `.venv`.

### Measuring

This file keeps saying *re-measure* — `tools/` is what does it, so re-run a harness instead of
re-arguing from memory: `detect_benchmark.py` (count / equi% / good% / dup% / time per map),
`pad_benchmark.py`, `imageops_parity.py` (the cv2-vs-scipy table quoted under Engine internals).
Test images: the bundled `beamxplorer/electrodes/data/sample_chip.bmp`, and the real ~129 MP maps
under `auto_pattern\samples\data base\20260609_mapping\{1,4,5}.bmp` (load via
`recognize.load_image(path, crop=2000)` — never full-frame).

## Architecture

### One engine, one home

`beamxplorer/electrodes/` is the **only** copy of the engine. `recognize.py` (repo root) is a
**front-end over it** — image loading, diagnostics, autogen, GUI, CLI — and re-exports engine names
(`recognize.generate_electrode_polys is generate.generate_electrode_polys` → `True`).

This is recent and hard-won. Until 2026-07-16 `recognize.py` carried its **own 1294-line duplicate**
of the generator (27 of 29 functions byte-identical). It was **not inert**: engine fixes had to be
applied twice to take effect, and features landing in only the package copy meant
`recognize.py --gui`/autogen silently built **older devices than the SDK**, with no error anywhere.
`recognize._check_pattern_registry()` now asserts **at import** that the GUI's `ELECTRODE_PATTERNS`
and the engine's `ETCH_SHAPES` agree — that drift is what caused the duplication, so don't weaken it.

Tuning levers live **with the engine**: set `_gen._ROUTE_N_CORRIDORS` / `_gen._FETN_PITCH_FACTORS`.
Rebinding a re-exported alias on `recognize.py` silently does nothing (the engine reads its own
globals).

### Layers

- `beamxplorer/client.py`, `transport.py`, `types.py`, `errors.py` — API client, **dependency-free**.
  Keep it that way; `import beamxplorer` must not pull numpy/cv2/torch.
- `beamxplorer/gui/` — the Tk cockpit. Five tabs: **CONTROL** (`tabs/control.py`, camera-centric
  — merged from the old Dashboard/Motion/Camera on 2026-07-17, composing the `Panel` builders in
  `tabs/camera.py`, `motion.py`, `telemetry.py`), QUEUE, AUTODRAW (`tabs/autodraw_tab.py`, the
  workbench), OPTICS (`tabs/optics_tab.py`, the beam-expander designer — added 2026-07-21, no
  bridge traffic, pure client-side calculation), CONSOLE.
- `beamxplorer/optics.py` — beam-expander / collimation math (thin-lens + exact Gaussian q-chain).
  **Pure `math`, no numpy/tkinter** — `tests/test_optics.py` AST-checks that, so a lazy import
  breaks a test, not a user. The core physics: output stays collimated only on the afocal locus
  `d = f1 + f2`; resizing therefore takes TWO coupled knobs (tune f1, re-track d). Detune SIGN is
  subtle — lengthening past afocal CONVERGES the output in both Keplerian and Galilean layouts,
  because the Keplerian marginal ray has crossed the axis and its slope alone reads backwards.
  That was a real bug in the first draft; `test_lengthening_past_afocal_converges_both_layouts`
  pins it. The OPTICS tab recomputes readouts AND both canvases from one coalesced `after_idle`
  pass, drawing from inputs frozen at recompute time — so preview and projection cannot disagree
  with the numbers, and a `<Configure>` redraw mid-edit cannot trace a half-typed beam.
- `beamxplorer/electrodes/` — the engine (see below).
- `beamxplorer/electrodes/imsource.py` — the region readers (`open_source`, `ArraySource`,
  `BmpMemmapSource`). They **live in the engine**, because the engine reads images too (`scan`,
  `census`) and must not import the root front-end. `recognize.py` re-exports the old private
  names (`_ArraySource`, `_BmpMemmapSource`, `open_source`) and `generate.py` re-exports
  `_ArraySource`, so `recognize._ArraySource is gen._ArraySource` — they used to be two
  byte-identical copies.
- `beamxplorer/prefs.py` — per-user params/feedback. `beamxplorer/project.py` — `.adproj` save/load.
  `beamxplorer/errorlog.py` — the persistent on-disk error log (a failure used to reach the status
  chip, `bridge.log` and a muted label, and survive in **none** of them once the window closed).
- `beamxplorer/autodraw.py`, `autorun.py`, `_gdswrite.py` — px→µm, multi-site, pure-Python GDS.

### Engine internals

- `pipeline.py` / `harness.py` are **SDK-adapted** — they differ from auto_pattern deliberately.
- `_imageops.py` — the MATLAB IPT shim (`adapthisteq`, `imbinarize`, `strel`, watershed…). These are
  **behavioural, not bit-exact** equivalents. **cv2 is the default backend** behind a decorator that
  falls back per call, on any exception, and when cv2 is absent. `BX_IMAGEOPS_CV2`
  (`none`/`all`/name-list) toggles per function. 12 ops are cv2-backed; **3 were deliberately
  reverted on measured evidence** — `longest_boundary` (cv2 traces integer pixel centres where
  marching squares interpolates → vertices pull inward → −14 good triangles), `otsu` (0.9×) and
  `convex_hull_xy` (0.8× — both *slower* than scipy). The benchmark table is in the module docstring.
  Don't "finish the job" by re-enabling them without re-measuring.
- **Detection paths:** `v2` (default; robust classical ensemble + watershed + RANSAC 3-line fit),
  `v1` (simple classical), `smart` (irregular/non-triangle targets via `smartselect`), `opencv`
  (`cv2.grabCut` click-to-mask), `dl` (optional ONNX/SAM backends, import-guarded).
- **Resist-coated chips are a known unsolved case.** Detection is tuned for *bare* SiO2/Si; a
  photoresist/PMMA overlayer collapses flake contrast and the detector finds nothing. It is an
  interference effect, not a thresholding bug — do not "fix" it with more CLAHE. The surveyed
  options, and why the fix is a bare pre-scan plus fiducial registration rather than through-resist
  detection, are in [`docs/resist_contrast.md`](docs/resist_contrast.md) (design note, not
  implemented).
- **Whole-map scan:** `scan.find_targets(src)` — the tiled front door to v2 for an image too big
  to detect full-frame. Tiles → per-tile v2 → drop anything touching a **cut** edge (a seam, never
  the image border; the neighbour tile holds it whole) → global triangle-IoU NMS. Returns every
  target with BOTH a routing `triangle` and its editable `outline`; **routing is not implied**.
  Measured on map 4 (129 MP): **5.4 min, 5962 targets, ~730 MB peak** — vs 2.4 GB for a *single*
  full-frame float64 copy, before `segment_triangles` builds its ~8 masks.
  It **reuses** the v2 gates rather than copying them (`evaluate_triangle_candidate`,
  `nms_indices`, `substrate_intensity` were extracted for exactly that; the extraction is verified
  bit-identical — 238 triangles / verts sha `0fabd433310fdf2d` on `sample_chip.bmp`).
  Shape gates run inside detection (they are the detector's own); **size and class run after the
  NMS**, where `autogen` applies them, which keeps them pure post-filters — a GUI can re-filter one
  scan client-side and match a re-scan. Gating earlier would let a dropped target's duplicate
  survive, so a filter could *add* targets.
- **`scan`'s overlap must exceed the biggest target, and it is CHECKED.** A target wider than the
  overlap that lies on a seam is cut by every tile that sees it and dropped by all of them — gone,
  no error, and big flakes make the best devices. So `overlap=0` on a multi-tile image is refused,
  and a scan that finds a target wider than its own overlap **warns** (`stats["overlap_sufficient"]`).
  Not hypothetical: map 4's extents are median 32 / p95 76 / p99 124 but **max 320 px**, so the
  first 256 px default did not cover it — the tail is what bites, not the p95. `OVERLAP_DEFAULT`
  is 448 for that reason; don't lower it on the strength of the median. Raising it is usually free
  because the tile count is quantised (384 and 448 give the identical 49/64/64 tiles on maps
  4/1/2; only at 512 does map 4 pay an extra row). The check found two under-overlapped cases in
  this repo's own new tests the day it was written.
- **Etch shapes** are a registry: `ETCH_SHAPES[name]` → fitter. Adding one = a `fit_*_in_triangle` in
  `hallbar.py` + an adapter + a registry entry. `hallbar` is just another entry — that's the proof
  the hook is real. The GUI builds its selector *from* the registry, so a new shape needs no tab edit.
- **The substrate grid is NOT a target.** The wafer maps have a periodic array of bright squares with
  darker cross-shaped channels — the chip's fiducial/etch grid. Detectors mask it out
  (`grid_mask` from `img_d > grid_thresh`, default `0.80`). Never report grid squares/crosses as
  flakes.

## Ratified decisions — do NOT silently "fix" these

Signed off 2026-07-16. Each looks like a bug to a fresh reader; each is deliberate:

- **`virtual_pads` defaults OFF.** Synthesis was *specified* as automatic when pad detection finds
  nothing, so brief-vs-code reads as a bug and it's a one-word change. Defaulting it ON converts
  today's honest "no contact pads detected" refusals into devices routed to pads **that are not on
  the chip**, moving autogen coverage for every existing caller. The GUI exposes it; the caller chooses.
- **Corbino is slotted, not a closed annulus** (`slot_deg`, default 26°). A closed ring isn't
  fabricable in this single-metal-layer flow — the inner lead can't escape without a crossover.
- **Hall bars are ~17% shorter than pre-2026-07-16.** `hallbar._all_inside` used to pull each corner
  `margin` px toward the centroid *before* testing, so shapes protruding by less than `margin`
  passed. It's now an exact per-edge distance test. The shrink is the margin finally being honoured,
  not a routing regression (at 1.2× scale the exact fit returns the identical bar).

## Conventions to preserve

- **Coordinates are `[x, y] == [col, row]`, 0-based.** Polygons are `Nx2`; the last vertex implicitly
  closes to the first. Output is **pixels** — px→µm→GDS is a separate layer.
- **MATLAB parity in the engine core.** This is a port of `dev/Autodraw`; check the MATLAB semantics
  before "fixing" deterministic geometry/pad/assignment/routing. Batch detectors are intentionally
  behavioural, so small count drift vs MATLAB is expected.
- **No silent fudging.** Feasibility failures (triangle too narrow, perp landing wrong side,
  clearance unreachable, shorted Corbino) return explicit messages. A wrong answer that looks
  confident is worse than an honest refusal — see the fiducial bug below.
- **matplotlib and tkinter are optional and lazily imported.** The headless API needs only
  numpy/scipy/scikit-image/pillow.
- **Loading a project REDRAWS saved geometry; it never re-routes.** A re-route regenerates the
  machine's answer and silently discards the operator's hand corrections. There's a test that fails
  if a load calls the generator at all — keep it.

## Gotchas

- **GBK console.** The user's Windows console is cp936: `print()` of an em-dash, `△` or `…` raises
  `UnicodeEncodeError` (`µ` *is* in GBK). Keep stdout ASCII-ish; test with `PYTHONIOENCODING=gbk`.
- **Headless Tk testing.** Drive a withdrawn root + `CockpitApp(..., autoconnect=False)`; call
  methods directly. **Never** `mainloop`; **never** trigger a `messagebox` — a real modal blocks
  forever. Monkeypatch `messagebox.*` to no-ops first. Two things a *withdrawn* root cannot tell
  you, because it never gets a ConfigureNotify: `winfo_ismapped()` is 0 for everything (ask
  `winfo_manager()` instead — it is `""` exactly when not packed), and `geometry()` does not
  propagate, so every unselected notebook page measures 1x1. `tests/test_gui_layout.py` maps its
  root for that reason and is the only place that does.
- **The cockpit must fit 980x680** (`app.py` `minsize`) **and 1080p.** Tk does not clip loudly: a
  frame whose `reqheight` exceeds its allocation is simply cut off, no scrollbar, no error — a tab
  can be a third off-screen and look perfect in a screenshot of the top two thirds. The guard is
  `winfo_reqwidth/reqheight` vs `winfo_width/height` per tab in `tests/test_gui_layout.py`, which
  carries a per-`(tab, size)` xfail register of known-overflowing tabs. **The CONTROL tab's budget
  is tight (~908 of 928 px wide at the floor)**: widening a rail section steals from the camera and
  fails that test. Rails (`widgets.ScrollFrame`) scroll vertically only and so request their
  content's *width* — they can be too wide for the window, never silently narrow.
- **CONTROL's safety strip is pinned, and that is load-bearing.** STOP / Abort / connection state /
  position live in `control.py`'s strip, OUTSIDE both scrolling rails; at 980x680 the rails really
  do overflow, so moving any of them into a rail makes a stop you have to scroll to find.
  `tests/test_control_tab.py` fails if they land under a rail.
- **Never `bind_all` in the cockpit.** WASD jogs the *stage* on CONTROL's camera canvas and pans the
  *view* on the AutoDraw workbench; a global binding lets a keystroke aimed at one tab drive the
  rig. Same for `<MouseWheel>` (AutoDraw zooms with it) — `ScrollFrame` binds the wheel per widget
  across its own subtree only.
- **A garbage fit that passes silently is the worst failure mode.** `detect_crosses` defaults to
  `polarity="dark"`, but this chip's fiducials are **bright** — it found 64 spurious peaks, and
  `fit_grid` then happily returned a 29×26 lattice with 24 px residual and no complaint. That would
  produce confidently wrong chip-relative site IDs, discoverable only *after* the sample is unmounted
  — when re-finding the device is impossible. Hence `polarity="auto"` + a residual guard
  (`_MAX_RESIDUAL_FRAC = 0.05`; a real fit lands at 0.001 of pitch, noise at 0.33). Prefer refusing.
- **Never hand a full ~129 MP frame to `imshow`** (matplotlib's AGG 2**23-px limit) — re-sample per
  viewport. The maps under auto_pattern's `samples/data base/` are ~129 MP; the batch detector OOMs
  on them full-frame, so crop, `--downscale`, or use `scan.find_targets` (tiled).
- **Concentric detections are NOT a dedupe bug.** v2's IoU-NMS keeps a small triangle nested inside
  a bigger one at the same centroid (4 such pairs in the sample chip's 238; IoU ~0.3-0.45 < the
  0.45 threshold, IoMin = 1.000). Do not "fix" it with containment suppression: `bilayer` is a
  trained class and `layer_masks` exists to find layers, so a concentric pair is plausibly a real
  bilayer island on a monolayer flake — suppressing it deletes physics the operator wants.
  `scan.find_targets` inherits this deliberately.
- **`scan`'s `allow_non_triangle` takes only WHOLE components** (`Candidate.split == False`).
  `segment_triangles` emits both whole components *and* watershed sub-regions; the shape gates are
  what discard the split pass's debris, so relaxing them without this restriction returns a concave
  object plus one target per shred (a plus sign scored **5**, four planted blobs scored **15**).
  Containment can't clean it up after the fact — the enclosing triangle of a concave shape doesn't
  cover its own arms, so a shred can have **zero** proxy overlap with its parent. The cost is that
  two *touching* irregular objects stay merged as one blob.
- **`run.bat` and unescaped `>`.** A menu line `echo ... (click flakes -> electrodes)` had an
  unescaped `>`, which cmd read as a **redirect** — every launch wrote the menu text into a file
  literally named `electrodes)`. Escape as `-^>` in batch echoes.
- **Docs drift is the recurring bug here.** Both of 2026-07-16's most dangerous problems were
  documentation, not code: a doc claiming the vendoring script was safely inert when it was repointed
  and armed, and a `generate.py` header saying "DO NOT hand-edit — regenerate from auto_pattern" for
  a tool that would have wiped 500 lines. When you change a mechanism, change what claims it.
