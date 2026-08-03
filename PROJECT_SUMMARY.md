# Project summary & handoff — BeamXplorer (merged)

Status snapshot and the pending backlog, so any session can pick up cleanly.
Last updated after `ProcessProfile` (`8376011`).

---

## 1. Where things are

- **Repo:** `beamxplorer_merged` on GitHub `rn487801/beamxplorer_merged`.
- **HEAD:** `8376011` (ProcessProfile), on branch
  **`claude/pensive-grothendieck-ae6ce5`**, pushed, working tree clean.
- **`main` and `feat/find-targets-in-autodraw-tab` are both still at `6171066`** — 8
  commits behind. `main` fast-forwards cleanly (`git merge-base --is-ancestor main HEAD`
  passes); merging it is a decision nobody has made yet, not an oversight.
- **Green baseline:** 515 passed, 10 skipped, 2 xfailed (~9½ min) at `8376011`.
  - The **2 xfails** are the known AutoDraw / QUEUE layout overflows at the 980×680
    minsize floor — expected, not regressions.
  - The **10 skips are environmental and fail open**: `test_gui_layout` skips its
    1920×1080 and 1728×972 cases when the window manager will not give that size (it
    offers 1540×845 on this profile). So a green suite does **not** prove the "must fit
    1080p" guard ran. Check for `s` in the output when layout is what you changed. Earlier
    runs on this same machine reported no skips, so it varies with the desktop.

### Environment (this `rn487` profile — read `CLAUDE.md` for why)

- **Use the conda env `bx` (Python 3.12), NOT `.venv`.** `.venv` was built under the
  `Nanyte` rig profile and its base Python 3.14 is absent here, so every
  `.venv\Scripts\python.exe` call dies before running code. **Do not delete `.venv`**
  — it lives in OneDrive and is the rig's working environment.
  - Interpreter: `C:\Users\rn487\anaconda3\envs\bx\python.exe`
  - Tests: `$env:PYTHONIOENCODING="utf-8"; <bx python> -m pytest tests/ -q`
  - `run.bat` won't work on this profile (only looks for `.venv`); it now has a
    fallback but still can't rebuild here. Use the conda interpreter directly.
- **The repo is inside OneDrive and is edited by more than one session/machine.**
  Re-check `git status` / branch / HEAD immediately before any commit. A stray
  `git add -A` has staged a nested `beamxplorer_merged/` clone before — it is locally
  excluded (`.git/info/exclude`); never commit it.
- **Never write `__pycache__` (compileall, a stray import) while the full suite runs**
  — a half-written `.pyc` makes `test_standalone`'s subprocess check fail and looks
  exactly like a real invariant violation.
- **Commit identity:** author `rn487801@gmail.com` (set repo-local). End messages with
  the `Co-Authored-By: Claude Opus 4.8` trailer.
- **Push workflow:** push the branch you are on (currently
  `claude/pensive-grothendieck-ae6ce5`). To bring `main` up, `git branch -f main HEAD` and
  `git push origin main` — verify it is a clean fast-forward first with
  `git merge-base --is-ancestor main HEAD`. **This has not been done for the 8 commits
  since `6171066`.**

---

## 2. Shipped this session (newest first)

| Commit | What |
|---|---|
| `8376011` | **`ProcessProfile`** — the fabrication numbers in µm in one place; px conversion in exactly one function, pinned by test to the tab's own arithmetic. Supplies the export DRC's min-gap. Inert until a profile is set. |
| `c37cdce` | **Golden-geometry corpus** — 45 cases pinned in `tests/data/golden_geometry.json`; re-record with `BX_UPDATE_GOLDEN=1`. Immediately caught a role-name collision (corbino's *inner* was labelled `I1`, same as a Hall bar's *current*). |
| `3711f16` | **Export gated on the DRC** (warns + asks, does not block — Force emits touching leads on purpose) **+ terminal map sidecar** `<name>.terminals.json`. Threads `roles` through: the fitters' `current`/`voltage` tags were computed and discarded. |
| `7b87d0d` | **Developer manual** (`docs/DEVELOPER.md`) — contracts + extension recipes, complementing rather than duplicating `CLAUDE.md`. |
| `45059e4` | **Operator manual brought current** — Pad array §6.9, slicing, full hotkey table, Hall notes, 3 troubleshooting entries. |
| `2ba8b07` | **`drc.py`** — the device-level shorted-terminal check that did not exist. `_diagnose_collisions` looked only at `leads`, and only on failure. |
| `7a724c5` | **Pad array can omit cells** — `skip` + `skip_center` (the 3×3 ring around a centred device). |
| `c5493ac` | **Hall bar no longer shorts its six terminals** — the 0.6/0.8 contact depths fused every Hall device into one piece of metal, from the initial commit. |
| `fafb406` | **Editor hotkeys** — Ctrl+S / Ctrl+O / Ctrl+E, Delete, +/- over the view (registry-driven, Help-documented). |
| `1d889c1` | This handoff document. |
| `22708ee` | **Pad-array generator** — `testpattern.pad_array` + AutoDraw "Pad Array" section (150 µm pads / 100 µm gap / 250 µm pitch), exports on the contact layer. |
| `5fb904a` | **Slicing v1** — export one GDS file per device (`_devN.gds`) with local marks, for per-area local alignment. |
| `e62ce58` | **Operator manual** (`docs/MANUAL.md`). |
| `f6a7ca5` | **Merge pad overlay onto the contact layer** (7) — one single-metal lift-off layer. |
| `b948337` | **2-term FET two-sided routing** — leads out both faces. |
| `5ff694d` | **N-term FET two-sided routing** — the 8-pad-ring case. |
| `cfe9cc5` | **Draw any polygon** — N-click Draw with Route / Keep (etch around) / Remove (etch away). |
| `945e02f` | **Measure line reads in µm** once a scale is set (a ruler). |
| `2b43dcf` | **Force fix** — run the fallback even when the search times out. |
| `a9d46b7` | Scan & nav help move off the canvas into toolbar / Help popup (parallel session). |
| `1032477` | **Non-triangle targets** — on-material guard + convex-hull proxy for the bar shapes. |
| `9735b07` | Alignment layer from the image; dimensions off Settings onto the panel. |
| `141473a` | **Etched-shape dimensions** — Hall bar L/W + arms, edge clearance, min feature. |
| `c2fff48` | Scale-measure line, rect-bar controls, hover tooltips. |
| `aed88c6` | N-terminal rectangle bar (2 current ends + edge taps). |
| `410244b` | `run.bat` interpreter fallback for a dead `.venv`. |
| `44d69d8` | Reconcile OPTICS-tab removal. |

---

## 3. Pending tasks

### Tracked
- **#2 — Slicing mode (richer than v1).** v1 (per-device file slicing + local marks) is
  shipped. Remaining, **needs a design discussion first:**
  - **Area granularity** beyond one-per-device: per user-drawn region (the Draw
    polygons), a grid, or proximity-cluster devices into one alignment field.
  - **Layer/cell encoding** as an alternative to file-per-slice (the "different layers"
    phrasing) — depends on the litho tool's job model.
  - **What the local marks register to** — pre-patterned fiducials vs the substrate's
    own features (the image alignment layer already captures the latter).

### Routing / engine
- **fet3 / hall two-sided routing.** fet2 ✅ and fetn ✅ are two-sided; fet3's
  perpendicular third terminal and `_gen_hall` are separate generators, still one-sided.
- **Cross / Corbino convex support.** Option C generalised only the bar shapes; the
  cross/Corbino centre on the triangle incentre/inradius — need an N-gon (Chebyshev
  centre / largest inscribed circle) form.
- **Option D — mask-based containment for CONCAVE targets.** The on-material guard
  refuses them; genuine concave support needs the fit tested against the mask, not a
  convex proxy. Measure real `scan` reject reasons first to see if it's worth it.

### GUI
- **Ctrl+Z undo** — no undo model today; needs a snapshot stack (devices, pending
  target, in-place vertex drags, layer state). Scope separately from the cheap keys.
- **`align_polys` persistence in `.adproj`** — the alignment layer exports to GDS but
  does not survive project save/load (the recognition GUI does persist it).

### Docs
- ~~Prepare a manual~~ — **done** for the *operator* manual: `docs/MANUAL.md` brought
  current (new §6.9 Pad array, slicing in §6.8, the full hotkey table in §6.12, the Hall
  contact-separation note, and three new troubleshooting entries). Sections renumbered,
  6.9-6.12.
- ~~Developer manual~~ — **done**: `docs/DEVELOPER.md` (contracts + extension recipes).
- **The DRC has no cockpit surface.** `drc.check_device` is documented in the manual as
  a scripted-user tool because that is what it is today; if export gets gated on it (see
  below), §6.5 and §6.10 need updating to match.

### Pad array follow-ups (from `22708ee`)
- Optional **dedicated pad layer** instead of the contact layer (7).
- **Don't slice the pad array** with `slice_devices` — currently it becomes one extra
  sliced file; may prefer it as a single shared base layer.
- ~~Omit cells / no centre pad~~ — **done** (`7a724c5`): `skip` + `skip_center`.

### DRC / terminal map follow-ups
- ~~Gate EXPORT on `drc.check_device`~~ — **done**: warns + asks at export, does not block
  (Force deliberately emits touching leads).
- ~~Terminal roles~~ — **done**: results carry `roles`; the etched fitters' existing
  `current`/`voltage` tags were being computed and discarded, and `_gen_hall` now names its
  six. Violations still say "terminals 1/2" — wiring `roles` INTO the violation text is a
  cheap follow-up.
- ~~Terminal map sidecar~~ — **done**: `<name>.terminals.json` beside the GDS.
- ~~Min-gap clearance from a process profile~~ — **done**: the export gate reads
  `profile.drc_clearance_px(ppu)` when a profile is set.
- **Sidecar for the sliced case.** `write_terminal_map` is called once with the parent
  path; a per-slice `_devN.terminals.json` may be more useful when `slice_devices` is on.
- **`site` is always null.** `build_terminal_map` accepts a `site=` but the GUI does not
  pass one; wiring `coordmap`'s chip-relative site id in is what makes a device findable
  after the sample is unmounted.

### Remaining future-proofing (proposed, NOT started)
- ~~Golden-geometry corpus~~ — **done**: `electrodes/golden.py` +
  `tests/data/golden_geometry.json` (45 cases, 9 patterns x 5 literal triangles).
  Re-record intentional changes with `BX_UPDATE_GOLDEN=1 pytest
  tests/test_golden_geometry.py` and commit the diff. Verified non-vacuous: perturbing
  `_gen_hall`'s 0.6 depth to 0.55 fails exactly the 3 hall cases where that constant binds.
- ~~`ProcessProfile` in µm~~ — **done**: `electrodes/process.py`, a named µm profile that
  resolves to px in ONE place (pinned by test to the AutoDraw tab's own arithmetic).
  Built-ins: `default` (reproduces today's shipped values), `405nm-liftoff`, `ebeam-fine`;
  JSON save/load, unknown keys refused rather than ignored. Supplies the export DRC's
  min-gap — but `tab._profile` defaults to None, so behaviour is unchanged until a profile
  is set.
  **Not yet wired:** no GUI to load/save one (set `tab._profile` in code today), and
  `_read_params` still reads the individual fields rather than a profile. Making the
  Settings dialog load a profile INTO those fields is the natural next step.
- **Units at the boundary.** px vs µm is convention-only today. A consistent `_um`/`_px`
  suffix rule (or a typed quantity) would prevent a µm value reaching a px API.

### Polish
- **rect_bar GUI defaults to 4-terminal** (shared "N electrodes" field defaults to 4);
  decide whether rect_bar should default to 2.
- **Method vs Pattern tooltip asymmetry** — Method lists all four; Pattern shows only
  the current selection.
- ~~Stale docstring `generate.py:23-24`~~ — **done** (`7a724c5`).
- **`beamxplorer_merged/` nested clone** still on disk (locally excluded) — decide
  whether to delete.
- **Resist-contrast Tier 1** (design note only, `docs/resist_contrast.md`): flat-field
  + modal-background contrast normalisation; post-coat fiducial affine refit in
  `coordmap`.

---

## 4. Docs map

- `README.md` — install, launchers, CLI.
- `docs/MANUAL.md` — operator manual (the GUI workflow).
- `docs/DEVELOPER.md` — **how to change the code**: data contracts + recipes (add an etch
  shape / a metal pattern / a GUI section / a check).
- `CLAUDE.md` — **why it is like this**: environment traps, ratified decisions, gotchas.
- `docs/resist_contrast.md` — resist-coated-chip detection design note.
- `PROJECT_SUMMARY.md` — this file.

> `CLAUDE.md` and `docs/DEVELOPER.md` split *why* from *how* on purpose, and neither
> repeats the other's facts — duplicated docs drifting apart is this repo's recurring bug.
> When you change a mechanism, change the one file that claims it.

---

## 5. Resume prompt

> Copy-paste into a fresh session to continue.

```
Resume work on beamxplorer_merged (repo at
C:\Users\rn487\OneDrive\Desktop\Importatnt Files\實驗室\OCPA_Singapore_Nanyte\proposal for Nanyte\beamxplorer_merged).

Read PROJECT_SUMMARY.md and CLAUDE.md first. Key context:
- Use the conda env `bx` for everything, NOT .venv (.venv is dead on this profile
  and must not be deleted): C:\Users\rn487\anaconda3\envs\bx\python.exe
- Run tests with: $env:PYTHONIOENCODING="utf-8"; <bx python> -m pytest tests/ -q
  (~9-10 min; expect 515 passed / 10 skipped / 2 xfailed. The 2 xfails are known
  layout floor overflows. The 10 skips are environmental — test_gui_layout skips
  its 1920x1080 and 1728x972 cases when the window manager will not give that
  size, so a green run does NOT prove the 1080p guard ran). Do not run compileall
  while the suite runs.
- The repo is on OneDrive and edited by more than one session — re-check
  git status/branch/HEAD before every commit, and never commit the nested
  beamxplorer_merged/ clone.
- HEAD is 8376011 on branch claude/pensive-grothendieck-ae6ce5, pushed, tree
  clean. main and feat/find-targets-in-autodraw-tab are BOTH still at 6171066,
  8 commits behind; main fast-forwards cleanly but nobody has decided to merge
  it. Commit as rn487801@gmail.com.
- If you change deterministic geometry, tests/test_golden_geometry.py will fail
  by design. Confirm the change was intended, then re-record with
  BX_UPDATE_GOLDEN=1 pytest tests/test_golden_geometry.py and commit the diff.

Pick up the pending backlog in PROJECT_SUMMARY.md section 3. Suggested next, in
rough order of value:
- A GUI to load/save a ProcessProfile, and have _read_params fill its fields
  from one. The profile (electrodes/process.py) exists and is tested but has no
  cockpit surface, so today it saves nobody any typing.
- fet3/hall two-sided routing — the same trick as the fet2/fetn work already
  shipped (each contact stripe crosses the flake, so a lead can leave the far
  end; add it as an escalation after the one-sided pass, preserving behaviour).
- "Units at the boundary" is the last untouched future-proofing item and the
  largest; scope it before starting.
Task #2 (richer slicing) is blocked on a design discussion; don't start it
without the three answers noted in the summary.
```
