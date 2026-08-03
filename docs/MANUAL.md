# BeamXplorer — Operator Manual

For the merged BeamXplorer cockpit + AutoDraw electrode engine, current version.
This is the day-to-day operator guide; `README.md` covers install and the command
line, and `docs/DEVELOPER.md` + `CLAUDE.md` are for developers.

---

## 1. What it does

BeamXplorer drives a laser-litho / maskless rig **and** designs the electrodes for
2D-material devices:

- **Cockpit GUI** — connect to the rig, watch the camera, jog the stage, run a job
  queue.
- **AutoDraw** — point at an exfoliated flake in a micrograph and it fits the shape,
  routes metal electrodes to the contact pads, and exports a layered GDS ready for
  exposure. It also cuts etched device shapes (Hall bar, rectangle bar, van der
  Pauw cross, nanoribbon, Corbino) out of the flake.

Everything runs offline against a built-in simulator, so you can learn it with no
rig attached.

---

## 2. Starting the software

**General user (double-click):**

1. Run **`install_desktop_shortcut.bat`** once — it puts a **BeamXplorer** icon (and
   a **BeamXplorer (simulator)** icon) on your Desktop.
2. Double-click **BeamXplorer** to launch the cockpit connected to the rig at
   `127.0.0.1:5760`. Use **BeamXplorer (simulator)** to run offline with no rig.

`start_gui.bat` / `start_gui_sim.bat` do the same and can be double-clicked directly.

**From a terminal** (see `README.md` for the full list):

```bat
run.bat gui                 REM connect to the rig on 127.0.0.1:5760
run.bat gui --sim           REM offline simulator, no rig
```

The first launch on a fresh machine sets up its environment automatically.

---

## 3. The cockpit at a glance

A title bar (the **masthead**) shows the connection state on every tab. Below it are
four tabs:

| Tab | What it is for |
|---|---|
| **CONTROL** | Camera, stage motion, telemetry, and the STOP / Abort safety controls. |
| **QUEUE** | The job queue the rig runs. |
| **AUTODRAW** | The electrode workbench — the heart of the app. |
| **CONSOLE** | The running log of everything the app and rig did. |

A red **E-STOP** banner appears across the top when the rig is in an emergency stop.

---

## 4. CONTROL tab

Laid out around the **live camera view** — the thing you watch while driving the rig.

- **Safety strip (pinned, top):** **STOP**, **Abort**, the connection state, and the
  live **X / Y / Z** position. These never scroll off screen, on purpose.
- **Motion rail (left):** a **Jog** pad (X/Y/Z with a step selector), **Home**, and
  position readouts. On the camera canvas, **W A S D** jog the stage.
- **Camera (centre):** the live view, with **Exposure** controls and **Capture** in
  the right rail.
- **Telemetry (right):** live rig readouts at ~5 Hz.

> The camera canvas keys (WASD to jog) work **only** while the cursor is over the
> CONTROL camera — they will not move the stage from another tab.

---

## 5. QUEUE tab

The list of jobs the rig will run.

- **Job table** — each row is a job; **Toggle Run** enables/disables a row,
  **Remove** deletes it, **Clear All** empties the queue, **Refresh** re-reads it
  from the rig.
- **Load CSV… / Save CSV…** — import or export the queue.
- **Add Job** — add a single job.
- **Add Array** — add a grid of jobs in one step.

---

## 6. AUTODRAW tab — the workflow

This is where you turn a micrograph into electrodes. The panel walks you through it
top to bottom; a note under the buttons always says what to do next.

### 6.1 Load a frame

Above the view, a toolbar:

- **Grab From Camera** — snapshot the current live view.
- **Open Image…** — open a saved micrograph (BMP / PNG / …).
- **Scale** (µm/px) — the pixel-to-micron scale (see next).
- **Scan… / Save… / Open… / Help** — a whole-map stage scan, project save/load, and
  a popup listing the mouse and keyboard shortcuts.

### 6.2 Set the scale (Measure Scale)

Everything downstream — device sizes, GDS export — needs the correct **µm/px**. Open
the collapsed **Measure Scale** section:

1. Tick **Measure on view (drag a line)**.
2. Drag a line across something of known length (a stage-micrometer tick, a scale
   bar, a pre-patterned mark). Both ends stay draggable to refine.
3. Type the real length in **Known length (µm)** and click **Set scale from line**.

Once a scale exists, the same drag line becomes a **ruler**: it shows the real length
of whatever you drag it across, in µm. Press **Esc** to leave the mode.

### 6.3 Pick a target

**Click a flake** on the view. By default this is **two-step**: the first click
*fits* a target (shown as a dashed triangle with draggable corners and its traced
outline); pressing **Generate** (or **G**) then routes it. Tick **One-step: a click
routes immediately** if your flakes are clean and you want the old one-click flow.

**Detection method** (the *Method* selector):

| Method | Use it for |
|---|---|
| **v2** | Default. Robust detector for triangular flakes. |
| **v1** | Simpler/faster; try it if v2 over-splits a clean flake. |
| **smart** | Irregular, broken or polycrystalline flakes — makes no triangle assumption. |
| **opencv** | Click-to-mask (needs the OpenCV extra; falls back to v2). |

**Find Targets** (collapsed section) — sweep the **whole frame** in tiles and outline
every flake at once; nothing is routed until you click one or press **Route all**.
Tick **Accept non-triangular blobs** to keep irregular objects too.

**Draw a shape by hand** — when the detector cannot find a flake, or you want to
shape a film yourself. Tick **Draw shape (N clicks, Enter closes)**, click the
corners (any number ≥ 3), and close with **Enter**, a **double-click**, or a click
back on the first corner. What the drawing becomes is set by **Drawing makes**:

- **Route** — a routed device (the drawn outline is the flake).
- **Keep (etch around it)** — the polygon is the material to **preserve**; everything
  around it is etched. This is how you cut a large film down to a chosen outline —
  no electrodes.
- **Remove (etch it away)** — the polygon becomes the region to etch.

### 6.4 Choose a pattern and its dimensions

Pick from **Pattern**. Metal patterns route electrodes to pads; *+ etch* patterns
also cut a shape out of the flake.

| Pattern | What it makes |
|---|---|
| **2-term FET** | A parallel pair of contacts (the default). |
| **N-term FET** | N parallel contacts along an edge (a TLM / multi-probe FET). |
| **3-term FET** | Two parallel contacts + one perpendicular. |
| **Hall bar** | Metal only: one longitudinal pair + transverse voltage pairs. |
| **Hall bar + etch** | An etched channel (L/W ≥ 3) with current contacts + Hall probes. |
| **Rectangle bar + etch** | A uniform-width channel; current ends + optional edge voltage taps. |
| **van der Pauw cross + etch** | A Greek cross with four arm-tip contacts. |
| **Nanoribbon + etch** | A bar pinched to a narrow neck (a constriction). |
| **Corbino disc + etch** | An annular channel with radial current (slotted). |

The **dimension fields shown on the panel change with the pattern** — length, width,
aspect, N electrodes, Hall pairs, arm length/width, neck, radii, slot angle, channel
width. **Leave a size blank to auto-fit the largest that fits.** Hover any field for
a one-line description of what it does.

> **Pin it or lose it:** if you set both a length and a width, the shape is placed at
> exactly that size or **refused** — never silently shrunk. That is deliberate: a bar
> quietly made smaller measures a different device than the one you asked for.

> **Hall bar contacts stop short of the middle.** Each contact reaches only as far as it
> can without meeting the one facing it, leaving bare flake between them. If they met,
> the two probes would be one piece of metal and the "Hall voltage" you measured would be
> a measurement of the metal, not the flake. On a flake too small to keep all six
> contacts apart the pattern is **refused** — see §9.

**Settings…** (button next to *Method*) holds the set-once-per-process values: **Edge
clearance** (how close a shape may come to the flake edge), **Min feature** (the
floor below which a shape is refused), rotation, pad threshold, timeout, the etch
flags, and virtual pads.

### 6.5 Generate

Press **Generate** (or **G** over the view). The router sends a lead to a distinct
contact pad for each terminal, widening toward the pad.

- **Two-sided routing is automatic.** With pads all around the flake, leads leave
  **both** faces so every pad is usable — you no longer need N pads on one side.
- **On-material guard.** For an irregular flake, an etched shape that would land over
  bare substrate is **refused** with a message rather than exposed as a dead device.
- **Shorted terminals are refused, not drawn.** Where two contacts of the same device
  would meet inside the flake, the pattern is refused instead of routed — a device whose
  terminals are already connected exports and fabricates perfectly happily, and you only
  find out at the probe station. Anything that slips through anyway is caught by the check
  at export (§6.10). (Scripted users: `beamxplorer.electrodes.drc.check_device` runs the
  same check over any generated device.)
- **Force** — if a clean route cannot be found, Force emits a best-effort route (leads
  may touch) for you to hand-correct. It keeps trying, at wider bend angles, right up
  to the timeout.

### 6.6 Correct by hand

- **Drag a target corner** — the dashed triangle's corners are draggable; **Generate**
  re-routes from the corrected shape.
- **Edit routes (drag vertices)** — tick it, then drag any lead/contact vertex.
  Right-click a route for a menu (delete a line, etc.).

Hand edits are protected: reloading a project or re-generating asks before discarding
them.

### 6.7 Layers

The **Layers** panel controls what shows on the canvas (visibility + colour) and the
**GDS layer number** each kind exports to. Contacts, leads and the pad landing rects
are one single-metal layer, so **pads export on the contact layer (7)** by default;
you can split them again by reassigning a layer number here.

### 6.8 Alignment layer (for registration)

The collapsed **Alignment Layer** section turns the chip's own features into a GDS
registration reference (**layer 63**), so the litho tool can align the pattern to the
real substrate:

1. Set a **Threshold** (blank = automatic) and choose **bright** or **dark** features.
2. **Generate from image** outlines the substrate grid / pads / marks (whole frame or
   just the current view).
3. Tick **Also add local marks around each device** to place cross fiducials around
   every device on export.

The same section holds **Export one file per device (for separate exposure / local
alignment)**. With it on, export writes `<name>_dev1.gds`, `<name>_dev2.gds`, … instead
of one file — so the litho tool exposes each device separately and re-registers it to
its *own* local marks, which bounds placement error to those marks rather than to the
whole field. Turn the local marks on as well, or the slices carry no fiducials to
register to.

### 6.9 Pad array

The **Pad Array** section (collapsed) lays down a regular grid of square contact pads —
the pre-patterned landing grid that devices route to. Use it when the chip has no pads
yet and you are designing them alongside the devices.

| Field | Meaning |
|---|---|
| **Rows** / **Columns** | Grid size. |
| **Pad size** (µm) | The side of each square pad (default 150). |
| **Gap** (µm) | Edge-to-edge spacing between pads (default 100), so the centre-to-centre pitch is 250. |
| **Omit centre pad (odd rows/cols)** | Leave the middle cell empty. |

**Generate array** builds the grid at the current scale, centred on the view, and draws
it as an overlay; **Clear** removes it. It exports on the **contact layer (7)** with the
device metal — and can be exported on its own, with no device placed.

**Omit centre pad** is for the common layout where the device sits in the middle and the
pads ring it:

```
(0,0) (0,1) (0,2)
(1,0)   .   (1,2)      3 x 3 with the centre omitted = 8 pads
(2,0) (2,1) (2,2)
```

Two things worth knowing. The hole does **not** re-flow the grid — every surviving pad
keeps the position it had in the full array, so punching a hole never shifts pads a
device is already routed to. And it needs an **odd** row *and* column count: a 4×4 has
no single centre cell, so the tab refuses with a message rather than silently dropping
one of the four middle pads, and your existing array is left untouched.

### 6.10 Export and save

- **Export GDS** (in the Run Strip) — writes a layered GDS of every placed device,
  plus the alignment layer if you made one. You can export the alignment layer alone,
  with no device.
- **The shorted-terminal check runs first.** If any device has terminals that are already
  connected to each other, you get a warning listing them before anything is written, and
  you choose whether to continue. It warns rather than blocks, because **Force** routes
  deliberately produce touching leads for you to hand-correct. A clean design is never
  interrupted.
- **A terminal map is written next to the GDS** as `<name>.terminals.json`: one record per
  terminal with its role (`I+`, `V1-`, …, where known), the pad it lands on, and absolute
  µm coordinates. Keep it with the GDS — it is what tells you, at the probe station weeks
  later, which of eight identical pads is the current source. Devices are numbered in the
  same order as the sliced files, so device 3 here is `<name>_dev3.gds` there.
- **Save project… / Open project…** — a `.adproj` stores the whole session (frame,
  devices, hand edits, scale). **Loading a project redraws the saved geometry; it
  never re-routes**, so your corrections come back exactly as you left them.

### 6.11 Scan & Stitch (whole wafer)

**Scan…** opens the multi-site scan — move the stage across the wafer, detect at each
site, and stitch the results. Set the site grid, calibrate the stage-to-camera
rotation, and run.

### 6.12 Keys over the view

| Key | Action |
|---|---|
| **G** | Generate the picked target |
| **F** | Fit the view |
| **+ / −** | Zoom in / out |
| **Enter / double-click** | Close the drawn shape |
| **Del** | Clear the current pick |
| **Ctrl+S** | Save the project |
| **Ctrl+O** | Open a project |
| **Ctrl+E** | Export GDS |
| **Esc** | Cancel drawing / measuring |
| **W A S D / arrows** | Pan the view |
| **Mouse wheel** | Zoom (or pan, in touchpad mode) |

**Del** clears the *current pick* — the fitted-but-not-yet-routed target. It deliberately
does **not** remove devices you have already placed: there is no undo, so removing a
committed device stays behind **Clear all** and the right-click menu.

The **Help** button on the toolbar lists these plus the navigation keys.

---

## 7. CONSOLE tab

The scrolling log of everything the app and rig reported — routing messages, errors,
export results. If something is refused (a shape that will not fit, a route that will
not clear), the reason appears here and on the status chip.

---

## 8. Parameter quick reference

Sizes are in **µm**; blank means *auto-fit* unless noted.

| Field | Meaning |
|---|---|
| **Wire width** | Width of each electrode wire / contact. |
| **Gap** | Minimum gap between adjacent leads. On a rectangle bar it also sets the voltage-tap spacing. |
| **Pad overhang** | How far a lead overshoots onto its pad. |
| **Lead widen** | Factor a lead widens toward its pad (× wire width). |
| **N electrodes** | Contacts for the N-term FET / rectangle bar. |
| **Hall pairs** | Transverse voltage-probe pairs on the etched Hall bar. |
| **Shape length / width** | Channel dimensions of the etched shape. Pin both = exact or refused. |
| **Shape aspect** | L/W used when a dimension is auto-fitted (≥ 3 recommended). |
| **Arm length / width** | Hall-bar voltage-arm dimensions / cross arm width. |
| **Channel width** | Etched channel width under a plain FET's contacts. |
| **Neck width / length** | The nanoribbon's constriction. |
| **Outer / Inner radius, Slot angle** | The Corbino disc. |
| **Edge clearance** | Clearance the etched shape keeps to the flake edge. |
| **Min feature** | Smallest channel/arm width allowed; narrower is refused. |
| **Rotation** | Rotate the whole electrode pattern. |
| **Pad thresh** | Brightness threshold for detecting contact pads. |
| **Timeout** | Per-flake routing time budget. |

---

## 9. Tips & troubleshooting

- **"No contact pads detected."** The router needs bright contact pads near the flake.
  Lower **Pad thresh**, or (deliberately off by default) enable virtual pads in
  **Settings…** to synthesise pads — note they are not real pads on the chip.
- **A shape is refused as "not triangular enough" / "over bare substrate."** The flake
  is too irregular for that etched shape at that size. Draw the shape by hand, choose
  a smaller size, or use **Force**.
- **The device came out smaller than expected.** You pinned a dimension the flake
  could not host at full size; a bar that fits along the longest edge is used. Give a
  blank size to auto-fit, or pick a bigger flake.
- **"Flake too small for non-overlapping Hall contacts" / "Hall contacts would overlap
  on this flake."** A Hall bar needs six contacts that all stay clear of one another; on
  this flake there is no depth that keeps them apart. Pick a larger or more elongated
  flake, or reduce **Wire width** / **Gap**. This is a refusal on purpose — the
  alternative is a device whose probe pairs are shorted together before you measure it.
- **"Omit centre pad" did nothing / was refused.** It needs an **odd** number of rows
  *and* columns. A 4×4 grid has no single middle cell, so it refuses rather than guess
  which of the four centre pads to drop.
- **Resist-coated chips.** Detection is tuned for bare SiO₂/Si; a photoresist overlayer
  collapses flake contrast and the detector may find nothing. Image and align on the
  **bare** chip first (see the alignment layer and `docs/resist_contrast.md`).
- **Nothing routes on a crowded layout.** Try **Force**, or move pads apart — the
  clean router needs room between leads.

---

*Questions the manual does not answer belong in the CONSOLE log (it records the exact
refusal reason) or in `README.md` / `CLAUDE.md`.*
