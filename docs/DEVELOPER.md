# BeamXplorer — Developer Manual

How to **change** this codebase: the data contracts you must honour, and the recipes for
the extensions people actually make (a new etched shape, a new metal pattern, a new GUI
section, a new check).

### Read this alongside `CLAUDE.md`, not instead of it

The division is deliberate, and worth respecting when you add to either file:

| Document | Answers |
|---|---|
| **`CLAUDE.md`** | *Why is it like this, and what will bite me?* Environment traps, ratified decisions, gotchas, the stand-alone invariant, measured benchmark numbers. |
| **this file** | *How do I add or change something?* Contracts, extension points, recipes. |
| **`docs/MANUAL.md`** | *How do I operate it?* The GUI workflow, for operators. |
| **`README.md`** | Install, launchers, CLI. |

**Do not copy facts between them.** This repo's two worst incidents were both duplicated
documentation drifting out of sync (and its worst *code* incident was a 1294-line
duplicated generator — see `CLAUDE.md`). Where this file needs a rule from `CLAUDE.md` it
links to it rather than restating it.

---

## 1. Layout

```
beamxplorer/
  client.py transport.py types.py errors.py   API client -- DEPENDENCY-FREE, keep it so
  gui/                                        Tk cockpit (CONTROL / QUEUE / AUTODRAW / CONSOLE)
  electrodes/                                 THE engine -- the only copy
  autodraw.py autorun.py _gdswrite.py         px->um, multi-site, pure-Python GDS
  prefs.py project.py errorlog.py             per-user params, .adproj, on-disk error log
recognize.py                                  FRONT-END over the engine (loading, GUI, CLI)
```

Two structural rules, both load-bearing:

- **`beamxplorer/electrodes/` is the only copy of the engine.** `recognize.py` re-exports
  its names — `recognize.generate_electrode_polys is generate.generate_electrode_polys`.
- **`import beamxplorer` must not pull in numpy/cv2/torch.** The client layer is
  deliberately dependency-free; the engine's deps live behind the `autodraw` extra.

Engine modules import each other **relatively** (`from . import census`). An absolute
`import census` resolves on a developer's box and raises `ModuleNotFoundError` on a
user's. `tests/test_standalone.py` enforces this two ways and derives its forbidden list
from the engine directory — so **a new engine module is automatically covered**. Reach the
engine from outside as `beamxplorer.electrodes.<mod>`; that form is fine.

---

## 2. The contracts

### 2.1 Coordinates

**`[x, y] == [col, row]`, 0-based.** Polygons are `Nx2`, and the last vertex implicitly
closes to the first — do not repeat it. Engine output is **pixels**; px→µm→GDS is a
separate layer (`autodraw.py`, `gdsexport.py`).

### 2.2 The generator result

`generate_electrode_polys(source, v, pattern=..., **kw)` returns one dict:

| Key | Meaning |
|---|---|
| `contacts` | The electrode pads ON the flake, one per terminal. |
| `leads` | The routed wire from each contact out to its pad. |
| `pads` | The pad landing rectangles, **inflated** by `overhang_px`. |
| `roles` | What each terminal *is* (`"I+"`, `"V1-"`, `"I1"`…), or `None` where unknown. |
| `used` | Indices into the caller's `pads` list, one per terminal. |
| `etch` | Etch polygons (empty for the plain metal patterns). |
| `msg` | `""` on success; the refusal reason otherwise. |

> **`pads` is overloaded, and the two meanings are not interchangeable.** In this dict it
> is the landing *rectangles*. On the cockpit's per-device namespace, `pads` is the list of
> detected `Pad` **objects** and the rectangles live in `padrects`. Use
> `drc.pad_rects(result)`, which resolves it by form — reading `pads` off a namespace hands
> geometry code a `Pad` and dies deep inside a `float()`.

Fill `roles` only where the generator genuinely knows: the etched fitters tag each contact
`current`/`voltage`, and `_gen_hall` knows its own six terminals. Emit `None` rather than a
guess — a role is read at the probe station, months later, against a fabricated chip.

**These four lists are index-aligned:** `contacts[i]`, `leads[i]`, `pads[i]` and `used[i]`
are all terminal `i`. Everything downstream relies on it — `drc.py` exempts same-index
pairs on exactly this basis. If you write a generator, preserve the alignment.

**An empty `leads` means refusal, and `msg` says why.** Refusing is a first-class outcome
here, not an error path: see *no silent fudging* in `CLAUDE.md`.

### 2.3 The process profile (µm)

`electrodes/process.py` holds the numbers that describe *how you fabricate* — wire, gap,
overhang, min feature, edge clearance, pad size/pitch, and the lift-off minimum gap — as
one named, serialisable `ProcessProfile`. It is **microns only**, because those are
physical facts independent of magnification, and it converts to pixels in exactly one
place:

```python
prof = ProcessProfile.load("405nm_liftoff.json")
kw   = prof.resolve(ppu)            # {wire_px, gap_px, overhang_px, wide_mult}
sp   = prof.shape_params(ppu)       # {min_width, margin} -- blanks omitted, never sent as 0
```

`resolve()` deliberately applies the same floors the AutoDraw tab always has
(`wire_px >= 0.5`, `gap_px >= 1.0`), and a test pins the two together. **Two conversion
paths that disagree is the bug this module exists to prevent** — you would design against
one set of numbers and fabricate with another.

`liftoff_min_gap_um` is what turns `drc.check_device` from *"is this a hard short?"* into
*"will this survive lift-off?"*. It defaults to **0.0** and the cockpit's profile defaults
to `None`, so adopting a profile changes nothing until you set one — raising it flags
designs a hard-short check passes, and that has to be a deliberate act by someone who
knows their process.

`from_dict` **rejects** unknown keys rather than ignoring them: a typo'd key would
otherwise leave the real value at its default, and you would fabricate against a number
you thought you had changed.

### 2.4 The image source

The engine never takes a full array. It takes a **source** with `.shape` and
`.region(x0, x1, y0, y1, step=1)`, so a 129 MP wafer map is read in windows
(`electrodes/imsource.py`: `open_source`, `ArraySource`, `BmpMemmapSource`). Anything
duck-typed to those two members works — test doubles in the suite are ~4 lines.

### 2.5 The etch-shape fitter

A fitter takes the triangle and a context and returns:

```python
{"protect": [keep_poly, ...],                    # material to KEEP; everything else etches
 "contacts": [{"anchor": (x, y), "outDir": (dx, dy)}, ...],   # where leads attach and leave
 ...}                                            # shape-specific extras (L, W, center, dir)
```

or `None` if it does not fit. Returning `None` is how a shape refuses.

---

## 3. Recipes

### 3.1 Add an etched device shape

The registry hook is real — `hallbar` goes through it like every other shape, which is the
proof it is not a special case.

1. **Write the fitter** in `electrodes/hallbar.py`: `fit_<shape>_in_triangle(v, *, ...)`
   returning the dict above, or `None`. Fit it **exactly** inside the flake — use
   `_all_inside`, and note `CLAUDE.md`'s warning about the margin bug that made shapes
   ~17% too long.
2. **Write the adapter** in `generate.py`: `_shape_<name>(v, ctx)` unpacking `ctx["params"]`
   / `ctx["margin"]` / `ctx["channel_w"]` etc. and calling the fitter.
3. **Register it** in `ETCH_SHAPES`:

   ```python
   "myshape": {"fit": _shape_myshape, "label": "my shape", "hard": True, "convex": True,
               "fail": "flake too small for a my-shape (say what would help)"},
   ```

   `hard` = a failed fit is refused rather than downgraded. `convex` = the shape is convex,
   so the cheap containment proxy is valid. `aim` / `lead_clear_keep` are opt-in hooks
   (`corbino` uses both).
4. **Offer it in the GUI**: add one line to `ELECTRODE_PATTERNS` in `recognize.py`. This is
   not optional — `_check_pattern_registry()` asserts **at import** that the GUI list and
   `ETCH_SHAPES` agree, and it will fail loudly. The AutoDraw selector is built *from* the
   registry, so no tab edit is needed.
5. **Test it.** `tests/test_etch_shapes.py` is the pattern; `tests/test_drc.py` picks the
   new shape up automatically (it parametrises over `ETCH_SHAPES`).

### 3.2 Add a metal (non-etched) pattern

1. Write `_gen_<name>(v, pads, wire_px, gap_px, overhang_px, wide_mult, ...)` in
   `generate.py`, returning the §2.2 dict. Use `_assign_star` for pad matching and
   `_route_avoiding_pads` for routing rather than rolling your own.
2. Add it to the dispatch table in `generate_electrode_polys`:
   `{"fet3": _gen_fet3, "fet2": _gen_fet2, "hall": _gen_hall, "fetn": _gen_fetn}`.
3. Add it to `ELECTRODE_PATTERNS` (see above — the registry guard applies here too).
4. If it needs pad seeding for virtual pads, extend the `pattern == "hall"` branch of the
   seed-spec builder in `generate.py`, which returns `(anchor, outDir)` pairs only.

> **Contacts must not touch each other.** Two contacts that meet inside the flake short
> their terminals, and a shorted device routes, exports and fabricates without complaint.
> Cap your geometry so they cannot, and refuse when they would — `_gen_hall` is the worked
> example, and `tests/test_drc.py` will fail your pattern if you get this wrong.

### 3.3 Add a GUI section

Sections live on the AutoDraw tab's rails as collapsibles:

```python
sec = self._collapsible(parent, "My Section", "one-line description", expanded=False)
sec.pack(fill="x", pady=(T.PAD_L, 0))
self._my_field = W.LabeledField(sec.body, "Rows", unit="µm", width=8, initial="3")
self._my_field.pack(fill="x")
```

Three rules that are enforced by tests:

- **Never `bind_all`.** WASD jogs the *stage* on CONTROL and pans the *view* on AutoDraw; a
  global binding lets a keystroke aimed at one tab drive the rig. Bind per widget.
- **Watch the width budget.** `tests/test_gui_layout.py` compares `winfo_reqwidth/reqheight`
  against the allocation per tab and size. Tk does not clip loudly — an overflowing frame
  is simply cut off with no scrollbar and no error. CONTROL is especially tight.
- **Keep the safety strip out of a scrolling rail** (`tests/test_control_tab.py` fails
  otherwise): a STOP you have to scroll to find is not a STOP.

For headless testing of any of it, see `CLAUDE.md`'s *Headless Tk testing* — in particular,
never trigger a real `messagebox`, and never call `mainloop`.

### 3.4 Add a check

The checks are deliberately separate from the code they police:

| Check | Lives in | Catches |
|---|---|---|
| Stand-alone invariant | `tests/test_standalone.py` | An engine module reaching outside the package. |
| Pattern registry | `recognize._check_pattern_registry` | The GUI and engine disagreeing about patterns. |
| Device DRC | `electrodes/drc.py` | A device shorting its own terminals. |
| Golden geometry | `electrodes/golden.py` | Generated geometry changing by accident. |
| Layout budget | `tests/test_gui_layout.py` | A tab that silently does not fit. |

The DRC runs in three places: inside `_gen_hall` (refuse before routing), inside
`recognize._diagnose_collisions` (explain a failure), and at **GDS export**, which warns
and asks rather than blocking — `Force` deliberately emits touching leads, so a hard
refusal there would train people to route around the check.

#### If you change deterministic geometry, expect the golden corpus to fail

`tests/test_golden_geometry.py` pins a fixed corpus of (pattern, triangle) cases to
fingerprints in `tests/data/golden_geometry.json`. **A failure is not automatically a bug**
— it says the geometry moved, and asks you to confirm that was intended:

```bash
BX_UPDATE_GOLDEN=1 python -m pytest tests/test_golden_geometry.py
```

then commit the diff, which becomes a readable record of what your change did to every
pattern. Records carry terminal counts, roles, vertex count and bounding box alongside the
hash, so a failure says *"hall/equilateral: contacts 6 -> 4"* rather than *"sha mismatch"*.

Two rules for the corpus itself. The triangles are **literal**, never drawn from a seeded
RNG — a change in numpy's random stream would silently redefine what is being tested. And
the corpus runs with the routing timeout **disabled**, because a deadline makes the result
depend on how busy the machine is. A new etch shape joins the corpus automatically and
fails until it is recorded; an unrecorded pattern is an unwatched one.

`drc.check_device(result, clearance=0.0)` is pure geometry over a §2.2 dict and returns
`Violation(kind, i, j, point, desc)` records. Pass the process min-gap as `clearance` to ask
"will this survive lift-off?" rather than only "is this a hard short?".

---

## 4. Environment and tests

The full rules — which venv, why `.venv` must not be deleted, and the conda side-by-side
setup for a non-`Nanyte` profile — are in `CLAUDE.md`. In short, on this profile:

```bash
PYTHONIOENCODING=utf-8 <bx python> -m pytest tests/ -q
```

Three things that will waste your afternoon if you do not know them:

- **Do not run `compileall` (or anything writing `__pycache__`) while the suite runs.** A
  half-written `.pyc` makes `test_standalone`'s subprocess check fail and looks exactly
  like a real invariant violation.
- **Some layout tests skip when the window manager cannot supply the size** (e.g.
  1920×1080). A green suite does not prove the 1080p guard ran — check for `s` in the
  output when layout is what you changed.
- **There is no linter, and none is wanted.** `compileall` plus the suite is the check.

Working in a git worktree, `import beamxplorer` can silently resolve to the **main**
checkout via the editable-install finder. Print `beamxplorer.__file__` before believing any
measurement taken from a script outside the tree.

---

## 5. Before you change deterministic geometry

The engine core is a port of a MATLAB tool (`dev/Autodraw`), and pad/assignment/routing
geometry is expected to match it. The reference (`auto_pattern`) is **frozen** and reachable
only from the rig profile. So:

- Check the MATLAB semantics before "fixing" geometry that looks wrong.
- If you cannot reach the reference, say so in the code rather than implying you checked —
  `_gen_hall`'s contact-depth comment is the worked example.
- Batch *detectors* are intentionally behavioural, not bit-exact; small count drift there
  is expected, and geometry is not.

`CLAUDE.md`'s **Ratified decisions** list exists because each item looks like a bug to a
fresh reader and is deliberate. Read it before you "fix" one of them.

---

## 6. Measuring

Re-run a harness instead of arguing from memory — `tools/` holds `detect_benchmark.py`,
`pad_benchmark.py` and `imageops_parity.py`. Test images: the bundled
`beamxplorer/electrodes/data/sample_chip.bmp`, and the real ~129 MP maps under
auto_pattern's `samples/data base/` (load cropped, never full-frame). Check
`cv2_backend_status()` before trusting a timing number — a stale venv silently falls back
to the scipy path and every measurement shifts.
