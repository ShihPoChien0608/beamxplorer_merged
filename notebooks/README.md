# AutoDraw notebook bench

A **Jupyter front-end** for this app's auto-lithography pipeline —
**scan → recognize → auto-route → place → expose** — that runs headless against an in-process simulator
(no rig, no Tk GUI) and renders every stage inline. Everything drives the **merged `beamxplorer`
package** (client + `autorun` whole-chip API + the vendored `beamxplorer.electrodes` engine,
including the DL recogniser). Only the labeled dataset review reaches into the `auto_pattern` dev
repo, because the `label_dataset` + `review_dataset.py` GUI live only there.

## Notebooks
- **`03_scan.ipynb`** — **standalone scanning bench** (run while you do other work): drive
  `stitch_scan` over a stage grid with a live per-tile log, view the stitched mosaic + a
  stitch-quality monitor, and **save `mosaic.png` + `mosaic.json`** (pixel→stage transform) so
  recognition/routing can ingest it later via `nb.load_mosaic(dir)`. Focus OFF, tile/register
  failures skipped, and it falls back to calibration-anchored placement if the machine's live view
  doesn't refresh — leave the machine GUI open only as a passive monitor.
- **`02_dataset_review.ipynb`** — **review the labeled dataset first**: class balance, sample-crop
  montages, mask quality, the target-vs-contamination feature separation, and a readiness verdict.
  Ends by launching the `auto_pattern/tools/review_dataset.py` Tk relabeler (headless-safe
  `launch_review_gui()`). Reads `auto_pattern/samples/data base/label_dataset/`.
- **`01_pipeline_bench.ipynb`** — the end-to-end bench: connect → scan → mosaic → recognize +
  auto-route + place in one **gated** (dry-run) `run_chip` call → inline overlays → the auto-skip
  reasons (the "reduce manual reroute" contract) → headless re-route with different params →
  v1/v2/**DL** recognition compare → passive `collect_dataset`.
- **`04_expose.ipynb`** — the **gated commit step**: scan → route → place → **EXPOSE**. On the sim it
  runs the full chain end-to-end (`slice`+`expose` simulated, no hardware); on the rig it is
  hard-gated (`CONFIRM_FIRE` defaults off), prefers firing from the **GUI `Expose!`** (API `expose`
  freezes the camera ~10–13 s/field), and uses the placement-API-free `loadDesign`+`translateDesign`
  path on `2607_1s` firmware (which lacks `getPlacementInfo`).

**Suggested flow:** `03_scan` (build/save a mosaic) → `02_dataset_review` (label check) →
`01_pipeline_bench` (recognize + route, dry-run inspect) → `04_expose` (commit).

## Run it

Jupyter is installed in the **auto_pattern `.venv`** (it has numpy/scipy/skimage/pillow/matplotlib/
cv2). Launch from that interpreter, from this folder:

```bat
cd C:\Users\Nanyte\Desktop\beamxplorer_merged\notebooks
C:\Users\Nanyte\Desktop\auto_pattern\.venv\Scripts\jupyter-lab.exe
```

Open a notebook and **Run All**. No `PYTHONPATH` needed — the first cell calls
`nb_helpers.bootstrap()`, which puts this merged package on `sys.path` and locates the auto_pattern
repo (override with `AUTO_PATTERN_DIR` if it lives elsewhere).

Re-execute headlessly (embeds outputs):

```bash
AUTO_PATTERN_DIR="C:/Users/Nanyte/Desktop/auto_pattern" \
../../auto_pattern/.venv/Scripts/python.exe -m jupyter nbconvert \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 01_pipeline_bench.ipynb
```

## What imports what
- **`beamxplorer`** (this merged app) — `BeamXplorer` client, `autodraw` (grab/microns/place),
  `autorun` (`stitch_scan`, `build_chip_plan`, `select_devices`, `run_chip`, `collect_dataset`),
  and `beamxplorer.electrodes.recognizer` (`segment_flake`, `method='v1'|'v2'|'dl'`; `dl` = grabcut
  today, drop in an ONNX/SAM checkpoint later).
- **auto_pattern** — only the dataset review: the `label_dataset` folder + the `review_dataset.py`
  GUI, reached by path (not imported).

## `nb_helpers.py`
`bootstrap()` (path setup), `start_sim()` (the position-aware big-chip SimServer fixture, **inlined**
here over `beamxplorer.gui.simserver` — no `examples/` dependency), `save_mosaic`/`load_mosaic`,
`find_label_dataset`/`load_dataset`/`montage`, and the inline overlays.

## To drive a real rig
In `03_scan.ipynb` / `01_pipeline_bench.ipynb` set `USE_SIM = False`, set `PORT`, and use the
`phase1_calib.json` here (already present; the camera↔stage matrix `M`). Emission stays gated
(`dry_run=True`) — fire from the GUI **Expose!** / Job Queue.

`_out/` (demo dataset + saved scans) is git-ignored.
