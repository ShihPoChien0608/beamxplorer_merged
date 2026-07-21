# Detecting flakes on a resist-coated chip

**Status:** design note, not implemented. Written 2026-07-21 from a literature survey.
**Problem owner:** detection path (`electrodes/recognize` v2, `scan.find_targets`) + `coordmap`.

Every claim below is marked **[S]** (supported by a cited source) or **[I]** (inference from the
physics/engineering, plausible but unverified). The distinction is load-bearing — several of the
attractive options are **[I]** only, and one of them (§4, FQM) carries chemistry risk that no
source we found actually retires.

## The problem

The real fab flow spin-coats photoresist (or PMMA) onto the chip **before** the alignment/detection
imaging step. The resist overlayer collapses the optical contrast of the target flake against the
substrate, and the detector — which is tuned for bare SiO2/Si — finds nothing, or finds debris.

This is not a thresholding bug. Do not try to fix it by turning up CLAHE.

## Why it happens, and why that is good news

Flake contrast on SiO2/Si is a **thin-film interference** effect, not absorption: the flake perturbs
a Fabry-Perot stack. Monolayer graphene tops out at **~12% contrast**, maximised near **90 nm** SiO2,
and Blake et al. show that **monochromatic illumination isolates graphene at *any* oxide thickness**
— white light is what fails at non-standard thicknesses. **[S]**

Replacing the ambient above the flake (air, n=1) with resist (n~1.5-1.6) reduces the top-interface
index step and changes the phase budget. So the contrast does not simply attenuate — it **moves to a
different (wavelength, SiO2 thickness, resist thickness) optimum, and can pass through zero.** **[I]**

Two consequences, and the second is the useful one:

- **"The flake disappeared" is usually "you are parked on a contrast null for your illumination."**
  The signal is still there. **[I]**
- **A resist layer at the *right* thickness makes contrast better, not worse.** Teo et al. state
  outright that coating a resist layer of optimum thickness is an effective way to *enhance* graphene
  contrast, and used it to see graphene on substrates where it is otherwise invisible. **[S]**

So the resist is a free parameter to be solved for, not an obstacle to be endured.

Two practical warnings that follow from the same physics **[I]**:

- A few-hundred-nm to ~1 um resist with n~1.6 has a free spectral range of tens of nm in the visible,
  so contrast **oscillates rapidly** with wavelength and thickness. **Spin-speed reproducibility
  becomes a detection-critical process parameter**, and edge-bead/radial thickness variation gives
  position-dependent contrast across one chip.
- Resist is **planarising**. For a ~1 nm flake the resist top surface is flat, so any modality that
  reads *surface topography* loses its signal. Interference (bright-field) survives; DIC and
  darkfield do not.

## Recommendation, ranked

### Tier 1 — software and process only, no new microscope

**1. Pre-scan bare, register with fiducials, replay in chip coordinates. This is the answer.**

Detect on the bare chip -> store flake geometry in **mark-defined chip coordinates** -> spin resist
-> re-image **only the marks** -> refit an affine transform -> replay the stored geometry.

The evidence for this is not subtle: **no published autonomous 2D-fab pipeline detects flakes
through resist.** Masubuchi 2018, Uslu 2024, Li 2025 and Qumus 2026 all detect on bare substrate and
carry coordinates forward — Masubuchi's system explicitly records positions to a database, then acts
from the database later. **[S]** That is strong negative evidence: through-resist detection is not
the accepted solution, and we should not make it our primary path.

Marks survive resist far better than flakes do. Cr/Au marks under SiO2+PMMA lose only **~16% of
backscattered-electron signal contrast at 30 keV** (10% from the SiO2, 6% from the PMMA), and gold
mark contrast is **1.64 vs <=0.08 for an etched Si/SiO2 topography step** — a heavy-metal mark is
~20x the contrast of a step, and resist barely touches it. **[S]** Optically the margin is wider
still: a 60 nm Au cross is tens-of-percent reflectance contrast against a flake's ~10%. **[I]**

Registration accuracy is not the bottleneck. EBL with automatic mark detection gives **50-100 nm**
overlay routinely and **sub-20 nm** with care; the Heidelberg MLA150 maskless writer specifies
**better than 200 nm**. **[S]** Device tolerance here is ~1 um, so registration error is one to two
orders of magnitude below what matters. **Flake detection is the bottleneck; registration is not.**

Mark design, for whoever implements it:

| Choice | Why |
|---|---|
| Cr/Au crosses, >=60 nm Au | high-Z for EBL BSE **[S]**, high reflectance for optical **[I]** |
| >=3 marks, non-collinear, spanning the field | enough to fit a full affine (translation, rotation, two scales, shear) rather than a rigid transform **[I]** |
| a 4th mark | gives a **residual** to validate the fit against, instead of trusting it **[I]** |
| asymmetric or coded marks | kills the 90 deg / 180 deg lock-in ambiguity **[I]** |

Two rules to carry over from existing repo discipline:

- **Re-image the marks after coating and refit.** Do not assume the chip returned to the stage
  identically.
- **Store flake geometry in chip coordinates defined by the marks, never in stage coordinates.**

**This codebase is unusually well positioned for it.** `coordmap` already has `detect_crosses`,
`fit_grid` -> `GridMap`, and `scan_chip`; `fit_grid` already carries `_MAX_RESIDUAL_FRAC = 0.05`
with the "prefer refusing" philosophy that exists because `detect_crosses` once returned a
confidently wrong 29x26 lattice at 24 px residual. **Extend exactly that guard to the post-coat
refit: refuse to route rather than route through a bad transform.** The failure being prevented is
identical in kind — chip-relative coordinates that are wrong but silent, discovered only after the
sample is unmounted, when re-finding the device is impossible.

**2. Replace global Otsu with flat-field + modal-background per-channel contrast.**

Uslu et al. publish the recipe **[S]**:

1. dark-count subtraction per RGB channel;
2. divide pixel-wise by a **flat-field image of bare Si/SiO2**, times that channel's mean
   (acquire the flatfield once per substrate batch);
3. 5x5 median blur;
4. per-channel contrast `C(x,y) = (I(x,y) - I_bg) / I_bg`, where **`I_bg` is the histogram *mode***
   (i.e. the substrate), which the authors state makes detection "independent of lighting
   conditions";
5. optionally, a 3-D Gaussian mixture in RGB-contrast space, one Gaussian per layer count, classified
   by Mahalanobis distance with a ~5 sigma background reject.

Reported performance: few-layer graphene AR50 88-89%, WSe2 67-81%, reliability much higher for
flakes >100 um^2, and **monolayer hBN still unreliable** from tape-residue false positives. **[S]**

Why this specifically, for us **[I]**: our path is CLAHE + Otsu/adaptive threshold + watershed +
RANSAC. Spin coating leaves a **slow, large-amplitude background gradient**. A global threshold
fights it, and CLAHE at small tile sizes will *manufacture* false edges from it. Flat-fielding plus
modal-background normalisation is precisely the correction for that failure mode. If CLAHE is kept
at all, it should run **after** flat-fielding, with a large tile and a low clip limit.

This is the highest value-per-effort software change in the note, it needs no hardware, and **it
improves bare-chip detection too** — so it can land and be measured independently of any resist work.

**3. Build a transfer-matrix contrast calculator (air / resist / flake / SiO2 / Si).**

Sweep resist thickness x wavelength and answer three questions: which RGB channel (or filter) to
detect on for our actual recipe; whether our current resist thickness sits on a contrast null; and
**what resist thickness to spin to sit on a contrast maximum**.

Menon et al. publish code for exactly this, and their framework already includes source spectrum,
oblique incidence and **detector spectral response** — i.e. it models a real camera, not an
idealised monochromator. **[S]** Start there rather than deriving Fresnel from scratch.

**4. Synthesise resist-coated training images from the model above, fine-tune a detector.**

MaskTerial reports a synthetic data generator plus adaptation to a new material from **5-10 images**,
and specifically claims significant improvement **on low-contrast materials such as hBN**. **[I]**
The opening is to render synthetic resist-coated flakes from the §3 model and fine-tune on those.
**Verify first whether MaskTerial's generator is physics-driven or purely appearance-driven** — the
whole idea rests on that and we did not confirm it.

### Tier 2 — cheap hardware, high payoff

**5. Narrowband illumination: a 10-20 nm bandpass filter wheel, or a multi-LED source.**

Blake et al. is the anchor: monochromatic illumination isolates graphene at any oxide thickness
**[S]**; a resist overlayer just moves the optimum **[I]**. Note the subtlety that argues against
doing this purely in software: **a Bayer camera's RGB channels are ~80-100 nm wide, which averages
over the resist's fast spectral oscillation and washes the contrast out.** A real bandpass will beat
any RGB channel arithmetic. **[I]** Best contrast-per-dollar in the list.

**6. Red-light imaging through resist (R60-type sharp-cut filter).**

Shi et al. image and align **through 500 nm of AZ1500** using the red component, and expose with the
blue component — reaching 1-2 um features, ~2 um electrodes, ~0.7 um gaps. **[S]** So a coated chip
*can* be looked at without fogging DNQ-novolak resist. Caveat: red is often not the contrast optimum
for graphene on 300 nm SiO2 (green is), so this trades contrast for resist safety. **[I]** Useful at
minimum for imaging the marks in step 1.

### Tier 3 — real investment, only if Tiers 1-2 fail

**7. Fluorescence quenching microscopy with a dye-doped resist.** The one modality with a published
claim of compatibility with photolithography **and** e-beam resist materials; contrast is
substrate-independent rather than interference-limited, so it sidesteps the whole problem. **[S]**
The move is to dope the actual resist with a fluorophore, making the resist the contrast mechanism.
**Risk: no source we found verifies that a dye leaves a modern e-beam resist's lithographic
performance intact. [I]** Highest upside, highest chemistry risk. Also near-field and largely
thickness-insensitive, so it finds flakes but counts layers poorly. **[I]**

**8. Wide-field hyperspectral reflectance imaging.** Physically the correct answer — fit resist
thickness and flake thickness **per pixel** against the §3 model, which also self-corrects the spin
non-uniformity of §2. Reported: full spatial-spectral cube in seconds, 300x300 um^2 field, ~1 um
resolution, 200-1100 nm selectable. **[S]** Blockers are cost and whole-chip throughput.

**9. Wide-field PL imaging.** TMDs only (no bandgap PL for graphene or hBN), and only if the
excitation does not expose the resist — plausible for PMMA, not for DNQ-novolak. **[I]**

### Do not pursue

| Modality | Why not |
|---|---|
| UV imaging | resists are engineered to absorb at 365-436 nm (PMMA at DUV): you would expose the chip and see nothing **[I]** |
| DIC / Nomarski, darkfield | both read surface topography, which the resist planarises away; the resist's own thickness gradient adds a large spurious background **[I]** |
| Raman mapping *for detection* | orders of magnitude too slow for a whole chip, polymer Raman/fluorescence background, and the 532 nm laser risks exposing the resist. Keep it for bare-chip confirmation. **[S/I]** |

The DIC/darkfield row is **[I]** — we found no 2D-material-under-resist study that tests it. If the
scope has a DIC slider it is a free 30-minute experiment, and worth doing before dismissing.

## Known gap: there is no resist-coated dataset

Every public dataset we located is bare-substrate: 2DMatGMM (FLG 1787 images, WSe2 512, plus 8
datasets over FLG/WSe2/MoSe2/CrI3/1T-TaS2/hBN), and a 7454-image segmentation set (4942 graphene,
2512 MoS2). **[S]** **We found no published dataset of resist-coated flake images. [I]**

If one is needed, the pre-scan workflow of §1 generates it for free: photograph the same chip **bare
and coated**, register the pair through the marks, and the bare-frame detection *is* the ground-truth
label for the coated frame. That also enables a cheaper trick than retraining — use the bare-frame
detection as a **per-pixel prior** on the coated frame, which turns detection into verification, a
much easier problem. **[I]** A labelled resist-coated set would itself be publishable.

## Suggested order of work

1. §2 flat-field + modal contrast — no hardware, measurable on bare chips today via
   `tools/detect_benchmark.py`, independently useful.
2. §1 affine refit + residual guard in `coordmap`, and a chip-coordinate frame in the `.adproj`
   project format.
3. §3 transfer-matrix calculator in `tools/`, to choose the channel and the resist thickness.
4. Re-measure before believing any of it.

## References

Physics and contrast modelling

- Blake, Hill, Castro Neto, Novoselov, Jiang, Yang, Booth, Geim, "Making graphene visible,"
  Appl. Phys. Lett. 91, 063124 (2007). https://arxiv.org/abs/0705.0259
- Teo, Wang, Chai, Wang et al., "Visibility study of graphene multilayer structures,"
  J. Appl. Phys. 103, 124302 (2008). https://arxiv.org/abs/0806.1306
  **Most directly relevant; only the abstract was retrieved. Pull the full text for the optimum
  resist thickness and index numbers before implementing §3.**
- Menon, Mishra, Antony et al., "Optimising Graphene Visibility in van der Waals Heterostructures,"
  Nanotechnology 30, 395704 (2019). https://arxiv.org/abs/1903.11312 — code published with paper
- Ni, Wang, Yu, Shen et al., "Graphene Thickness Determination Using Reflection and Contrast
  Spectroscopy," Nano Lett. 7, 2758 (2007). https://pubs.acs.org/doi/10.1021/nl071254m
- Lee, Lee, Ryu et al., "Nondestructive thickness determination of polymers based on optical contrast
  of graphene," Appl. Nanosci. 13, 4427 (2023).
  https://link.springer.com/article/10.1007/s13204-022-02710-4
- Yu & Hilke, "Large contrast enhancement of graphene monolayers by angle detection,"
  Appl. Phys. Lett. 95, 151904 (2009). https://arxiv.org/abs/0906.4056

Imaging modalities

- Shi, Taniguchi, Byun, Kurimoto, Yamamoto, Kobayashi, Tsukagoshi, Osada, "Damage-free LED
  lithography for atomically thin 2D material devices," Sci. Rep. 13 (2023).
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9929066/
- Kim, Cote, Kim, Huang, "Visualizing Graphene-Based Sheets by Fluorescence Quenching Microscopy,"
  JACS 132, 260 (2010). https://arxiv.org/abs/0912.2675
- Peng et al., "Wide-field hyperspectral optical microscopy for rapid characterization of
  two-dimensional semiconductors and heterostructures," 2D Mater. 13, 025005 (2026).
  https://iopscience.iop.org/article/10.1088/2053-1583/ae33d0
- Panchal, Yang, Cheng, Hu et al., "Confocal laser scanning microscopy: A tool for rapid optical
  characterization of 2D materials," Commun. Phys. 1, 83 (2018). https://arxiv.org/abs/1804.04420

Workflow and autonomous pipelines

- Masubuchi, Morimoto, Morikawa et al., "Autonomous robotic searching and assembly of two-dimensional
  crystals to build van der Waals superlattices," Nat. Commun. 9, 1413 (2018).
  https://www.nature.com/articles/s41467-018-03723-w — code https://github.com/tdmms/tdmms
- Li, Sherlock, Benderson, Ostrom, Chen, Fujita, Pasupathy, "A Practical Flake Segmentation and
  Indexing Pipeline for Automated 2D Material Stacking" (2025). https://arxiv.org/abs/2509.01826
- Qumus, "Realization of An Embodied AI Quantum Material Experimentalist" (2026).
  https://arxiv.org/abs/2605.18407
- "Fabrication of three-dimensional suspended, interlayered and hierarchical nanostructures by
  accuracy-improved electron beam lithography overlay," Sci. Rep. 7 (2017).
  https://www.nature.com/articles/s41598-017-06833-5
- Heidelberg MLA150 specifications.
  https://wiki.nanofab.ucsb.edu/wiki/Maskless_Aligner_(Heidelberg_MLA150)

Algorithms and datasets

- Uslu, Ouaj, Tebbe, Beschoten, Waldecker et al., "An open-source robust machine learning platform
  for real-time detection and classification of 2D material flakes," Mach. Learn.: Sci. Technol. 5,
  015027 (2024). https://arxiv.org/abs/2306.14845 — code https://github.com/Jaluus/2DMatGMM
- Uslu, Nekrasov, Hermans, Beschoten, Leibe, Waldecker, Stampfer, "MaskTerial: a foundation model for
  automated 2D material flake detection," Digital Discovery 4, 3744 (2025).
  https://arxiv.org/abs/2412.09333
- Masubuchi & Machida et al., "Deep-learning-based image segmentation integrated with optical
  microscopy for automatically searching for two-dimensional materials," npj 2D Mater. Appl. 4, 3
  (2020); "Universal image segmentation for optical identification of 2D materials," Sci. Rep. 11,
  6047 (2021). https://www.nature.com/articles/s41598-021-85159-9
- "Large scale and diverse two-dimensional flake segmentation dataset by general-purpose and
  labor-efficient annotation framework," npj 2D Mater. Appl. (2025).
  https://www.nature.com/articles/s41699-025-00622-9
