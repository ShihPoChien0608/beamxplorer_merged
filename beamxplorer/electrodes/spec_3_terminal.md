# 3-Terminal Electrode Geometry Rules

Rules governing the auto-drawn electrode set (2 parallel + 1 perpendicular)
inside a triangular 2D-material flake. The active region is
**centroid-anchored** and **equidistant**: a single uniform gap `G`
governs all wire-to-wire spacings, and the triangle centroid sits `G/2`
from each of the three nearest wire surfaces.

Let `W = wireWidthPx`, `G = spacingPx` (reinterpreted as the uniform gap,
floored at 1 px), and `sp = W + G` (centre-to-centre spacing).

## Coordinate frame

Work in a `parEdge`-aligned `(u, w)` frame with origin at `e.v1`:

- `u` = coord along `e.dir` (parEdge direction, `v1 → v2`)
- `w` = coord along `parInside = −e.normal` (inward from parEdge)
- `uC = dot(centroid − e.v1, e.dir)`
- `wC = dot(centroid − e.v1, parInside)`
- `perpAxis` = 90° rotation of `parInside`, flipped if needed so it
  points from `perpEdge` into the triangle
- `signPa = sign(dot(perpAxis, e.dir))` (±1) — which direction along
  `e.dir` points *away* from `perpEdge`

## Edge assignment

1. Two parallel wires enter `parEdge`; one perpendicular wire enters
   `perpEdge` (a different edge).
2. Perpendicular wire axis is `perpAxis` — a 90° rotation of the
   `parEdge` inward normal — so it is geometrically perpendicular to the
   parallel pair regardless of the triangle's shape.

## Wire placement (centroid-anchored)

The three wires form a T centred on the triangle centroid:

| Quantity | Value |
|---|---|
| Near parallel `u`-coord (perpEdge side)       | `u_near = uC − signPa · sp/2` |
| Far parallel `u`-coord (opposite perpEdge)    | `u_far  = uC + signPa · sp/2` |
| Parallel stub `w`-extent                      | `w ∈ [0, wC − G/2]` |
| Perp wire centreline `w`-coord                | `wC + sp/2` |
| Perp tip `u`-coord (flush with far outer edge)| `uTip = uC + signPa · (W + G/2)` |
| Perp landing on perpEdge                      | `uLand` = `u` of the horizontal line `w = wC + sp/2` ∩ `perpEdge` |
| Perp stub length (world-space)                | `\|uLand − uTip\|` |

Rules 3–10 below restate this geometry as invariants.

3. Both parallel wires have width `W`.
4. Parallel centre-to-centre spacing = `W + G`.
5. The parallel pair is centred on the centroid's `u`-projection:
   symmetric about `uC` at `u_near` and `u_far`.
6. Perpendicular wire width = `W`.
7. Perpendicular tip is **flush** with the far parallel's outer edge
   (the edge pointing in `+signPa · e.dir`): `uTip = u_far + signPa · W/2`.
   No gap, no overlap.
8. Gap between the perpendicular wire's lower edge and each parallel
   wire's top edge = `G` (enforced by placing the perp centreline at
   `w = wC + sp/2` while parallel tops sit at `w = wC − G/2`).

## Equidistant-spacing invariant

9. One gap `G` governs everything:
   - parallel-to-parallel gap (along `e.dir`) = `G`
   - perp-to-near-parallel gap (along `parInside`) = `G`
   - perp-to-far-parallel gap (along `parInside`) = `G`
   Three wires, all separated by `G`.

10. **Centroid equidistance.** The triangle centroid lies `G/2` from
    each of the three nearest wire surfaces:
    - distance to near parallel's inner edge = `sp/2 − W/2 = G/2`
    - distance to far parallel's inner edge = `sp/2 − W/2 = G/2`
    - distance to perp wire's lower edge    = `sp/2 − W/2 = G/2`

    Hence the centroid is the unique equidistant point of the active
    region.

## Feasibility

Refuse to draw (return an explicit error message via `msg`) if any of
these fail; no silent fudging, no visibility floors:

11. Parallels fit inside `parEdge` with margin `wireW + G/2` from each
    vertex: `min(u_near, u_far) ≥ wireW + G/2` and
    `max(u_near, u_far) ≤ e.length − (wireW + G/2)`.
12. Parallel stubs are at least one wire width tall:
    `wC − G/2 ≥ W`.
13. The horizontal line `w = wC + sp/2` intersects `perpEdge` within its
    segment bounds (use `lineSegmentIntersect`).
14. The perp landing lets the wire travel from `uLand` toward `uTip` in
    the `+signPa` direction: `signPa · (uTip − uLand) > 0`. (Because
    `perpEdge` sits on the `−signPa` side of the centroid, valid
    landings satisfy `signPa · (uLand − uC) ≤ 0`.)
15. The perp stub clears a minimum length: `\|uLand − uTip\| ≥ W`.

## Pad routing (outside the triangle)

Rules 16–22 govern how each wire reaches its big contact pad. Routes
are **built** first (no drawing) by `buildPadRoute`, the trio is
checked for pairwise collisions by `polygonsOverlap`, and the shortest
feasible combination is drawn via `drawPadPolygon`. Escalation ladder
L1–L3 is driven by `routePads` inside `drawElectrodeSet.m`.

16. **Perpendicular exit.** Every wire leaves its triangle edge along
    the outward normal for at least `straightLen = 4·W` at the narrow
    width `W` before any taper, bend, or detour. This keeps the edge
    crossing strictly perpendicular regardless of downstream routing.

17. **Default shape.** From the narrow straight-extrusion end
    (`straightEnd`) the wire widens to `3·W`, may chamfer with arc
    subdivision (≤45° per segment via `arcChamfer`), and lands
    perpendicular to its pad's nearest side via `padPerpEntry`. The
    chamfer corner radius fits inside the leg budget with a ≥`W`
    clearance on each side.

18. **No touching.** The three rendered wire polygons must be pairwise
    disjoint — zero-point contact counts as failure.

19. **Minimum clearance.** Every pair of wires keeps at least `W/2` px
    of edge-to-edge space between their closest points. This is a
    fab-tolerance safety margin (tighter than the layout gap `G`, which
    would be impossible once the parallels widen past their
    `centre-to-centre = W + G` bound).

20. **Collision-driven escalation.** When the default shape collides,
    `routePads` sweeps candidate configs cheapest-first:
    - **L1** — narrow the taper: `wideW ∈ {3, 2, 1.5, 1}·W`.
    - **L2** — retreat the shoulder: `taperFr ∈ {0.18, 0.35, 0.55,
      0.8, 0.95}` (shortens the wide region).
    - **L3** — insert a single lateral detour waypoint on the offending
      wire at offset `detourOff ∈ {2, 4, 6, 8}·W`, advanced by the same
      amount along `outsideDir` so the bend stays ≤45° (smoothed with
      `arcChamfer`).

21. **Sum-minimizing pad assignment / shortest feasible route.** Pad
    assignment stays with `assignElectrodes` (minimises total edge-mid
    → pad distance). Among the L1/L2/L3 candidates that clear Rules
    18–19, pick the one with the smallest summed polyline length.

22. **Bounded detour.** If no candidate clears the clearance, refuse to
    draw and surface the message via `msg`. No silent clipping, no
    dropping of wires.

## `spacingPx` reinterpretation

23. The `Spacing (px)` edit box in `autodrawElectrodes` is interpreted
    as the uniform gap `G`, **not** the parallel centre-to-centre
    spacing. Centre-to-centre is derived as `W + G`. The UI label is
    unchanged. Phase-B clearance is decoupled (Rule 19 uses `W/2`).
