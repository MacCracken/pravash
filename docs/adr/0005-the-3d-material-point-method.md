# 0005 — The 3D material point method is a solver of its own, with smooth weights

**Status**: Accepted
**Date**: 2026-12-28

## Context

`PvMpmSolver` is the port of Rust 1.3.0's `MpmSolver`. It is 2D: deformation gradients are 2 × 2 (`PvMat2`), the grid is nx × ny. Its weights are bilinear
and its transfer is PIC, which loses energy (roadmap, *mpm*). Its results are recorded in the frozen corpus. tawami, the library for cloth and soft
solids, needs sand and solids in 3D that it can meet (its plan, §5: V1 and V2), and kiran's scenes are 3D.

`PvMpmParticle` and `PvMpmSolver` are public structs, and a new field in one breaks every consumer's struct literal.

## Decision

**New types beside the old ones**, in `src/mpm3d.cyr`: `PvMat3`, `PvMpmParticle3d`, `PvMpmSolver3d`. Nothing in `src/mpm.cyr` changes, and no recorded
row moves. The material models and their numbers are shared (`PvConstitutiveLaw`).

The 3D solver is MLS-MPM (Hu and others, 2018):
- **Weights** are quadratic B-splines over 3 × 3 × 3 nodes.
- **The transfer is APIC** (Jiang and others, 2015): each particle carries an affine velocity, its `affine` field. Linear and angular momentum are kept.
- **Forces** come from the same affine term, so no weight gradients are computed.

What differs from the 2D solver, on purpose:

| | 2D (Rust 1.3.0's) | 3D |
|---|---|---|
| Domain | particles in [0, (nx − 1)·dx] | in [dx, (nx − 2)·dx] on each axis: quadratic weights reach one node further, so the outermost layer of cells is the wall |
| A fluid's viscosity | validated, not applied | applied: σ = K·(J − 1)·I + μ·(L + Lᵀ − ⅔·tr L·I) |
| A fluid's F | the whole gradient | its volume only, F = diag(J, 1, 1). A fluid has no shape to go back to, and its shear would grow without end |
| det F out of bounds | F is set to I in silence | `Err(PV_ERR_DIVERGED)` |
| A non-finite particle | spreads | refused before anything changes |
| Walls | slip | slip, or Coulomb friction (`wall_friction`), without which no heap of sand holds |
| Drucker–Prager | plane strain, (2λ + 2μ)/(2μ) | (3λ + 2μ)/(2μ), Klár and others (2016) |

The 3 × 3 singular value decomposition is one-sided Jacobi. It needs only + − × ÷ and √, so it has the same bits on every target.

**Not in it yet:** threads, a function for the longest safe step, snow, meeting other libraries' points (V3 to V5 of tawami's plan).

## Consequences

- **Positive** — 3D sand, solids and fluids, which keep their angular momentum.
- **Positive** — No consumer has to change anything.
- **Negative** — Two solvers to keep. The 2D one keeps its bilinear weights; the roadmap item stays for it.
- **Negative** — 27 nodes for a particle in place of 4.
- **Neutral** — A wall pushes and never pulls, as in 2D. A viscous fluid without pressure comes away from it: a whirl in a box
  then loses its energy 10 % too slowly on any grid. Under pressure the rate goes to the formula as the cells shrink.
- **Neutral** — The 3D solver has no Rust counterpart, so its bar is not the corpus. It is a second implementation in 60-digit arithmetic
  (`scripts/reference/mpm3d.py`), conservation laws and analytic solutions (`tests/mpm3d.tcyr`).

## Alternatives considered

- **A dimension on the old types.** Breaks struct literals, and moves recorded rows or doubles every path.
- **Bilinear weights in 3D, as in 2D.** The force jumps when a particle crosses a cell, and the transfer would lose energy. It would be replaced at once.
- **FLIP.** Keeps energy, but lets noise grow. APIC keeps angular momentum exactly.
- **An analytic 3 × 3 decomposition.** Needs acos and cos, and loses digits where two singular values are close, as in every particle near rest.
