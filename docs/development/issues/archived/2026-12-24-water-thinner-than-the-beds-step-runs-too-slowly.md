# Request: say that water thinner than the bed's step from cell to cell runs far too slowly

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24), by documentation, as asked.
**What closed it:** `step`'s comment and the README's known limitations say to take cells much smaller than h/S and what
the speed is when they are not (0.71 of Manning's at dx = h/S, 0.32 at 5·h/S). The speeds themselves have not moved:
the reproduction's table is the same at 2.1.0.
**Was:** 🔴 OPEN
**Filed:** 2026-12-24, from badal's bridge to the shallow water.
**Placement:** the hydrostatic reconstruction in `src/shallow.cyr`: the face flux of `use_riemann` (the comment "The well-balanced HLL face flux")
and the same bed treatment in the default scheme (`h_ir`, `h_jr`, `h_il`, `h_jl`).
**Severity:** **Medium** for rain on hillsides in cells of metres; none for deep water. A known limit of the method, not a slip in the code.
**Affects:** pravash 2.0.1, both schemes.

## Summary

The reconstruction keeps a lake at rest, and pays for it where the water is thin. Let the bed fall by d = S dx from one cell to the next under a
sheet of depth h. The slope then drives the sheet with g h S (1 − d/(2h)) for d ≤ h, and with g h S × h/(2d) from there on, which is g h²/(2 dx) and no longer grows
with the slope. Friction goes with the square of the speed, so the sheet settles at

```
v / v_Manning = √(1 − d/(2h))    for d ≤ h
              = √(h/(2d))        for d ≥ h
```

No document of pravash says so. The roadmap's "Thin layers" (2.0.1) is about another thing, u = hu/h near the dry threshold.

## Reproduction

10 mm of water on a slope of 5 %, Manning's n 0.03, damping 1, `use_riemann` 1, a grid of nx × 3 cells with ground = 0.05 × dx × (nx − 1 − x), the speed in
the middle once it is steady. Manning's formula has 0.346 m/s.

| dx | d/h | Speed (m/s) | The formula above | nx, dt, steps |
|---|---|---|---|---|
| 0.05 m | 0.25 | 0.326 | 0.324 | 400, 0.01, 1,000 |
| 0.2 m | 1 | 0.247 | 0.245 | 200, 0.02, 1,500 |
| 1 m | 5 | **0.110** | 0.109 | 200, 0.02, 3,000 |
| 10 m | 50 | **0.035** | 0.035 | 100, 0.05, 4,000 |

The default scheme gives 0.109 and 0.035 in the last two.

The limit is described by Delestre, O., Cordier, S., Darboux, F. & James, F. (2012), "A limitation of the hydrostatic reconstruction technique for Shallow
Water equations", *C. R. Math.* 350, 677–681, [arXiv:1206.4986](https://arxiv.org/abs/1206.4986). Its abstract: the method "exhibits an abnormal behavior for
some combinations of slope, mesh size and water height". The two factors above are worked out here, not taken from the paper.

## Suggested fix

The choice is pravash's.

**A line at `use_riemann` and in the guide**: for water that runs down a slope S at a depth h, take cells smaller than h/S.

A reconstruction that keeps the drive of thin water would be a feature of its own, and is not asked for here.

## Measure / close

The guide says how small the cells have to be.

Measured on x86_64 Linux with cyrius 6.7.24 and `dist/pravash.cyr` 2.0.1. aarch64 and PE were not run.
