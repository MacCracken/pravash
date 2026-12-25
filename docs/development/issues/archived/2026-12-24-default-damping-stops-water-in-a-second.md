# Request: say that `PvShallowWater_new`'s default damping, 0.999 a millisecond, takes the speed down e-fold in 1 s, so water hardly runs down a slope

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24).
**What closed it:** the comments at `PvShallowWater_new` and `step`, and the README's known limitations, say that the
default damping takes the speed down to 1/e in a second and what to set for water that runs. The default is still
Rust's. The words in brackets below are no longer needed: the default scheme keeps the volume on a draining slope.
**Was:** 🟡 OPEN — a documentation request; the default itself is Rust 1.3.0's, by promise.
**Filed:** 2026-12-24, from badal's bridge study (`badal_flood_from_rainfall` hands its users a `PvShallowWater` with
pravash's defaults).
**Placement:** `src/shallow.cyr:71` (the defaults in `PvShallowWater_new`'s comment), `:105` (the value) and `:553`
(`step`'s comment).
**Severity:** **Low to medium.** Nothing is computed wrongly, and one field turns it off. But with the defaults a flood on
a slope runs at a small part of the speed that the caller's own Manning n gives, and no document says so.
**Affects:** pravash 2.0.1 (and Rust 1.3.0).

## Summary

`step` multiplies the velocity by `damping^(dt/0.001)`. At the default 0.999 that is 0.999^1000 = 0.368 a second. The
source states the value and the formula. It does not state the consequence, and the README offers the solver with
"Manning friction" and "wetting and drying".

On a slope S, gravity's push against this damping alone settles at no more than about g·S·(1 s), whatever the depth:
0.098 m/s on a slope of 1 %. Manning's friction as the module writes it, g·n²·u²/h^(4/3) against g·S, settles at
h^(2/3)·√S/n: 0.51 m/s for 60 mm of water and n = 0.03, and 2.1 m/s for 0.5 m. So by default the damping sets the speed
and n hardly matters.

**Measured.** A channel of 200 × 3 cells of 2 m, bed slope 1 %, water at rest at the start, steps of 0.01 s; the speed in
the middle after 20 s:

| Depth | Manning n | damping 0.999 (default) | damping 1 |
|---|---|---|---|
| 60 mm | 0.03 | **0.079 m/s** | 0.466 m/s |
| 60 mm | 0 | 0.081 m/s | not run |
| 0.5 m | 0.03 | **0.095 m/s** (0.096 with `use_riemann` 1) | 1.514 m/s (`use_riemann` 1), still rising |

The speed also depends on the step: 0.061 m/s in the first case at dt = 0.5 s.

A closed basin of 100 cells of 1 m between its walls, with 1 m of water, its surface tilted by a cosine of 1 cm (half a
wave from wall to wall; period 2L/√(gh) = 63.9 s, 1,000 steps a period), no friction; the surface in the cell at the wall
over its first height:

| Time | damping 0.999 (default) | damping 1 |
|---|---|---|
| a quarter of the period | 0.867 | 0.000 |
| half | 0.745 | −1.000 |
| three quarters | 0.640 | 0.005 |
| the whole | 0.551 | 0.999 |

By default this wave does not oscillate at all; the surface creeps level.

The default suits a splash in a tank of a few metres, which is what the shipped example shows. Those who want water that
runs have found out for themselves: vanaspati sets `damping = 1.0` and notes that "pravash's default drains speed"
(`vanaspati/docs/guides/bridges.md:188`), and `tests/shallow.tcyr` sets it to 1 in 20 places.

## Suggested fix

The choice is pravash's.

**The comments and one line of the README or the guide.** For instance, at `PvShallowWater_new`:

```
# Damping 0.999 is per millisecond: speed falls e-fold in 1.0 s. It suits a splash. For runoff, floods, long waves or
# anything Manning's n should govern, set damping to 1.0 (and use_riemann to 1, which keeps the volume on slopes).
```

The words in brackets matter: with damping 1 the default scheme gains volume on a draining slope
(`2026-12-24-default-shallow-water-scheme-makes-water-at-a-draining-edge.md`).

**A default of 1.0** would be the better physics, but `docs/guides/migration-2.0.md:374` promises "Defaults and constants
are Rust's". It would need an ADR and would move the recorded `ShallowWater::new` rows, so it is not asked for here.

## Measure / close

`PvShallowWater_new`'s comment, or the guide, says that the default damping takes the speed down e-fold in a second and
what to set for water that should run.

Measured on x86_64 Linux with cyrius 6.7.24 and `dist/pravash.cyr` 2.0.1. aarch64 and PE were not run. The gravity of
9.81 used here is the subject of `2026-12-23-no-standard-gravity-constant.md`.
