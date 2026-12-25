# Water that runs evenly down a bed steeper than 1 in 2 is slowed as a breaking wave

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24), by the first of the two fixes below (ADR 0002 #30).
**What closed it:** a front needs the slope of the depth as well as that of the surface to exceed the threshold. The
reproduction now gives 1.650, 1.809, 1.841 and 2.046 m/s at the four slopes with the default threshold: 0.95 and 0.84 of
Manning's speed in the last two. `tests/shallow.tcyr` (`a_sheet_on_a_steep_slope_keeps_mannings_speed`,
`a_steep_bed_is_not_a_front`) holds it, and `tests/golden/shallow.d30.tsv` has the recorded rows that move.
**Was:** 🔴 OPEN
**Filed:** 2026-12-24, from badal's bridge to the shallow water.
**Placement:** `src/shallow.cyr:204` (`_pv_sw_slope`), which `is_breaking` (`:185`) and the step (`:696`)
compare with `breaking_threshold`, 0.5 by default.
**Severity:** **Medium** on steep ground, none elsewhere. The speed is wrong by a factor of two and more, and nothing says so.
**Affects:** pravash 2.0.1 with the default threshold. Measured with `use_riemann` 1; the step's block is the same for both schemes. The function mirrors the Rust crate's.

## Summary

A front breaks where the water's surface is steep. The slope that is compared is that of the surface η = z + h, and over a bed that
slopes, η has the bed's slope in it. A sheet of one depth that runs evenly down a bed steeper than the threshold has no front anywhere,
yet every cell counts as breaking, and each step divides its speed by 1 + `breaking_dissipation` × dt.

## Reproduction

A sheet of 50 mm on 900 × 3 cells of 0.02 m, Manning's n 0.05, no other damping, 1,500 steps of 0.002 s:

```cyrius
var sw: PvShallowWater;
var made, why = PvShallowWater_new(900, 3, 0.02, 0.0, &sw);
sw.damping = 1.0;
sw.use_riemann = 1;
sw.manning_n.fill_f(0.05);
# for each cell: ground = slope * 0.02 * (899 - x), height = ground + 0.05
# 1,500 times: sw.step(0.002)
var v: f64 = sw.vx.at(900 + 450);
```

| Slope | Speed (m/s) | with `breaking_threshold` 0 | Manning's h^(2/3) S^(1/2)/n |
|---|---|---|---|
| 0.40 | 1.650 | | 1.717 |
| 0.49 | 1.809 | | 1.900 |
| 0.51 | **0.756** | 1.841 | 1.938 |
| 0.80 | **1.043** | 2.046 | 2.428 |

Expected: the speed goes on rising past 0.5. It falls to less than half between 0.49 and 0.51.

## Suggested fix

The choice is pravash's.

**Compare the lesser of two slopes**, that of the surface and that of the depth h = η − z, a dry neighbour counting as the cell's own depth.
A front has both. An even sheet on a slope has only the first, and a level pond over an uneven bed only the second.

Tried on a copy of 2.0.1: the slopes 0.51 and 0.80 then give 1.841 and 2.046, and 0.40 does not move. `tests/shallow.tcyr` passes 159 of 159.
`tests/parity.tcyr` has 4 rows of 67,276 that differ from the crate's, 2 of `is_breaking` and 2 of `step`; without the change it has none.
So it needs an ADR.

**Or say it** at `breaking_threshold`: on ground steeper than the threshold set it to 0, or all water counts as breaking.

## Measure / close

The table's third and fourth rows come within 20 % of Manning's speed with the default threshold, or the member's comment says what to set.

Measured on x86_64 Linux with cyrius 6.7.24 and `dist/pravash.cyr` 2.0.1; the suites with a copy of the sources at the tag 2.0.1. aarch64 and PE were
not run.
