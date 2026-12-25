# The default shallow-water scheme makes water where a wet cell drains away from a dry one: a run on a slope can double its volume

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24), by the draining limit below (ADR 0002 #31).
**What closed it:** a cell gives no more than it holds. The reproduction prints 3.000000000 m³ after the step, and every
sloping row of the table ends within 1.1e-14 of the volume it began with, damping 1 on the default path. `tests/shallow.tcyr`
(`a_draining_slope_keeps_its_volume`, `a_dry_cell_gives_no_water`, `a_cell_gives_all_it_holds_and_no_more`) holds it on
both paths, with Peregrine's dispersion too, and `tests/golden/shallow.d30.tsv` has the recorded rows that move.
**Corrected:** the Summary says that the clamp can only add water. It took water as well, where it flowed onto a cell whose
surface lay below its ground, as when the ground is raised after `PvShallowWater_new`. The same ADR row repairs that: a
step takes such a surface to be at the ground (`water_that_flows_onto_a_raised_bed_is_kept` and the two groups after it).
And `use_riemann = 1` keeps the volume at steps up to `cfl_dt(0.25)`, the runs below at 0.4 among those it kept too; a
longer step can make water there.
**Was:** 🔴 OPEN
**Filed:** 2026-12-24, from badal's bridge study (`badal_flood_from_rainfall` hands its users a `PvShallowWater`).
**Placement:** `src/shallow.cyr:728-764`, `PvShallowWater.step`, the continuity update of the default path (the face
fluxes at `:738`, `:744`, `:750`, `:756`; the clamp at `:761`).
**Severity:** **Medium.** The volume is wrong by a few percent to several times, `step` returns Ok, and
`interior_volume` is documented as conserved. `use_riemann = 1` is not affected.
**Affects:** pravash 2.0.1, and Rust 1.3.0, whose lines these are (`src/shallow.rs:511-545` at the tag `1.3.0`).

## Summary

The mass flux of a face is the mean of the two cells' h·u. Beside a dry cell that is half the wet cell's flux, whatever
its direction. When the water moves away from the dry cell, that half is taken out of a cell that has none. The clamp
`max(η − div·dt, z)` then puts the dry cell back to depth 0, but its neighbour keeps what it was given. That water is
new. The clamp can only add water, never remove it.

This happens at every upper edge of water that runs down a slope. A shorter step does not cure it: the first two rows
of the longer runs below, with damping 1, are at a CFL factor of 0.4 (`cfl_dt(0.4)`) and end at 1.0121 and 1.9838; at
0.1 they end at 1.0119 and 1.8940.

**What the documents say today:**
- `src/shallow.cyr:284`: `interior_volume` is "the volume the closed walls conserve"; `:263` calls it "the conserved
  quantity".
- `docs/development/roadmap.md:94`: "The height clamping is silent (1.1.0 audit). Track the mass it removes." It adds.
- `docs/development/roadmap.md:96-98` ("Thin layers") already plans the repair, a draining-time-step flux limit in
  place of the clamp, and says that it conserves mass. It does not say that the present scheme makes water, how much, or
  that it happens at ordinary depths as well as in thin layers.
- Rust 1.3.0 on `dry_threshold` (`src/shallow.rs:42-44`): cells below it "produce no outgoing flux". They do.
- vanaspati found it from the consumer's side: its `src/fluids.cyr:130-132` tells its users that the step keeps the
  volume with `use_riemann` 1 and not by default.

## Reproduction

Every setting is the default. Three dry cells, then three with 1 m of water that moves away from them; one step
(`lib/pravash.cyr` is `dist/pravash.cyr`):

```cyrius
include "lib/pravash.cyr"
fn put(s) { print(s, strlen(s)); return 0; }
fn putf(x: f64, d) { var b[64]; var n = fmt_float_buf(x, &b, d); print(&b, n); return 0; }

fn main(): i64 {
    alloc_init();
    var sw: PvShallowWater;
    var t0, e0 = PvShallowWater_new(8, 3, 1.0, 0.0, &sw);
    if (is_ok(t0) == 0) { return 1; }
    for (var y = 0; y < 3; y = y + 1) {
        for (var x = 4; x < 8; x = x + 1) {
            sw.height.set_f(y * 8 + x, 1.0);
            sw.vx.set_f(y * 8 + x, 2.0);
        }
    }
    put("before "); putf(sw.interior_volume(), 9); println(" m3");
    var t, e = sw.step(0.001);
    if (is_ok(t) == 0) { return 1; }
    put("after  "); putf(sw.interior_volume(), 9); println(" m3");
    var half: f64 = 0.5 * sw.vx.get_f(8 + 4) * 0.001;
    put("half the wet neighbour's flux "); putf(half, 9); println(" m3");
    PvShallowWater_drop(&sw);
    return 0;
}
var r = main();
sys_exit_group(r);
```

```
before 3.000000000 m3
after  3.000994552 m3
half the wet neighbour's flux 0.000994552 m3
```

**Expected:** 3.000000000 after, as with `sw.use_riemann = 1`. The walls are closed and nothing rains.

**Longer runs.** `PvShallowWater_new(50, 5, …)`, water at rest at the start, dt = min(cfl_dt(0.4), 1 s). A slope S falls
towards greater x, z = S·dx·(49 − x). The valley is z = S·dx·|x − 24.5| with 1 m of water where x < 25. The numbers are
`interior_volume` at the end over that at the start:

| Bed and water | time | damping 0.999 (default) | damping 1 | damping 1, `use_riemann` 1 |
|---|---|---|---|---|
| 1 % slope, 60 mm everywhere, 2 m cells, Manning 0.03 | 1200 s | 1.0000 | **1.0121** | 1.0000 |
| 5 % slope, the same water | 1200 s | 1.0000 | **1.9838** | 1.0000 |
| 20 % slope, the same water | 600 s | 1.0000 | **4.5527** | 1.0000 |
| 30 % slope, 0.2 m everywhere, 0.2 m cells, no friction | 60 s | **1.0201** | **1.1609** | 1.0000 |
| the valley, 10 % sides, 1 m cells, no friction | 60 s | **1.0108** | **1.1343** | 1.0000 |
| the same with 30 % sides | 60 s | **1.0382** | **1.2569** | 1.0000 |
| flat bed, a dam break onto dry ground: 1 m of water where x < 25, 1 m cells, no friction | 60 s | 1.0000 | 1.0000 | 1.0000 |

The rows without friction are, in the third column, pravash's defaults throughout. Such runs feel the last bits: with
the 30 % slope turned the other way, 1.1609 becomes 1.1591. In the first rows the default damping hides the fault by
holding the water nearly still (`2026-12-24-default-damping-stops-water-in-a-second.md`), so whoever turns the damping
off to let water run meets it.

The tests do not see it: those of the step's volume (`tests/shallow.tcyr`, `tests/integration.tcyr`) use flat ground
under water everywhere.

## Suggested fix

The choice is pravash's.

**The draining limit the roadmap names, on the present fluxes.** Before the update, sum each cell's outgoing fluxes. If
they would take more than the cell holds, scale them by what it holds:

    out_i   = Σ over the faces of max(flux out of i, 0) · dt / dx
    limit_i = d_i / out_i  where out_i > d_i, else 1
    flux of a face ← flux · limit of the cell it leaves

Both cells of a face use the same limited flux, so the sum is conserved to rounding, and a dry cell's limit is 0. The
clamp stays for the last bit. `scratch_lap` is free at that point (the dispersion has finished with it) and can hold the
limits, so no new column is needed. A limit of 1 leaves the bits as they are.

Tried on a copy of the 2.0.1 bundle:
- the one-step case gives 3.000000000, and every sloping row of the table 1.000000000;
- `tests/shallow.tcyr`: 159 passed, 0 failed; `tests/integration.tcyr`: 79 passed, 0 failed;
- the replay of `shallow.tsv`: 881 of 888 rows bit for bit. **7 of the 142 `ShallowWater::step` rows move**, all seven on
  the default path. By the roadmap's rule they need an ADR 0002 row and derived rows;
- `docs/examples/shallow_water.cyr` prints its `.out` to the byte.

Its cost in time was not measured.

**Making `use_riemann` 1 the default** also conserves, but moves every default run, and `docs/guides/migration-2.0.md`
promises Rust's defaults.

**Until then, the documents:** at `interior_volume`, `step` and `use_riemann`'s default, say that the default path does
not conserve volume where water drains off dry ground and that `use_riemann = 1` does; and in the roadmap's item,
"adds" for "removes".

## Measure / close

- The reproduction prints 3.000000000 m³ after the step, or the documents say that it does not.
- A test holds the volume to 1e-9 of itself on a slope that drains, with damping 1 and Manning 0.03, on both paths. The
  second row of the table is such a scene.

Measured on x86_64 Linux with cyrius 6.7.24 and `dist/pravash.cyr` 2.0.1; the suites and the replay with the pinned
6.7.18. On aarch64 (qemu) the reproduction prints the same digits, and so do the rows for 5 %, 20 % and 30 % and both
valleys. PE was not run. The dispersive options were not tried on a draining slope.
