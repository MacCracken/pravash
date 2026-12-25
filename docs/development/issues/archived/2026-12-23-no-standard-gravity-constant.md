# Request: a named standard gravity (9.80665 m/s²) instead of four literals of 9.81

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24), by the smaller of the two fixes below.
**What closed it:** `PV_STANDARD_GRAVITY` (9.80665) is in `src/common.cyr` and the bundle, and the comments at the four
places say that 9.81 is Rust 1.3.0's value (`tests/common.tcyr`). No recorded row moves for it. The four defaults keep
9.81: impetus's default world has the same one, and the two should change together if they do.
**Was:** 🟡 OPEN — request (not blocking).
**Filed:** 2026-12-23, from khanij's bridge to pravash (`khanij/docs/development/roadmap.md` §4, L4;
`khanij/src/fluids.cyr`, `khanij_surface_water_config`).
**Placement:** `src/common.cyr:189` (`PvFluidConfig_water_2d`), `src/shallow.cyr:104` (`PvShallowWater_new`),
`src/bridge.cyr:63` (`heat_to_buoyancy_forcing`) and `src/bridge.cyr:113` (`wave_height_to_acoustic_pressure`).
**Severity:** **Low**. A matter of convention and of agreement between siblings, 3.4e-4 relative; nothing is broken.
**Affects:** pravash 2.0.1 (and Rust 1.3.0, which has the same four literals).

## Summary

pravash writes 9.81 m/s² in four places and has no named constant for it. The value is Rust 1.3.0's, which each of the
four functions mirrors and `docs/guides/migration-2.0.md:374` promises. No reason for 9.81 itself was found in Rust's
code, in pravash's or in the ADRs.

The conventional standard is exactly 9.80665 m/s²:
- 3rd CGPM, 1901, Declaration 2: "The value adopted in the International Service of Weights and Measures for the
  standard acceleration due to gravity is 980.665 cm/s², value already stated in the laws of some countries."
  (<https://www.bipm.org/en/committees/cg/cgpm/3-1901/resolution-2>) BIPM's note there: "This value of gn was the
  conventional reference for calculating the now obsolete unit kilogram force." It is a convention, not a rule for
  simulations.
- NIST's CODATA 2022 list: "standard acceleration of gravity 9.806 65 (exact) m s^-2"
  (<https://physics.nist.gov/cuu/Constants/Table/allascii.txt>).

| Place | Today | At 9.80665 |
|---|---|---|
| `PvFluidConfig_water_2d().gravity.y` | -9.81, bits `0xc0239eb851eb851f` | bits `0xc0239d013a92a305` |
| `PvShallowWater_new`'s `gravity` | 9.81, bits `0x40239eb851eb851f` | bits `0x40239d013a92a305` |
| `heat_to_buoyancy_forcing(1000.0, 1.0, 1000.0, 4186.0, 0.00021, 1.0)` | 4.92140e-4 N/m³ | 4.91972e-4 |
| `wave_height_to_acoustic_pressure(0.1, 100.0, 343.0)` | 0.220136 Pa | 0.220061 |

**For it: agreement.** Of the libraries that use pravash, khanij (`KHANIJ_STANDARD_GRAVITY`), badal (`BADAL_G`) and
pavan (`PAVAN_G`) define 9.80665. badal's `badal_flood_from_rainfall` hands its users a `PvShallowWater` at 9.81 beside
results of its own at 9.80665.

**Against it:**
- 9.81 is not wrong as a gravity somewhere on Earth: normal gravity runs from 9.780 at the equator to 9.832 at the
  poles.
- impetus, one of pravash's intended consumers, has -9.81 in its default world (`src/config.cyr:60`), and so have
  soorat's particles (`src/particle_params.cyr`). Bodies and water on the two libraries' defaults have the same g today.
  If pravash alone changed, they would differ by 3.4e-4, so the full change is worth agreeing with impetus first.
- A run from the SPH preset can change by far more than 3.4e-4, because a scene of many particles amplifies even a
  last-bit difference (`docs/examples/README.md`): the fastest particle of `basic_fluid` at frame 10 goes from 6793.73
  to 6154.45 m/s.

Five Cyrius libraries pin pravash 2.0.1 today (badal, khanij, pavan, soorat, vanaspati; `state.md` still says none). Of
these, badal's `badal_flood_from_rainfall` and vanaspati's `docs/examples/slope.cyr` take `PvShallowWater_new`'s g; in
the second's recorded output one digit would move (56.69 to 56.70). khanij needs nothing for its own results: `gravity`
is a public field, and khanij sets it. The two bridge formulas are the only places found where a caller cannot choose
g.

## Suggested fix

The choice is pravash's. For khanij both are as good.

**Smaller: the constant and the comments only.** Add `PV_STANDARD_GRAVITY`, and say at the four places that 9.81 is Rust
1.3.0's value. That moves no recorded row, and a consumer writes
`c.gravity = PvVec3_new(0.0, -PV_STANDARD_GRAVITY, 0.0);`.

**Full: the constant, used in all four places,** as an item of the roadmap's 2.0.x. (Changing `water_2d` alone is not
worth it: the two simulation defaults would then disagree inside pravash.)

1. A new ADR 0002 row first, since recorded rows move. The roadmap's rule for that also asks for reference tests ("an
   analytic solution, a conservation law or a convergence order"). Proposed here: the two bridge formulas against the
   constant, and the bits of both defaults.
2. The constant, in `src/common.cyr`, which comes before `shallow.cyr` and `bridge.cyr` in `[lib] modules`.
   `src/constants.cyr` is frozen, and `validate.py` refuses a constant there without a row in `constants.tsv`.
   CLAUDE.md's "Constants are generated, never typed by hand" names the files written from Rust 1.3.0 and those that
   `validate.py` writes from MPFR; this constant belongs to neither.

   ```cyrius
   # Standard gravity (m/s²), exact by convention: 3rd CGPM, 1901.
   const PV_STANDARD_GRAVITY = 9.80665;
   ```

   Then the four places, and the comments that state 9.81: `common.cyr:183`, `shallow.cyr:71`, `bridge.cyr:105`.
3. The derived rows. On a changed copy, 661 of the 68,007 recorded rows move:

   | Function | Rows that move | File |
   |---|---|---|
   | `FluidConfig::water_2d` | 1 of 1 | `common.tsv` |
   | `ShallowWater::new` | 14 of 42 (the others are refusals) | `shallow.tsv` |
   | `heat_to_buoyancy_forcing` | 334 of 385 | `bridge.tsv` |
   | `wave_height_to_acoustic_pressure` | 312 of 343 | `bridge.tsv` |

   No simulation-step row moves, because those rows carry their own gravity as an input. `validate.py` needs work
   first: its `.d3.tsv` code serves only the f64 neighbour keys (ADR 0002 #2). The four functions need an entry in
   `D3_FNS`, a branch in `d3_rows()` (they would end in `sph_want()` and a TypeError) with a note of its own (today's
   says "1.3.0 (f32 keys)" on every row), another header in `d3_text()`, a `check_d3` call for each of the three
   modules in `main()`, and a second form at 9.80665 of the transcriptions at `:454`, `:777`, `:805` and `:1043`. Until
   `main()` checks the new files, `validate.py` passes without reading them. The replay does read a `<module>.d3.tsv`
   for any module, but reports its rows as #2's, and `scripts/golden/README.md:90-106` describes them as that only.
4. What else names the value:
   - the assertions at `tests/sph.tcyr:1461` and `tests/bridge.tcyr:91` fail (`tests/shallow.tcyr:702` still passes, by
     its tolerance);
   - after `cyrius distlib --all`, so do the checked block at `docs/guides/migration-2.0.md:359` and the outputs of
     `basic_fluid`, `multiphase` and `shallow_water` in `docs/examples/`. Those `.out` files are frozen; if the three
     programs set 9.81 themselves, they print them to the byte (tried);
   - in the guide, "Two kinds of rows are accepted under an ADR" (`:368`) becomes three, and "Defaults and constants are
     Rust's" (`:374`) needs the exception.

## Measure / close

- Smaller: `PV_STANDARD_GRAVITY` is in `dist/pravash.cyr`, and the replay is unchanged (67,276 ok, 728 accepted, 3
  pending).
- Full: no 9.81 is left in the code of `src/`, and the two defaults have the bits of the right-hand column above. The
  replay reports 66,615 ok, 0 failed, 1,389 accepted (today's 728 and the 661) and 3 pending, and `validate.py` names
  the three new derived files as current.

Measured on x86_64 Linux, on copies of 2.0.1 outside this repository; `cyrius test --bounds` counts the same 661 rows.
aarch64 and PE were not run.
