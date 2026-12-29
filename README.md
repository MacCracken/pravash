# Pravash

> **Pravash** (Sanskrit: प्रवास, journey, flow) is the fluid dynamics library for
> [AGNOS](https://github.com/MacCracken/agnosticos): particle fluids, grid fluids, shallow water, fluid–body
> coupling and the material point method, with deterministic stepping and serializable state.

[![CI](https://github.com/MacCracken/pravash/actions/workflows/ci.yml/badge.svg)](https://github.com/MacCracken/pravash/actions/workflows/ci.yml)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)

pravash **2.0** is a Cyrius library: the functionality of the Rust crate **1.3.0**, ported, with correct rounding as
the accuracy bar ([ADR 0004](docs/adr/0004-correct-rounding-is-the-accuracy-target.md)). Rust on glibc misrounds
some transcendentals; pravash gives the correctly rounded value, the same bits on every target. The tree holds
no Rust: the 1.3.0 crate is at the tag [`1.3.0`](https://github.com/MacCracken/pravash/tree/1.3.0).
- **68,007 golden rows** in 18 modules, the test corpus taken from 1.3.0's behaviour and corrected wherever glibc
  misrounds or a listed repair changes the answer (the f64 neighbour keys, and two in the shallow-water step), replay
  with the same output bits, a NaN's own aside, on x86_64 Linux, x86_64 Windows (PE) and aarch64. Every grid and SPH
  solver step also gives the same bits at 2, 3, 4 and 8 threads. Python recomputes every row independently
  (`scripts/golden/validate.py`).
- **The functionality:** every public item of 1.3.0 and each of its 157 derives (the serde pair, Default, Clone,
  PartialEq, Debug) has its counterpart, and all 405 of its tests are ported or accounted for
  ([the Rust-test ledger](docs/development/rust-test-ledger.md)).

2.0 changes the API in deliberate places ([ADR 0002](docs/adr/0002-port-api-divergences.md)). Moving from the
Rust crate: [the migration guide](docs/guides/migration-2.0.md). The [port plan](docs/development/pravash-port-plan.md)
records the decisions, and [`state.md`](docs/development/state.md) the current state.

## Features

- **SPH:** the WCSPH solver (symplectic Euler or velocity Verlet), PCISPH, DFSPH and multiphase steps; the poly6, spiky,
  viscosity and Wendland C2 and C4 kernels; the linear and Tait equations of state; CSF surface tension, delta-SPH,
  implicit viscosity, MLS gradient corrections; non-Newtonian (power law, Bingham, Herschel–Bulkley) and Oldroyd-B
  viscoelastic fluids; heat conduction, phase change and combustion through your own reaction model; foam, spray and
  bubbles; particle splitting and merging; z-order sorting and adaptive time steps.
- **Grids:** 2D incompressible Navier–Stokes on a uniform grid (semi-Lagrangian, MacCormack and BFECC advection;
  Gauss–Seidel, multigrid, DST and conjugate-gradient pressure; Smagorinsky; vorticity confinement; buoyancy;
  no-slip, free-slip and periodic walls), a staggered MAC grid with the ghost-fluid method, k-ε turbulence, a
  volume-of-fluid field and an Allen–Cahn phase field.
- **Shallow water:** the non-linear equations with HLL fluxes, well-balanced terrain, wetting and drying, Manning
  friction, wave breaking, Green–Naghdi dispersion and sediment transport.
- **Coupling and MPM:** rigid spheres and boxes in a particle fluid (drag, added mass, two-way forces), a FLIP/PIC
  and APIC solver with a particle level set, and a material point method solver with fluid, neo-Hookean and
  Drucker–Prager materials.
- **MPM in 3D** (since 2.2.0, not in the Rust crate): the same three materials with quadratic weights and the affine
  transfer, which keep linear and angular momentum; viscosity; walls with friction. Four steps agree with a second
  implementation in 60-digit arithmetic to 2e-15 ([ADR 0005](docs/adr/0005-the-3d-material-point-method.md)).
- **The rest of Rust's crate:** buoyancy, drag and flow regimes; point, Lamb–Oseen and Rankine vortices; the bridge
  conversions for pavan, ushma and goonj; a GPU-agnostic compute interface with packed f32 buffers and kernel
  derivatives; the daimon and hoosh endpoint configs; tracing and Chrome-trace profiling through sakshi.
- **Deterministic:** the same inputs give the same bits on every supported target and at every thread count. Each
  transcendental a step calls is correctly rounded (ganita's `_cr` functions). The exception is a NaN's own bits: √−1
  has its sign bit set on x86_64 and clear on aarch64.
- **Threads:** a runtime count per solver, `set_threads(n)`, on a persistent pool, in place of the `parallel` feature.
- **JSON:** the 22 types Rust serializes read serde_json's documents and write its text, byte for byte.
- **Debug:** `x.debug(sb, alternate)` writes Rust's `{:?}` and `{:#?}` text for every type that derives it, the float
  digits included.
- **No aborts:** every fallible call returns a `Result` with a `PV_ERR_*` code, or a neutral value where Rust would
  panic.

## Using it

Declare it in your `cyrius.cyml`; `cyrius deps` vendors it with the stdlib modules it needs:

```toml
[deps.pravash]
git = "https://github.com/MacCracken/pravash.git"
tag = "2.2.0"
modules = ["dist/pravash.cyr"]
```

pravash 2 needs cyrius 6.7.23 or later: it asks for the stdlib's `float_text` and `sort`.

A block of water stepped 100 times (Rust 1.3.0's Quick Start):

```cyrius
include "lib/pravash.cyr"

fn main(): i64 {
    alloc_init();
    var particles, n = create_particle_block(0.2, 0.5, 0.3, 0.3, 0.02, 0.001);
    var config: PvFluidConfig = PvFluidConfig_water_2d();
    var solver: PvSphSolver = PvSphSolver_new();

    for (var frame = 0; frame < 100; frame = frame + 1) {
        var t, err = solver.step(particles, n, &config, PV_FLUID_MATERIAL_WATER.viscosity);
        if (is_ok(t) == 0) { return 1; }          # err is a PV_ERR_* code
    }

    var ke: f64 = total_kinetic_energy(particles, n);
    fmt_float(ke, 4);
    println("");
    PvSphSolver_drop(&solver);
    fl_free(particles);
    return 0;
}

var r = main();
sys_exit_group(r);
```

`fmt_float` is the stdlib's `fmt`, which the bundle doesn't need, so a program that prints this way lists `fmt` in
its own `[deps] stdlib`.

A heap of sand that falls apart on a rough floor, in 3D:

```cyrius
include "lib/pravash.cyr"

fn main(): i64 {
    alloc_init();
    var solver: PvMpmSolver3d;                    # 24 x 16 x 24 nodes, 5 cm apart; the outermost cells are the wall
    var nt, nerr = PvMpmSolver3d_new(24, 16, 24, 0.05, &solver);
    if (is_ok(nt) == 0) { return 1; }
    solver.wall_friction = 0.6;

    var n = 512;                                  # 8 x 8 x 8 grains, 2.5 cm apart
    var grains = fl_alloc(n * sizeof(PvFluidParticle));
    var states = fl_alloc(n * sizeof(PvMpmParticle3d));
    var sand: PvConstitutiveLaw = PvConstitutiveLaw_drucker_prager(100000.0, 0.3, 35.0);
    var volume: f64 = 0.025 * 0.025 * 0.025;
    for (var i = 0; i < n; i = i + 1) {
        var x: f64 = 0.5 + 0.025 * f64_from(i % 8);
        var y: f64 = 0.0625 + 0.025 * f64_from(i / 8 % 8);
        var z: f64 = 0.5 + 0.025 * f64_from(i / 64);
        var grain: PvFluidParticle = PvFluidParticle_new(PvVec3_new(x, y, z), 1600.0 * volume);
        var state: PvMpmParticle3d = PvMpmParticle3d_new(sand, volume);
        memcpy(grains + i * sizeof(PvFluidParticle), &grain, sizeof(PvFluidParticle));
        memcpy(states + i * sizeof(PvMpmParticle3d), &state, sizeof(PvMpmParticle3d));
    }

    var down: PvVec3 = PvVec3_new(0.0, -9.81, 0.0);
    for (var k = 0; k < 200; k = k + 1) {
        var t, err = solver.step(grains, n, states, n, down, 0.001);
        if (is_ok(t) == 0) { return 1; }          # PV_ERR_DIVERGED: the step is too long
    }
    fl_free(states);
    fl_free(grains);
    PvMpmSolver3d_drop(&solver);
    return 0;
}

var r = main();
sys_exit_group(r);
```

**The API follows Rust's** (the [migration guide](docs/guides/migration-2.0.md) has the full mapping):
- **Names.** Structs are `Pv<Name>` with methods of the Rust names (`solver.step(..)`, `sw.total_volume()`);
  constructors are `Pv<Name>_<constructor>` (`PvFluidConfig_water_2d`); free functions keep their names; enum
  members and constants carry `PV_`.
- **Results.** A fallible call returns a value-form `Result`: `var t, v = solver.step(..);` then `is_ok(t)`. On
  `Err`, `v` is a `PV_ERR_*` code, and `pv_error_message(v)` gives its text.
- **Slices and collections.** A slice is a pointer and a count; a returned `Vec` is a freelist buffer you free; a
  public `Vec<f64>` field is a `PvColumn`; an `Option` return is an out pointer and 1 / 0.
- **Memory.** What you create, you free: `PvX_drop(&x)` on solvers and fields, `fl_free` on returned buffers. A
  solver's storage is its own, and a step allocates nothing that outlives it.

## Examples

Rust's three examples, ported ([`docs/examples/`](docs/examples/)). Each prints the output in its `.out` file, which
is derived from Rust 1.3.0.

| Example | What it runs |
|---|---|
| [`basic_fluid`](docs/examples/basic_fluid.cyr) | An SPH dam break, with the kinetic energy and the fastest particle every 10 frames |
| [`shallow_water`](docs/examples/shallow_water.cyr) | A splash in a shallow-water basin with Manning friction; it prints exactly what Rust's prints |
| [`multiphase`](docs/examples/multiphase.cyr) | Oil above water, with interface tension |

## Known limitations

- **SPH trajectories leave Rust's.** The f64 neighbour keys fix Rust's f32 precision loss at large coordinates, but
  near a cell boundary they can order a particle's neighbours differently. The sums then differ in their last bits,
  and a fast or chaotic scene grows that into different numbers: the SPH examples agree with Rust at frame 0 and not
  at frame 10 ([migration guide #7](docs/guides/migration-2.0.md#7-sph-neighbours-use-f64-keys)).
- **Water that runs down a slope** (the shallow-water solver):
  - `PvShallowWater_new`'s damping, 0.999, is per millisecond and takes the speed down to 1/e in a second, so on a
    slope S the water gets no faster than about g·S·(1 s). That suits a splash in a tank. For runoff, floods and long
    waves set `sw.damping = 1.0` and give `sw.manning_n` its values.
  - Take cells much smaller than h/S, h the depth: where the bed falls by a good part of the depth from one cell to
    the next, a sheet of water runs too slowly, at 0.71 of Manning's speed with dx = h/S and at 0.32 with 5·h/S. Both
    schemes do this. It is the price of holding a lake at rest over any bed
    ([Delestre et al. 2012](https://arxiv.org/abs/1206.4986)).
- **`sw.use_riemann = 1`** keeps the water's volume at steps up to `sw.cfl_dt(0.25)`. A longer one can take more from a
  cell than it holds, and then makes water. The default scheme keeps the volume whatever the step.
- **The two MPM solvers differ on purpose.** The 2D one is Rust's: bilinear weights, a transfer that loses energy, and a
  fluid's viscosity is checked and not used. The 3D one has none of that, but also no threads, and its step is the
  caller's to choose: no more than a part of dx/√((λ + 2μ)/ρ). A wall of either pushes and never pulls.
- **Speed:** at 2.0.0 the median benchmark took 4.4× Rust 1.3.0's time, from 0.76× (the small SPH solver steps and the
  DST grid steps are level or faster) to 37× (`create_particle_block`, on the freelist's large blocks). At 8 threads
  the SPH step gains 2.2–3.2×, where Rust's rayon gains 1.05–1.95× ([the record](docs/benchmarks-rust-v-cyrius.md)).
  2.1.0 takes 0.63 of 2.0.1's time at the median of 204 benchmarks, and none of them takes longer.

## Where it sits

pravash is a pure simulation library: no rendering, no scene loading. Its intended consumers are
[kiran](https://github.com/MacCracken/kiran) (water, smoke and fire effects),
[joshua](https://github.com/MacCracken/joshua) (fluid simulation) and [impetus](https://github.com/MacCracken/impetus)
(fluid–body interaction). badal, khanij, pavan, soorat and vanaspati depend on the Cyrius library today. pravash keeps
its own vectors, neighbour grid and grid solvers on the step path in place of hisab's
([ADR 0003](docs/adr/0003-local-stand-ins-for-library-gaps.md)), so a consumer's resolve carries only pravash and a
few stdlib modules.

## Building

Cyrius (the toolchain is pinned in `cyrius.cyml`):

```sh
cyrius deps                                 # vendor the stdlib and hisab (tests only) into lib/
cyrius build src/main.cyr build/pravash     # compile
cyrius test                                 # tests/*.tcyr: the parity harness and the ported Rust tests
cyrius bench                                # tests/*.bcyr
cyrius fuzz                                 # tests/pravash.fcyr: the JSON readers and the PRAVASH_LOG parser
cyrius audit                                # fmt, lint, docs, tests and benches
cyrius distlib                              # dist/pravash.cyr
```

CI and the release run only the commands above, `scripts/upstream_ledger.py --check` and
`python3 -I -B scripts/doc_examples.py .` (the docs' code blocks and the examples compile and run).
`scripts/golden/validate.py` recomputes the frozen golden corpus in Python. It calls the recorded glibc (2.44), so it
runs locally.

## Documentation

- [Migration guide: Rust 1.3 to Cyrius 2.0](docs/guides/migration-2.0.md)
- [Getting started](docs/guides/getting-started.md) (working on pravash)
- [Examples](docs/examples/)
- [CHANGELOG](CHANGELOG.md)
- [Port plan](docs/development/pravash-port-plan.md), [state](docs/development/state.md),
  [roadmap](docs/development/roadmap.md)
- [Port parity](docs/development/port-parity.md), [Rust-test ledger](docs/development/rust-test-ledger.md),
  [benchmarks against Rust](docs/benchmarks-rust-v-cyrius.md)
- [Architecture decisions](docs/adr/)
- [Contributing](CONTRIBUTING.md), [Security policy](SECURITY.md)
- The Rust 1.3.0 [README](https://github.com/MacCracken/pravash/blob/1.3.0/README.md), [architecture overview](https://github.com/MacCracken/pravash/blob/1.3.0/docs/architecture/overview.md)
  and [migration guide](https://github.com/MacCracken/pravash/blob/1.3.0/docs/development/migration.md), at the tag 1.3.0

## License

GPL-3.0-only. See [LICENSE](LICENSE).
