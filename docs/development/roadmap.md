# Pravash Roadmap

> Last updated: 2026-12-28 (2.2.0). Planned work only: what is done is in the [CHANGELOG](../../CHANGELOG.md), for 2.0.0
> and every Rust release before it.

2.0.0, the Cyrius library, was released on 2026-11-13. Its golden corpus (`tests/golden/`, frozen) records what Rust
1.3.0 did.

**How a change that moves a recorded row lands.** Most items below change results the corpus records. Such a change:
- states its divergence first, as an ADR 0002 row or a new ADR;
- adds reference tests: an analytic solution, a conservation law or a convergence order;
- puts its new outputs in derived rows that `validate.py` writes from its own transcription of the fix, as the
  `.d3.tsv` rows were written for the f64 keys and the `.d30.tsv` rows for the shallow-water repairs. It never patches
  a `.tsv` row or widens a tolerance class.

An item marked **(API)** adds to the public surface. It ships additively, as a new function or setter. A Cyrius
struct literal is positional, so a new field in an existing public struct would break consumers' literals.

## 2.x — the audits' remaining findings

2.0.1's hardening pass (the CHANGELOG) fixed what it found that keeps Rust's behaviour. The items below change it,
so each needs its ADR first. The 1.3.0 audit deferred most of them as larger design changes, and port plan D5 kept
them out of 2.0. The 1.1.0 audit's three deferrals are marked, and so are 2.0.1's findings (its review and its
external research).

### Time steps and solver reports (2.0.1)

- [ ] **`adaptive_dt`'s limits.** It has no acoustic limit Δt ≤ C·h/(c + v_max), no capillary limit for σ > 0, and
  its viscous limit h²/(6ν) reads the dynamic viscosity the step divides by ρᵢρⱼ as if it were kinematic. The
  stability constants are written for the smoothing length, about h/2 of pravash's support radius. Under that
  reading `water_2d`'s dt of 1e-3 is about 4× the acoustic limit.
- [ ] **A stiffness check.** `validate` checks only k > 0. Warn when c < 10·v_max, Monaghan's rule for about 1%
  density error.
- [ ] **Solver reports** (API). PCISPH and DFSPH return Ok whether or not they converged. Report the last solve's
  iterations and residual. DFSPH also lacks a warm start and a minimum iteration count.
- [ ] **Non-Newtonian caps.** The power law is uncapped as the shear rate → 0, and Bingham's cap is 1e6·μ_p, which is
  0 when μ_p = 0. Use Papanastasiou regularisation or an absolute μ_max, and feed it to the viscous time step.
- [ ] **MPM:** a stable-dt helper, Δt ≤ C·dx/(c_p + |v|). F reset to I outside det F ∈ [1e-4, 1e4] discards the
  volume; reset a fluid's F to √J·I instead. Neo-Hookean clamps J at 1e-10, so an inverted element gets a huge λ·ln J.
- [ ] **Phase field:** check dt ≤ dx²/(4Mε²) and ε ≳ dx, where today only a WARN past |φ| = 1.5 fires.

### Non-finite inputs Rust passes through (2.0.1)

- [ ] **MPM:** a NaN mass spreads NaN to its neighbours, and the step still returns Ok. FLIP zeroes a non-finite mass.
- [ ] **FLIP:** after one PV_ERR_DIVERGED the NaN pressure warm-starts the next solve, so every later step diverges.
  Clear it on that path, or document that the solver must be rebuilt.
- [ ] **`terminal_velocity`** returns Ok(NaN) when m·g or the drag term overflows; refuse a non-finite argument.
- [ ] **VOF `advect`** at dx = 0 with any motion runs 1,024 sub-steps and turns the interior NaN. Refuse the cell size.

### grid

- [ ] **Neumann pressure walls** (∂p/∂n = 0) for `FluidGrid`. All four pressure solvers use homogeneous Dirichlet
  walls. Needs a DCT, or ghost updates with the mean removed. `MacGrid` already uses Neumann walls.
- [ ] **A periodic pressure solve.** `BoundaryCondition::Periodic` still solves with Dirichlet pressure, and
  `sample_periodic` wraps with period `nx` where the ghost cells imply `nx − 2`. Needs wrapped indices or an FFT.
- [ ] **Divergence left after the projection.** The collocated compact Laplacian doesn't match the wide divergence
  stencil. `MacGrid` projects exactly; consider making it the default path.
- [ ] **`apply_ghost_fluid`'s sign and units.** σκφ/|∇φ| is a pressure times a length. Add σκ to the Poisson
  right-hand side, with θ-weighting.
- [ ] **Turbulence:** a per-cell Smagorinsky ν_t in place of the domain average, and k-ε's advection and diffusion
  terms (it has only its sources today).
- [ ] **The DST pressure solve's cost.** 2.0 caches the sines and eigenvalue terms per transform length (the DST
  plans: the 63 × 63 step takes 8.6 ms, against 1.3.0's 10.1 ms). The O(N²) sums remain, and an FFT-based DST removes
  them.

### sph

- [ ] **2D kernel normalisation** (API). poly6, spiky and viscosity use their 3D constants on z = 0 particles; the
  Wendland kernels are 2D. Needs a dimension on the solver or its config.
- [ ] **An external-force input** (API). `step` overwrites `acceleration`, so the viscoelastic and contact-angle
  forces are applied after it and integrated again.
- [ ] **δ-SPH has no lasting effect** (2.0.1). `apply_delta_sph` diffuses ρ, and the next step's summation
  recomputes ρ, which undoes it. The Molteni–Colagrossi form also lacks the hydrostatic correction. It needs a
  continuity-equation density option (Capabilities, below); document the limit now.
- [ ] **Negative free-surface pressure** (2.0.1). Summation density with p = k(ρ − ρ₀) goes negative at the free
  surface, and particles clump. Offer a clamp ρ ≥ ρ₀ for WCSPH, as SPlisHSPlasH does (API).
- [ ] **Neighbour lists.** A particle lists the 27 cells at its key ± 1 per axis, unfiltered: about 6× its true
  neighbours in 3D. Filter by h, and drop the empty z-layers in 2D. Run PCISPH's and DFSPH's loops on the solver's
  pool too; they are serial, as in Rust. (2.0 already took out the per-step `accels` allocations: a step takes no
  heap.)
- [ ] **The MLS gradient correction in 2D** is a no-op, because the 3×3 moment matrix is singular. Add a 2×2 path.

### mpm

The 3D solver (2.2.0, [ADR 0005](../adr/0005-the-3d-material-point-method.md)) has what the first two items ask for. They
stay for the 2D solver, whose rows are recorded.

- [ ] **2D: quadratic B-spline weights and APIC / MLS-MPM transfers.** The linear hat with PIC is dissipative.
- [ ] **2D: fluid viscosity in the stress** (1.1.0 audit, deferred again at 1.3.0: it may belong in the grid momentum).
- [ ] **3D: threads**, with the same bits for any number (asked for by tawami, its V4). Scattering to the nodes is the part
  that can't be split by particles.
- [ ] **3D: the longest safe step** as a function (V4), from the speed of sound, the particles' speed and viscosity.
- [ ] **3D: snow** after Stomakhin and others 2013 (V3). A US patent on the method for grains (US 10019827) turned up in a search
  and has not been read: that comes first.
- [ ] **3D: other libraries' points** pushed by the grid and pushing back (V5), for cloth and soft solids.
- [ ] **3D: sand gains volume** when it is pulled apart and pressed together again: the cone's tip forgets how far it was apart.
  Tampubolon and others 2017 keep account of it. The 2D solver does the same.
- [ ] **3D: JSON and Debug text** for the new types, when a consumer asks.

### coupling

- [ ] **FLIP's cells:** marked fluid, air or solid, with Neumann solid walls, on the MAC layout.
- [ ] **`particle_level_set` is brute force**, O(cells · N). Put it on the neighbour grid.

### shallow

- [ ] **Fully nonlinear Green–Naghdi.** The current dispersive option is a depth-weighted Peregrine operator.
- [ ] **Thin layers** (2.0.1). u = hu/h just above the dry threshold can spike and collapse dt. Use Kurganov–Petrova
  desingularisation. (The other half of this item, a draining limit so that the default scheme keeps its volume, is in
  2.1.0, ADR 0002 #31. The height clamp added water where a cell drained, and took it where water flowed onto a cell
  whose surface lay below its ground. It does neither now.)
- [ ] **The finite-volume scheme past `cfl_dt(0.25)`** (2.1.0). Its fluxes can take more from a cell than it holds, and
  the clamp at depth 0 then makes water, as in Rust. The default scheme's limit doesn't carry over as it is: the
  momentum fluxes of a face have to be cut with its mass flux (Bollermann, Noelle and Lukáčová-Medviďová 2011, the
  draining time step). It needs an ADR 0002 row.
- [ ] **Water thinner than the bed's step from cell to cell** runs too slowly, by the hydrostatic reconstruction
  (Delestre et al. 2012); the README's known limitations say by how much. A reconstruction that keeps the drive of thin
  water would lift it (API: a scheme choice).
- [ ] **Tracing in the hot loops** (1.1.0 audit, deferred for its cost). Measure a sakshi span inside the step
  first: `logging_b/span_on` takes 288 ns.

### bridge

- [ ] **A calibrated aeroacoustic model** (Proudman) for `tke_to_broadband_noise_db`. Today's scaling is only a
  relative cue.

## 2.x — the consumers

- [ ] **The intended consumers' first Cyrius builds:** kiran, joshua and impetus. badal, khanij, pavan, soorat and
  vanaspati have theirs, on 2.0.1. Each finding is an issue here.
- [ ] **The 1.3.x deprecation notice on crates.io** (port plan D1), pointing at the Cyrius library. crates.io still
  shows 1.3.0 with no notice (checked 2026-11-13).
- [ ] **3.0.0's removals:** `logging_init`, `logging_init_with_level` and `logging_init_profiling`, 2.0's names for the
  `pv_logging_init` functions, which goonj defines too
  ([the issue](issues/2026-11-15-logging-init-collides-with-goonj.md)). Things that also wait for a breaking release:
  `PvColumn` as the stdlib's `vec` (L13, below), and the `ai` configs in a bundle of their own.

### Capabilities (2.0.1's external research)

- [ ] **Boundary particles** for walls and rigid bodies (Akinci et al. 2012). Today's clamp-and-damp walls add no
  density, so wall particles are density-deficient.
- [ ] **Particle shifting** (Lind et al. 2012), against the clumping and voids of long runs.
- [ ] **A continuity-equation density** for WCSPH, with Fourtakas or Antuono density diffusion. This is what gives
  δ-SPH its effect.
- [ ] **Geometric (PLIC) VOF**, dimension-split, in place of the donor-cell scheme that smears the interface. Also a
  mass-conserving Allen–Cahn: the plain one shrinks drops.
- [ ] **A fixed-corotated MPM model with snow plasticity** (Stomakhin et al.), the inversion-robust standard.
- [ ] **A calibrated initial lattice:** `create_particle_block` takes the mass independently of the spacing, so
  Σm·W ≠ ρ₀ at t = 0 and the run starts with a pressure transient. Add a helper that sets m = ρ₀ / ΣW.

## 2.x — the stand-ins that are left

2.1.0 converted seven rows of the conversion ledger (port plan §8) to cyrius, ganita and bayan: L1, L2, L9, L14, L15,
L16 and L17. L7, the MLS 3×3 inverse, stays pravash's own. What is left, with what each waits for:

- [ ] **L10:** the hand JSON codecs → `#derive(Serialize)` and `#derive(Deserialize)`. The shapes they need are in
  cyrius 6.7.23. Waits for a strict derived reader: at 6.7.24 one takes a missing field, `null` or a string for a
  number, and text after the value.
- [ ] **L11:** the chrome://tracing writer → sakshi's Trace Event exporter. sakshi 2.6.0 has one. Waits for spans that
  carry their fields and a target.
- [ ] **L13:** `PvColumn` → the stdlib's `vec`, which has what it lacked since cyrius 6.7.21. Waits for 3.0.0: the
  column is a value inside pravash's public structs.
- [ ] **L8, with L3, L4, L5 and L6:** hisab back on the step path. Nothing upstream is missing since hisab 3.4.2 and
  cyrius 6.7.19. It is pravash's own decision now, because hisab in production scope reaches every consumer's compile:
  an empty program on pravash's sources took 4.1 s with hisab 3.6.0 and 1.2 s without (cyrius 6.7.24).
  - The vectors, the spatial hash, the DST and the CG would convert together, and every step row re-run, with the soak
    test.
  - L6 brings another DST algorithm, up to 67,000 ulp from 1.4.0's (port-parity §4.8). Its rows get a bound by
    the port-parity rule before their first comparison.
  - A smaller hisab bundle, with only what a step needs, would change the cost. None exists.

### Tracing and speed

- [ ] **Tracing from the worker pool.** sakshi's span stack belongs to the process, so the pool's threads emit
  nothing, and a span past 16 deep isn't recorded. A per-thread span stack is not yet filed.
- [ ] **Speed.** Against Rust 1.3.0 the median benchmark of 2.0.0 takes 4.4× the time, from 0.76× to 37×
  ([benchmarks](../benchmarks-rust-v-cyrius.md)). 2.1.0 takes 0.63 of 2.0.1's time at the median, most of it by the
  compiler. Rust's columns are frozen, so a new comparison with Rust needs both on one quiet machine.
