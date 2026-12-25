# scripts/golden: the golden corpus and its checks

The golden corpus, `tests/golden/<module>.tsv`, holds one row per call into Rust 1.3.0, with every float as its
IEEE-754 bit pattern (port plan §4 step 5). The parity harness (`tests/parity.tcyr`) replays every row against the
port and checks it within its tolerance class. The generated Cyrius sources come from the same recording, so no value
the port reads was typed by hand.

**The corpus is frozen at 2.0.0.** A Rust generator recorded it from `rust-old/` (Rust 1.3.0 with hidden dump
hooks) on glibc 2.44. Its rayon build checked that the thread count changes no byte. The generator and `rust-old/`
left the tree once the port was done, and both are at the tag 2.0.0 (commit 0f2b054). Nothing here runs Rust. What stays
is the corpus, the tools that check it, and the rows they derive:

```sh
python3 -I -B scripts/golden/validate.py .           # recompute every row; exit 1 on any difference
python3 -I -B scripts/golden/validate.py . --write   # rewrite the derived rows (.cr.tsv, .d3.tsv, .d30.tsv)
python3 -I -B scripts/golden/probe_tables.py .       # compile every generated value, compare its bits
python3 -I -B scripts/golden/cr_sweep.py .           # 209,062 random inputs of the correctly rounded math vs MPFR
```

`validate.py` calls glibc through ctypes for the class-C rows, so it runs on the recorded glibc (2.44), locally. The
CI runner's glibc differs. The format and the comparison rules are impetus's
(`/home/macro/Repos/impetus/scripts/golden/`), which are kimiya's and tanmatra's: every port's harness reads the same
files. This README records what is specific to pravash.

## Rules

- **A row is never patched in a `.tsv`.** The port's own answers live in the derived files: the `.cr.tsv` rows
  (ADR 0004), the `.d3.tsv` rows (ADR 0002 #2) and the `.d30.tsv` rows (ADR 0002 #30 and #31), which `validate.py
  --write` writes. A recorded value found wrong
  in Rust is fixed as Rust 1.3.x and recorded again, from the generator and `rust-old/` at the tag 2.0.0.
- **The recording was deterministic.** Two runs gave byte-identical files. The grids used only + − × ÷, `floor`,
  decimal parsing, bit construction and seeded xorshift. They never used a transcendental std method, a timestamp or
  a hash-map order.
- **Where the transcendentals came from.**
  - **glibc:** `sin`, `cos` (and `sincos`, which LLVM lowers `sin_cos` to), `atan2`, `hypot`, `exp`, `ln`, `log10`
    and `powf`. The binary imported them from glibc. Every TSV header records the glibc and the CPU class
    (`glibc 2.44 x86_64 fma`).
  - **compiler_builtins:** `cbrt`, linked into the binary from its `libm_math`, so those rows are platform-free.
    `validate.py` proves each one correctly rounded (port-parity §3).

| Generated | From | What |
|---|---|---|
| `src/constants.cyr`, `tests/constants_rows.cyr` | `constants.tsv`, 35 rows | 14 public constants and the 6 std float constants pravash uses, and the harness's lookup from each golden path to its value |
| `src/constants_private.cyr` | M4 part a | each ported module's private `const`, parsed from its Rust literal |
| `src/str_debug_data.cyr` | M7 part b | the 910 ranges of code points rustc 1.99.1's `<str as Debug>` writes as `\u{…}` (Unicode 17.0.0), read char by char, each checked alone and after `a` |

## Format 1

Five header lines, then one row per call:

```text
fn <TAB> class <TAB> inputs <TAB> outputs <TAB> note
```

- **Header:** `# pravash golden corpus, format 1: <module>`; `# recorded: <source>; libm: <platform>. …`; the
  frozen note (in a derived file, its regenerate command); the column legend; `# rows: <n>`.
- **Tokens** (space-separated; `-` when a list is empty):
  - `f:<16 hex>`: an f64 as its bit pattern, lowercase;
  - `i:<decimal>`: an integer, or a boolean as 0 / 1. A 64-bit word ≥ 2⁶³ (`as usize` of a huge value) reads
    negative;
  - `e:<Enum>.<Variant>`: an enum variant;
  - `s:<percent-encoded UTF-8>`: a string (every byte outside printable ASCII, and `%`, as `%XX`);
  - `n:`: `None`;
  - `E:<Variant>`: `Err(PravashError::<Variant>)`, with the payload not compared;
  - `v:<len>`: a sequence, whose element tokens follow.
- **Classes** (port plan §5): A exact (NaN matches any NaN), B ≤ 2 ulp, C an ulp bound per function set by the
  step 8 baselines, D relative ≤ 1e-12 or a bound set before the first comparison, S a solver step from a state
  (per field the bound of its path: the harness's `_par_c_bound` gives it per function, 0 for the shallow-water
  step and for the grid step on every projection, the DST's against the correctly rounded rows where glibc misrounds a
  sine or cosine). Reference (R) checks are the ported tests' own tolerances, not golden rows.
- **The note** is a human rendering of the same call, for review only; the harness ignores it.

## The correctly rounded rows (ADR 0004)

`tests/golden/<module>.cr.tsv` holds the rows whose outputs change when every exp, ln, log10, sin, cos, hypot,
pow and atan2 result in 1.3.0's operations is correctly rounded. It is impetus's format (its ADR 0011), written
by `validate.py --write` from MPFR (`mpfr_ref.py`, libmpfr.so.6 through ctypes). It has five header lines, then:

```text
fn <TAB> inputs <TAB> corrected outputs <TAB> note
```

- **The key:** fn and inputs are the golden row's fields, byte for byte. The harness compares that row against
  the corrected outputs, and a pass is *accepted (ADR 4)*.
- **The note:** 1.3.0's own outputs, then each call glibc misrounded:
  `<fn>(<args>) glibc f:… correctly rounded f:…`.
- **A module with no such row** has no `.cr.tsv`, and `modules.txt` never lists one.

## The f64-key rows (ADR 0002 #2)

`tests/golden/<module>.d3.tsv` holds the rows whose outputs change on f64 neighbour keys, the D3 switch of M5 part e:
every `sph::cell_key` row of `math`, and the `SphSolver::neighbor_lists` and solver step rows of `sph` whose
lists change. Rust 1.3.0 hashes f32 positions (hisab 1.4.0); the port keys f64 positions by floor(x · fl(1/h)) as i64,
hisab 3.x's cell, and lists the cells at a particle's key ± 1 per axis. `validate.py --write` writes the file from
its own transcription of that grid (`nb_build64`: a dict of cells and integer offsets, where the port sorts runs and
searches them), with 1.3.0's operations otherwise unchanged. The format is the `.cr.tsv` one:

- **The key:** fn and inputs are the golden row's fields, byte for byte. The harness compares that row against these
  outputs, and a pass is *accepted (ADR 2)*.
- **The outputs** of a `neighbor_lists` row are the f64 grid's dump: its cell size (h), the point and cell counts,
  each point's key and the lists. 1.3.0's dump also held the f32 positions, so every such row is here.
- **The note:** `1.3.0 (f32 keys)` and the start of 1.3.0's own outputs.
- **`coupling.d3.tsv`** (M6 part a, ADR 0002 #23) holds the `drag_from_particles_indexed` rows whose sum the f64 keys
  reorder. Rust 1.3.0 fills a hisab `SpatialHash` with f32 positions. The port's cells-only grid keys them in f64
  and walks the block in the same (x, y, z) cell order. validate.py's `cp_query64` transcribes that grid from its
  definition: a dict of cells, and the block's occupied keys in sorted order.
- **A module the switch doesn't change** has no `.d3.tsv`.

## The shallow-water rows (ADR 0002 #30 and #31)

`tests/golden/shallow.d30.tsv` holds the rows of `shallow.tsv` that two repairs of 2.1.0 change: `is_breaking` and
`step` rows where only the surface is steeper than the breaking threshold (#30), and `step` rows in which a cell is
asked for more water than it holds or water flows onto a cell whose surface lies below its ground (#31).
`validate.py --write` writes it from its transcription of 1.3.0's step with the two rules switched on (`SW_FRONT`,
`SW_DRAIN`); with them off, the same code reproduces every recorded row. The format and the key are the `.d3.tsv` ones,
a pass is *accepted (ADR 2)*, and the note says which of the two moves the row, then gives the start of 1.3.0's own
outputs.

## validate.py

Standard library plus MPFR (for the correctly rounded rows), through ctypes. It never runs
Rust:
- it parses every file (header, row count, five fields, classes, tokens) and checks that `modules.txt` lists
  exactly the files present;
- it checks `constants.tsv` against the literals of `src/constants.cyr`;
- it recomputes every class-A/B `math` row in Python, in Rust's operation order;
- it recomputes every `buoyancy`, `vortex` and `bridge` row, the class C ones through glibc (ctypes) for the record
  and MPFR for their correctly rounded rows (`vortex.cr.tsv`, `bridge.cr.tsv`);
- it decodes every `json` document again with Python's `json` (a correctly rounded float parse) under serde's
  derive semantics, and compares its verdict and values with serde_json's (the generator used serde_json's
  `float_roundtrip` feature);
- it recomputes every `common` row in Python, in Rust's and glam's order: the validation rules, the defaults, the
  vector arithmetic, and the particle arena through a transcription of its free-list logic (the token layouts
  and the arena's op codes are in the generator's `m_common.rs`, at the tag 2.0.0);
- it recomputes every `shallow`, `grid`, `vof` and `phase_field` row through Python transcriptions of the solvers:
  the shallow-water step, the VOF advection and the phase-field step,
  the grid's samplers, advections, diffusion, forces, walls and four pressure solves (hisab 1.4.0's DST, IDST
  and CG among them), and the k-ε model, the ghost fluid and the MAC grid, with glibc's transcendentals for the
  record and MPFR's for the correctly rounded rows
  (`grid.cr.tsv`: the rows whose DST uses a sine or cosine glibc misrounds);
- it recomputes every `sph` row (part a: the kernels, the equations of state, the viscosity models), with glibc's ln and
  pow for the record and MPFR's for the correctly rounded rows (`sph.cr.tsv`); and part b's neighbour lists, from a
  transcription of `build_neighbors` on a dict of cells (f32 keys and probes, the kept grid), and the z-order sort
  (the Morton codes, stable on input index); and part c's brute-force sums, free step, block, split (glibc's sin and
  cos for the record, MPFR's for `sph.cr.tsv`) and merge; and part d's physics extensions, the 3×3 inverse
  (hisab 1.4.0's LU) and the contact angle (its cosine from glibc and MPFR); and M5's solver step, on the grid
  transcription, each scene's trajectory cached across its frames, and its PCISPH, DFSPH and multiphase steps; and,
  for the f64-key rows, every list-dependent row again on `nb_build64` (M5 part e);
- it recomputes every `coupling` row (M6 part a):
  - the shapes, the bodies' signed distances and normals, the two-way coupling, both integrations, the brute-force
    drag and the level set, in Rust's and glam's order;
  - the indexed drag on a transcription of hisab 1.4.0's f32 `SpatialHash` and its `query_radius`, and again for
    `coupling.d3.tsv` on the port's f64 grid;
  - the two decoders under serde's externally tagged struct-variant semantics;
  - (M6 part b) the `FlipSolver`: P2G, the projection's Gauss–Seidel sweeps with their early stop, both G2P forms and
    the advection, each trajectory cached across its frames, and the scenarios' segments;
- it recomputes every `mpm` row (M6 part c): validation, the 2 × 2 SVD, the three stresses, the Drucker–Prager
  projection and the step. The transcendentals (hypot, atan2, sin, cos, ln, exp) come from glibc for the record and
  from MPFR for the correctly rounded rows, `mpm.cr.tsv`: the stress and step rows whose outputs change when every call is
  correctly rounded, each with the first misrounded calls in its note. The step trajectories are cached across their
  frames, per source of transcendentals;
- it recomputes every `compute` row (M7 part a): the f32 packing and unpacks (ctypes' f32), the kernel-parameter
  decoders under serde_json's f32 and u32 reads (each decimal rounded to f32 once, in exact rationals, refused when that
  is ±∞), the closed-form derivatives, and hisab 1.4.0's reverse-mode tape op for op on glibc's functions. The Tait
  derivative's pow comes from MPFR for the correctly rounded rows too, and changes no row, so there is no `compute.cr.tsv`;
- it recomputes every `ai` row (M7 part b): the defaults, serde's derive reads of the two configs (Python's json, a lone
  surrogate refused as serde_json refuses it), serde_json's string escaping, and Rust's `Debug` in both shapes, with
  `<str as Debug>`'s `\u{…}` set from `src/str_debug_data.cyr`. That table is itself checked against the general
  categories of Unicode 17.0.0, rustc 1.99.1's version (`unicode-17-categories.txt`, taken from cyrius 6.7.18's stdlib
  and frozen, because later releases carry Unicode 18), apart from Rust: every code point Rust's printable
  rule escapes and every Mn and Me must be in it, and the rest must be Mc or Lo (Other_Grapheme_Extend);
- it recomputes every `logging` filter row through its own transcription of tracing-subscriber 0.3.23's `EnvFilter`
  (the directive state machine, quirks kept, the longest-prefix match, the lenient default), and checks each trace
  row's form: spans exited in nesting order, each a pravash span with its declared fields, each event a pravash warning
  under its module's target with its fields (M7 part b);
- it recomputes every glibc class-C row by calling the same glibc functions through ctypes;
- it proves every `cbrt` row correctly rounded, with exact rationals;
- it recomputes the derived rows, and fails if any differs from what is committed.

A tampered row fails it.

## probe_tables.py

The step between the generated sources and the harness. For every `constants.tsv` row it derives the Cyrius name
(the generator's `t_constants::cyr_name` rule), writes `build/probe_tables.cyr`, which includes `src/constants.cyr` and prints each
value's bits, builds it with the project's `[deps]`, runs it, and compares with the row. It does the same for each
private constant in `src/constants_private.cyr`, against the Rust literal in the `# Rust:` line above it. A row with
no generated value, a value with no row, a build warning, or one differing bit fails it.
