# `logging_init` collides with goonj's: in a program with both, one library's logging setup silently replaces the other's

**Status:** 🟡 **OPEN**: what is left waits for a major version.
**2026-12-24 (2.1.0, cyrius 6.7.24):** the compiler is not what this waits for: a program still has one namespace. pravash
now has `pv_logging_init`, `pv_logging_init_with_level` and `pv_logging_init_profiling`, which reach pravash whatever else
the program includes (ADR 0002 #28). The unprefixed names stay as aliases, because removing them breaks consumers, so a
program with goonj still gets the warning, and `logging_init` there is still the last library's. The aliases go in 3.0.0;
goonj 2.4.0 did the same and keeps its own until its 3.0.0. Either one closes this.
**Was:** 🔴 OPEN: API name collision.
**Filed:** 2026-11-15, from soorat's Cyrius-port probe P11 (`soorat/scripts/probes/bundle/p11_full/`,
`bundle/run.sh p11`; `soorat/docs/development/port-parity.md` §1.4; ledger row L20). The same request is
filed in goonj as `goonj/docs/development/issues/2026-11-15-logging-init-collides-with-pravash.md`.
**Placement:** `src/logging.cyr`, `logging_init` (line 333). `logging_init_with_level` and
`logging_init_profiling` are not duplicated today, but they use the same unprefixed pattern.
**Severity:** **Low to medium.** A warning, not an error, but the losing library's init does the other's work.
**Affects:** pravash 2.0.1 together with goonj 2.3.2 (soorat's `fluids` + `acoustics`).

## Summary

`warning: lib/goonj.cyr:2030:1: duplicate fn 'logging_init' (last definition wins; first defined in lib/pravash.cyr)`

pravash's `logging_init` (`PRAVASH_LOG`, `info` by default, stdout, init-once) and goonj's (`GOONJ_LOG`, WARN
by default, stderr) do different things. With goonj after pravash, as in soorat's bundle order, a call to
pravash's `logging_init` runs goonj's.

## Suggested fix

Use pravash's prefix: `pv_logging_init` / `pv_logging_init_with_level` / `pv_logging_init_profiling` (the
`PvFlushGuard` type is already prefixed). This mirrors Rust's `pravash::logging::init`, which a module path
used to disambiguate. goonj is asked for the same. It's a public rename, recorded as an ADR 0002 row if it
lands.

## Measure / close

`sh run.sh p11` in `soorat/scripts/probes/bundle/` reports no `duplicate fn 'logging_init'`.
