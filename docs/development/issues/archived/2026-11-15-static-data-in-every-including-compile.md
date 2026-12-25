# Tidy-up: dist/pravash.cyr puts ~81 KB of static data into every compile that includes it

**Status:** ✅ **CLOSED in 2.1.0** (2026-12-24).
**What closed it:** pravash's own static data is 10,528 B, 81,472 B in 2.0.1 (the 128 KiB pad and the compiler's report,
as below, the leaves' share taken off):
- the correctly rounded tables are gone: `src/mathx.cyr` calls ganita's functions, whose tables the stdlib holds once for
  every library in a program;
- `_pv_tr_buf` is a freelist block that exists while a trace is open. Without memory for it `pv_logging_init_profiling`
  returns 0 and counts as no init (`tests/logging.tcyr`);
- `_PV_STR_DEBUG_ESC` is `u32[1820]`, 7,280 B, with the same values. `src/ai.cyr` stays in the core bundle: a `[lib.ai]`
  profile would take public names away from those who include `dist/pravash.cyr`, which is a change for 3.0.0.

A whole compile shrinks by less, because the stdlib leaves that pravash asks for grew from cyrius 6.7.18 to 6.7.24
(29,560 to 83,744 B, ganita's tables among them): pravash with its leaves went from 111,032 to 94,272 B.

**Was:** 🟡 OPEN — tidy-up (not blocking).
**Filed:** 2026-11-15, from soorat's Cyrius port, M5 part d (`soorat/docs/development/port-parity.md` §6.7; ledger row
L25).
**Placement:** `src/logging.cyr` (`_pv_tr_buf: u8[8192]`), `src/str_debug_data.cyr` (`_PV_STR_DEBUG_ESC: i64[1820]`,
read by `src/ai.cyr`), and the correctly rounded tables (`_pv_cr_*`, `_PV_CR_LN_T`).
**Severity:** **Low** for most consumers; it shapes how soorat's tests are laid out.
**Affects:** pravash 2.0.1's `dist/pravash.cyr`.

## Summary

The compiler warns when a compile's static data passes 128 KiB ("large static data … consider alloc() for buffers
>4KB"), and soorat's gate counts that warning. Measured on soorat's test compile (a known 128 KiB pad, then the
reported total minus the pad):

| Compile | Static data |
|---|---|
| soorat's library and `cyrius test`'s leaves | 45,368 B |
| + `dist/pravash.cyr` | 126,904 B (+81.5 KB) |
| + soorat's fluid renderers and its replay harness | 127,848 B (3.2 KB under the advisory) |

Of pravash's ~81 KB:
- `_pv_tr_buf: u8[8192]` (8 KB): the trace sink's buffer, written only while tracing is on;
- `_PV_STR_DEBUG_ESC: i64[1820]` (14.5 KB): the `{:?}` escape ranges, read only by `src/ai.cyr`;
- the correctly rounded math tables (`_pv_cr_sct`, `_pv_cr_atant`, `_pv_cr_exp2t`, `_PV_CR_LN_T`, …, ~54 KB), which
  pravash's own results need.

A consumer that renders pravash's particles (soorat's `fluids`) carries the first two without calling them.

## Suggested fix

- Allocate the trace buffer on first use (`alloc` when tracing starts), as the advisory suggests for buffers past
  4 KB.
- Keep `src/ai.cyr` and `src/str_debug_data.cyr` out of the core bundle: a `[lib.ai]` profile, as ushma's `[lib.ai]`
  does, so a consumer without the AI surface doesn't include the table.

Together these free ~22.5 KB in every including compile.

## Measure / close

In soorat: `tests/parity_fluids.tcyr` with a `var _pad: i64[16384];` added, under `cyrius test --bounds`; the reported
static data minus 131,072 drops from 127,848 by the bytes removed.
