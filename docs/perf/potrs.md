# potrs {#perf_potrs}

> **Status:** current · float and complex<float> measured on the RTX 4090 (sm_89), 2026-10-26

`potrs(A, B, uplo)` solves \f$AX = B\f$ from a Cholesky factor (contract:
[potrs and potri](potri.md#potrs-and-potri)). Two native families, no vendor family.

## potrs selection {#potrs-selection}

| family | driver | `can_run` (correctness only) |
|---|---|---|
| `fused` | both substitutions in one launch, B in local memory (`getrs_fused.cc`) | GPU, `nrhs <= 8`, B fits |
| `trsm` | two public `trsm` calls, each choosing its own kernel | always |

- float: `fused` wins from \f$n = 17\f$ up (1.1-2.8x). Up to \f$n = 16\f$ `trsm` wins at \f$\mathrm{nrhs} \ge 3\f$ and batch \f$\ge 2048\f$ (up to 1.8x).
- complex<float>: `fused` wins \f$n \ge 17\f$ at nrhs 1-4; `trsm` wins \f$24 \le n \le 128\f$ at nrhs 5-8 (up to 1.39x), and at
  \f$\mathrm{nrhs} \ge 2\f$ up to \f$n = 16\f$ (up to 2.6x).
- The step at 17 is trsm's: its kernel moves from the 16 to the 32 bucket and doubles its per-item time.

## The packed block solve {#the-packed-block-solve}

The fused kernel puts one work-group (64-1024 lanes, `getrs_fused_wg`) on each matrix and solves the
`nb = 16` diagonal blocks (below \f$n = 1024\f$) as a sub-group shuffle recurrence. Each right-hand side takes
a `w`-lane slot, up to `32 / w` columns at once; `NR <= 2` never packs. Results are bit-identical to the unpacked kernel. Gain:
1.1-1.8x at nrhs 3-8.

Traps:

- **Idle lanes must not divide.** `0 / d` fails the fast-division check and takes the slow path every
  step (1.4-1.6x at \f$\mathrm{nrhs} = 1\f$); the guard `on && l == s` keeps idle lanes out.
- **Registers are occupancy.** Packing code in \f$\mathrm{NR} \le 2\f$ pushed complex<float> from 40 to 44 registers, 9-10% slower.

**Open debt:** one work-group per matrix caps `fused` at 24 matrices per SM, where `trsm` puts several matrices in a group. Closing it
needs a thread-per-column fused solve.
