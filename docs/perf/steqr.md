# STEQR (CTA solver) {#perf_steqr}

> **Status:** current · RTX 4090 (sm_89)

`steqr_cta` solves one tridiagonal problem per chunk of `P` lanes, \f$P \in \{4, 8, 16, 32\}\f$, so a warp holds \f$32/P\f$ problems. The device
solve (`include/batchlas/device/lapack/steqr.hh`) also runs inside the fused small-n SYEV kernel and at the stedc leaves. The algorithm
is @ref algo_steqr; this page holds the lane-scheduling decisions and their numbers, measured with the kernel alone at batch
32,768-65,536.

## Lockstep flat solver

The nested solver (`steqr_cta_solve_nested`) realigns the chunks of a warp only at loop exits, so the warp pays the slowest chunk's
sweep count per eigenvalue. `steqr_cta_solve_flat` settles every chunk, then chases all sweeps in one pass. Results are bitwise
equal.

### What ships: `kSteqrCtaFlatPays`

```cpp
template <typename T, size_t P>
inline constexpr bool kSteqrCtaFlatPays = (P == 16) || (P == 8 && std::is_same_v<T, double>);
```

| case | nested (us) | flat (us) | nested/flat |
|---|---|---|---|
| float n=4 V (P=4) | 32.8 | 38.9 | 0.84 |
| float n=16 V (P=16) | 489.5 | 450.9 | 1.09 |
| double n=3 V (P=4) | 379.9 | 498.7 | 0.76 |
| double n=12 V (P=16) | 11502.7 | 9736.2 | 1.18 |

`P = 4` loses: sweeps are one to three rotations. `P = 32` keeps the nested loops: one chunk per warp has nothing to realign.

### The sub-group-wide form (`steqr_cta_solve_lockstep`)

The emulated partition shuffles over the whole sub-group, so chunks must never diverge around a collective.
`steqr_cta_solve_lockstep` runs every phase under a sub-group vote with gated updates and a padded chase. On sm_89 it is bitwise
equal, 1.2-1.25x slower in float and equal in double. Non-NVPTX targets use it, and so does `device::steqr<tier::Cta<32>>` on an
unmasked partition, as in `device::stedc`'s leaves (1-7% slower there).

The leaves use it because of a compiler bug: the nested solver's exits each hold a convergence barrier, and in one very large
AdaptiveCpp kernel ptxas 12.8 ran out of them, spilled one and restored the wrong mask, so unrelated code returned NaN or
faulted. A consumer with a kernel that large should assemble with ptxas 13.3, which does not emit that restore.
`device::steqr<tier::Cta<32>>` on a masked partition and `device::syev<tier::Cta<32>>` still run the nested solver.

## Full-warp partition

On NVPTX, the native `chunked_partition` takes a runtime member mask, so ptxas wraps every collective in a convergence check. The
emulated partition (`make_partition<P, false>`) has no wrapper, but every lane must reach every collective. `steqr_cta` and the
fused `syev` kernel therefore clamp dead tail chunks onto a zero problem instead of returning:

- **`P = 32`** runs the nested loops unchanged; float n = 24 and 32 gain 1.07-1.09x.
- **`P < 32`** rebuilds the chunk-masked partition (`make_partition<P, true>`) on every backend that masks by default.
- **The generic backend** has no device partition and runs the lockstep solver.

### Rejected: full-warp variants

| Alternative | Result | Verdict |
|---|---|---|
| Warp chase at `P < 32` (native settle, warp vote, padded chase) | 0.72-0.93x float, 0.94-1.0x double | Rejected |
| Lockstep solver on NVPTX | float n=4 0.69x, n=8-16 0.78-0.81x | Rejected |
| `redux.sync` with a per-chunk mask | ptxas serialises the warp | Rejected; only with the full mask |

Partition-primitive changes are judged by real-kernel A/B, never by microbenchmark: rewrites that won microbenchmarks lost in these
kernels.

## Work-group multiplier

`cta_wg_size_multiplier` sets how many warps share a work-group. sm_89 runs at most 24 work-groups per SM, so one-warp groups stop at
24 of the 48 warp slots; two warps per group reaches the register limit. It changes only the launch shape. A caller's 0 means
"tuned".

| kernel | multiplier 2 | everything else |
|---|---|---|
| `steqr_cta` (`kSteqrCtaAutoWgMultiplier`) | float, `P = 8` and `P = 16` | 1 |
| fused `syev` (`kSyevCtaFusedAutoWgMultiplier`) | real float, `P = 8` and `P = 16` | 1 |

**Decision rule:** take 2 where it gains at least 3% at saturation and loses no more than 1% at batch 4,096-8,192. Float n = 12 and 16
gain 3-6%; double gains nothing. Multiplier 4 lost up to 28% where local memory binds.

## Small-n syev routing (measured, not shipped)

The fused kernel beats Jacobi on real float from n = 7 up (1.11-1.58x). The boundary nevertheless stays at 8 | 9: Jacobi keeps small
eigenvalues of graded SPD input to relative accuracy, and the fused kernel is only normwise accurate. Pin with
`BATCHLAS_SYEV_ROUTE=jacobi|cta_fused`.

## CTA STEQR: chase micro-structure decisions

The device building blocks live in `include/batchlas/device/lapack/steqr.hh`. None of these choices has a recorded before/after figure;
read them as reasons.

- **Givens rotation.** The in-range path forms \f$1/\sqrt{f^2+g^2}\f$ with a hardware reciprocal square root plus one Newton step;
  anything outside \f$(\sqrt{\mathrm{safmin}}, \sqrt{\mathrm{safmax}/2})\f$, NaN included, takes the scaled reference. \f$g = 0\f$ returns
  \f$(1, 0, f)\f$ through a select, not an early return.
- **Q cache leading dimension.** `LDQ == P` suits the standalone solver; the fused SYEV back-transform wants `P + 1`.
- **Padding rows are zeroed, not skipped,** so the chase runs unguarded on all \f$P\f$ lanes.
- **Streaming rotation apply.** Successive rotations share a column, which stays in a register.
- **Butterfly all-reduce.** Boundary searches use XOR-shuffle butterflies (no local memory, no barriers).
- **Registers carried along the chase** are written once after it, as selects. An `if` would diverge on every rotation.
- **Snapshots before the chase.** Broadcasts shuffle from immutable snapshots, not from `diag` and `offdiag`.
- **Unconditional shuffles** with a clamped source; the value is selected after.
- **QL versus QR as LAPACK `dsteqr` chooses** (QL if \f$|D_l| \le |D_{lend}|\f$), so a graded block converges its small end first. The
  inverted rule took about 2x the steps. QR runs as QL on the mirrored block
  ([Algorithm: choosing QR versus QL](../algorithms/steqr.md#steqr-choosing-qr-versus-ql)).

## STEQR: one QL step

The CTA solver has one form of the QL step, the explicit bulge chase `EXP`
([Algorithm: the CTA QL step](../algorithms/steqr.md#steqr-the-cta-ql-step)).

- **The `dsteqr` scalar recurrence (`PG`)** is 2-7% faster in most cells but does not converge on a stedc leaf
  (`StedcTest.NoEigenVectorsMatchesReferenceOnPoisonedWorkspace`, double, n = 600, `info = 1` at any sweep cap). Rejected.
- **Merging the nested, flat and lockstep solvers into one state machine** costs up to 1.06 in float. Rejected.
- The step stays inside its lambda: unwrapping it cost 1.02-1.035.
