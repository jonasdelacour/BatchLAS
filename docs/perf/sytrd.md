# SYTRD and band reduction {#perf_sytrd}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-08 unless a section says otherwise

The tridiagonal reductions under `syev`: blocked one-stage (`sytrd_blocked` with its `latrd` panel)
and two-stage (`sytrd_sy2sb` dense to band, `sytrd_sb2st_hh` band to tridiagonal plus the \f$Q_2\f$
back-transform). Solver-level tier and band-width decisions are on @ref perf_syev.

## sytrd: the latrd implementation selector

`BATCHLAS_LATRD_IMPL=grid` selects the grid panel kernel in `latrd_lower_panel.cc`; any other value the single-group one. It is
read on every call.

## sytrd: the latrd grid-path threshold

The grid path gives several work-groups per matrix, at five device-scope barriers per panel column. **Gate:
`latrd_grid_min_n = 768`.** Time ratio against it (float, eigenvalues only): \f$n = 512\f$ 0.95-1.03, 768 1.41-1.43, 1024 1.24-1.94,
2048 3.63-4.10. The crossover is a barrier-latency property of the device; re-measure on new hardware
([eigenvector mode](syev.md#syev-latrd-grid-gate-confirmed-in-eigenvector-mode)).

## sytrd: the latrd grid kernel and its co-residency cap

Each panel column's trailing row range \f$[i+1, n)\f$ is split into \f$G\f$ contiguous blocks, one per work-group. The reductions
combine through global scratch in fixed group order, so results are deterministic.

The software barrier terminates only if every participating work-group is resident, so `choose_grid_launch` launches at most
`MAX_COMPUTE_UNITS` work-groups (one per SM). \f$G = 1\f$ runs the single-group kernel. It is off on Metal, which promises no
co-residency ([AdaptiveCpp Metal](../design/sycl-implementations.md#sycl-impl-metal-launch-limits)).

## sytrd: the vacuous latrd grid-groups A/B

The residency cap clamps `BATCHLAS_LATRD_GRID_GROUPS` to 1 at batch >= 128, so an A/B of it there compares a kernel with itself
(identical timings are the signature). `BATCHLAS_LATRD_GRID_FORCE_UNSAFE` bypasses the cap (it compiles in only with
`BATCHLAS_ALLOW_UNSAFE_ENV`): a launch that is not co-resident hangs without failing, so run it under `timeout`.

## sytrd: complex multiply in the latrd symv

A complex product with a NaN result calls `__mulsc3` unless `-fcx-limited-range` or `-ffast-math` is passed, and this build passes
neither. The recovery branch blocks unrolling in a latency-bound loop, so the symv in `latrd_lower_panel.cc` writes the complex
multiply in explicit real arithmetic. Converting the other complex multiplies made it slower
([agent guide, GPU kernel facts](../developer/agent-guide.md#11-gpu-kernel-design-facts-sm_89-mostly-general)).

## sytrd: rejected latrd symv loop shapes

Rejected after measurement: unrolling 8 and two rows per iteration (registers), and a \f$c > r\f$ term with one sub-group per column
(DRAM traffic rose). The open single-read design is at
[syev: the single-read panel symv](syev.md#syev-open-debt-the-single-read-panel-symv).

## sytrd: the rank-2k trailing update in the blocked reduction

\f$A_{22} \mathrel{-}= V W^H + W V^H\f$ is one `syr2k`, which touches only the triangle the panel loop reads, instead of two full GEMMs: the
update alone is 3.4–3.6× faster (float).

- **Route:** float on a native GPU backend, complex<float> on CUDA with cuBLAS. Double would fall to a host loop of one
  `cublasXsyr2k` per batch member, **7.8× slower** than the GEMM pair.
- **Complex float** goes through `her2k`, 1.043× end to end
  ([syev: her2k trailing update](syev.md#syev-her2k-trailing-update-for-complex-float-wp3)). Complex double is excluded, unmeasured.

## sytrd: her2k scratch fit headroom

The her2k fast route needs about \f$8 n_2^2 \cdot \text{batch}\f$ bytes of scratch against a `GLOBAL_MEM_SIZE / 4` budget. If it does not
fit, the backend falls to the host loop, so the call site asks the backend's fit predicate first, per panel, and keeps the GEMM
pair on a no.

## sytrd: no symmetrize after the rank-2k update

After the triangle-only update the upper triangle of \f$A\f$ is stale, and nothing symmetrizes it: every reader uses only the lower
triangle.

> **Note:** her2k forces \f$\mathrm{imag}(\mathrm{diag}) = 0\f$ on its block; the GEMM pair does not. So **cfloat results drift in the
> last bits between the two routes**.

## sytrd: the dense-to-band ormqr block-width hint

`sytrd_sy2sb` applies each kd-wide panel with `ormqr`, and passes \f$n_b = k_d\f$ as the WY block width. It is 1.19–1.36× faster at
\f$n \ge 1024\f$ and batch \f$\ge 32\f$, and slower elsewhere (0.67× at batch 8), so it is gated there. `BATCHLAS_SY2SB_ORMQR_NB`: unset uses
the gate, `0` or `off` never hints, a positive integer forces that width. The
[band width kd](syev.md#syev-the-two-stage-band-width-kd) is 32.

## sytrd: the Householder chase against the Givens chase

Stage 2 has two chases. The Givens chase (`sytrd_sb2st`, LAPACK `DSBTRD`) writes `tau = 0` and discards \f$Q_2\f$; the Householder chase
(`sytrd_sb2st_hh`) retains the reflectors. The Givens chase is about **5× more expensive** on this GPU (float, \f$n = 1024\f$,
\f$k_d = 32\f$: 366 against 67.5 ms), because it runs one 32-lane sub-group per matrix. Every solver uses the Householder chase.

## sytrd: the Householder chase work-group shape

The chase is sequential per matrix; the only parallelism inside one is the \f$\le k_d \times k_d\f$ window of the current step.
`kWg = 256` with a 2D (row, column-chunk) mapping puts 8 lanes on each window row. The schedule is plain sequential, not LAPACK's
pipelined order.

## sytrd: the Q2 back-transform design

\f$Z := Q_2 Z\f$ with \f$Q_2 = H_1 H_2 \cdots H_m\f$ in generation order. Reflectors act on rows, so columns of \f$Z\f$ are
independent.

- **Streaming:** one work-group per (batch item, column chunk) walks all reflectors; memory-bound.
- **Resident tile:** keeps a \f$C\f$-column tile of \f$Z\f$ in local memory.
- **Wave** (default): reflectors of one sweep act on disjoint rows and commute. `build_sb2st_hh_wave_offsets` recovers the runs,
  and \f$S\f$ sub-groups take them round-robin with one barrier per wave. At \f$n = 1024\f$, \f$k_d = 64\f$ the dependent chain is 8.5×
  shorter.

The eigenvector path applies \f$Z := Q_1 (Q_2 Z)\f$, about \f$4n^3\f$. Forming \f$Q_1 Q_2\f$ first costs about \f$5.3 n^3\f$.

## sytrd: sb2st back-transform tile width

For the single-sub-group tiled kernel, the tile width \f$C\f$ trades \f$V\f$ re-reads against footprint \f$n \cdot C \cdot \text{sizeof}(T)\f$. The
optimum tracks a footprint of about 8 KB (`kTargetLocalBytes = 8192`), capped at 4 columns. `BATCHLAS_SB2ST_BACK_TILE` takes a raw
value, where 0 selects the streaming kernel; `BATCHLAS_SB2ST_BACK_TILE_W` drives the wave kernel.

## sytrd: sb2st back-transform sub-groups per work-group

For the wave kernel, `subs` tracks the mean wave width, about \f$n / (2k_d)\f$: 8 is best at \f$n \le 512\f$, 16 at 1024 (103.5 against 123.8
ms). Tile and subs are a measured pair: forcing only one gives a geometry that was never measured.

## sytrd: sb2st per-type wave geometry

`sb2st_back_tile_for` and `sb2st_back_subs_for` return a per-type geometry, and 0 ("no opinion") where none was measured. The one
override is cfloat, \f$n = 512\f$: (2,4) is 1.136× faster than the heuristic's (8,8)
([syev: per-type geometry](syev.md#syev-per-type-sb2st-back-transform-geometry-wp4)).

## sytrd: the sb2st tuning-precedence trap

Precedence for the wave tile and subs: the env knob, the per-type constant, `tuning::`, then the budget heuristic. The per-type
constant sits **above** `tuning::` on purpose: `tuning::` is tuned for float only, and its optimum is slower for cfloat. No test
catches a swap.

## sytrd: the sb2st wave-knob spelling history

`BATCHLAS_SB2ST_BACK_WAVE=0` selects the single-sub-group tiled kernel. An unrecognised value, including a typo, keeps the wave path.

## sytrd: the latrd lower panel on device LA, an accepted miss

The device LA port is the only latrd lower-panel body. It compiles to the same instructions with fewer registers, so more blocks
fit on each SM, and that made sytrd up to 1.21x slower. `LATRD_LOWER_PANEL_SLM_FLOOR_*` is a local-memory floor (97 bytes per
work-item for float, 130 for complex<float>) that brings occupancy back down, at batch >= 512 and panels of at least 257 (float)
or 129 rows. With it the port takes 0.82-0.97x of the old time at n >= 512. Float n = 256 stays 1.19x slower, accepted
2026-11-05 as the cost of having one body.

## sytrd: open debts

- The 25% local-memory headroom in `sytrd_sb2st_cta.cc` (`lmem_budget = lmem_bytes * 3 / 4`) is unmeasured.
- Overlapping \f$Q_1 Q_2\f$ with `stedc` needs an out-of-order queue; unmeasured.
- The complex stage-2 retiling is tracked in
  [syev: open debt, complex stage-2 occupancy](syev.md#syev-open-debt-complex-stage-2-occupancy).
