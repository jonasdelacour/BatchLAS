# syevd: the in-kernel divide-and-conquer eigensolver {#algo_syevd}

> **Status:** current · checked 2026-12-10 against `include/batchlas/device/lapack/syevd.hh`.

`device::syevd<J, UL, tier::Blocked<32>>` is xSYEVD inside a user kernel: one symmetric or
Hermitian matrix per `WorkGroup<256>`, the eigenvalues ascending and, with
`JobType::EigenVectors`, the eigenvectors over A. It is the `tier::Blocked<NB>` body of
`device::syev` (@ref algo_syev) with the tridiagonal QL/QR (@ref algo_steqr) replaced by divide and
conquer (@ref algo_stedc). With eigenvectors `syev` on a `WorkGroup<256>` runs this same
kernel; only narrower groups and values-only `syev` use QL. Timings are in @ref perf_stedc.

## syevd: the pipeline

1. `sytrd<Lower, Blocked<32>>` reduces A to a tridiagonal \f$T = Q^H A Q\f$; Upper input is
   mirrored into the lower triangle first. A Hermitian \f$T\f$ becomes real through the phase
   similarity \f$S\f$.
2. `stedc<EigenVectors, Blocked<1>>` solves \f$T = Z \Lambda Z^T\f$ into a real \f$Z\f$ (a complex
   matrix's \f$Z\f$ goes to scratch and is lifted, \f$Z := S Z\f$).
3. `ormqr` applies the reflectors: \f$V = Q Z\f$. The pairs are sorted last.

For a real type `sytrd` and `ormqr` run level 3 on `stedc`'s tile configuration
(`RegTiled<64, 64, 16>`), a complex one on the default
([timings](../perf/stedc.md#stedc-syevd-after-the-sytrd-and-merge-rework)).

Without vectors, `syevd` runs `stedc<NoEigenVectors>`, which forms the vectors in its own
workspace ([stedc: eigenvalues-only still builds eigenvectors](../perf/stedc.md#stedc-eigenvalues-only-still-builds-eigenvectors)),
and skips the lift and `ormqr`. W is bit for bit that of the run with vectors. This departs from
LAPACK, whose xSYEVD with jobz = N calls xSTERF: in one work-group the QL sweep is serial and
latency-bound: it cost 0.9-1.75x of `syevd` with vectors, and 2.2-2.8x the real time for
complex input, where the kernel holds one work-group per SM
([stedc: complex syevd](../perf/stedc.md#stedc-complex-syevd)). The price is \f$n^2\f$ reals of
workspace and W that is no longer `syev`'s.

`syev_blocked_run` (`syev.hh`) is the one driver: it takes the tridiagonal step as a type
(`SteqrStep` or `StedcStep`), which names the step's workspace and whether it
writes a real \f$Z\f$.

## syevd: the in-group stedc

The work-group runs xLAED0's tree, level-synchronous:

- **Scale.** \f$(d, e)\f$ are scaled by \f$2^{-\lfloor \log_2 \max(|d|, |e|) \rfloor}\f$ entry by entry
  with `ldexp` (the factor alone overflows when the largest entry is subnormal), which is exact,
  and the eigenvalues are scaled back. LAPACK's xSTEDC scales too; the host `stedc` does
  not, so host and device no longer agree bit for bit. A matrix scaled by a power of two gives
  the same vectors.
- **Tree.** Every node splits at half (left \f$\lfloor s/2 \rfloor\f$) until all leaves are at most
  32, so the \f$2^L\f$ leaves sit at one depth; each boundary tears
  \f$d_{m-1}, d_m \mathrel{-}= |e_{m-1}|\f$.
- **Leaves.** `steqr<Cta<32>>` (its lockstep solver), one leaf per sub-group, with Q in local memory
  (8 KB per fp64 leaf). The leaves reuse the merge gemm's local staging, so as many run at once as fit there
  (`leaf_slots`, 2 for both precisions); no extra local memory is taken.
- **Merges.** Level by level. Element-wise phases (the rank-one vector, the sort, the gather and the
  back-transform's copies) run flat over every merge of the level with one barrier each. The
  secular roots, the Löwner rescale and the vector normalization run flat over the level's
  \f$\sum_k dd_k\f$ indices, dealt round robin to the work-items: one item per index and no
  collective. `laed2` and the in-group gemm stay work-group collective, merge by merge: at most
  \f$n / 32\f$ of each. The gemm is two products, one per half, over the columns that are nonzero
  in that half (xLAED2's column types). A merge leaves its eigenvalues unsorted; `stedc` sorts
  after the last one, `syevd` after `ormqr`.

The previous device `stedc` tore every off-diagonal (\f$1 \times 1\f$ leaves) and merged node by
node, \f$n - 1\f$ serial merges, about 2,500 barriers at \f$n = 320\f$. Its deflation rotated
adjacent poles less than the tolerance apart; `laed2` now uses xLAED2's \f$|t c s|\f$ test, without
which exactly repeated eigenvalues stalled a secular root
([evidence](../perf/stedc.md#stedc-the-pair-deflation-test)). Kept unchanged: the absolute
deflation tolerance, the Gu-Eisenstat rescale, the Blue `nrm2`, `laed4`, and `info` = 1 when a root
reaches `max_sec_iter` (now also when a leaf does not converge).
`bdsdc` runs this `stedc` on its Golub-Kahan tridiagonal.

## syevd: workspace

Per matrix: \f$Z\f$ (\f$n^2\f$), then one slice the stages take in turn, the largest of `sytrd`'s,
`stedc`'s (\f$2n^2 + 19n\f$ reals and integers: \f$Q'\f$, the gathered columns and the per-merge
vectors) and `ormqr`'s. That is about \f$3n^2\f$ elements against \f$1.2n^2\f$ with the QL solver
(0.8 MB more per matrix at \f$n = 320\f$, fp64). A complex matrix adds a real \f$n^2\f$ for
`stedc`'s \f$Z\f$. Without vectors there is no \f$Z\f$ outside the slice, but `stedc`'s part of it
holds its own \f$Z\f$: \f$3n^2 + 19n\f$ reals and integers. Local memory is `stedc`'s gemm
staging (`RegTiled<64, 64, 16>`, 16 KB in fp64) or `sytrd`'s, whichever is larger: at most 16 KB
for a real matrix and 24 KB for a complex one.

## syevd: not provided

- No host route: the host `syev` keeps its routes until device `syevd` beats them by 1.10x at
  batch 128-4096.
- No `sygvd`: `potrf` and `sygst` are device routines, so the generalized problem composes in one
  kernel.
- One width: the tier needs `WorkGroup<256>` (the gemm configuration of `stedc`).
