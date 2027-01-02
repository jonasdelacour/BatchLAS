# steqr: implicit QR/QL on symmetric tridiagonals {#algo_steqr}

> **Status:** current · checked 2026-11-01.

`steqr` computes \f$T = Q \Lambda Q^T\f$ by shifted implicit QR or QL sweeps of Givens rotations, as LAPACK
`dsteqr` [1]. A sub-group kernel (`steqr_cta`) serves \f$n \le 32\f$, a work-group kernel (`steqr_wg`) the
rest. Timings: [perf/steqr](../perf/steqr.md).

## steqr: the implicit shifted step

One step with shift \f$\mu\f$ is a chain of rotations: the first, from \f$(d_1 - \mu, e_1)\f$, creates an entry
outside the band, and each later one pushes it a row down until it leaves the matrix. Every rotation is
also applied to \f$Q\f$. \f$\mu\f$ is the Wilkinson shift, the eigenvalue of the end \f$2\times2\f$ block closest to the
corner. With it the iteration converges globally [2].

## steqr: choosing QR versus QL

QR converges the last diagonal entry of a block, QL the first. As `dsteqr` does, the solver converges the
smaller end first: QL if \f$|d_\ell| \le |d_h|\f$, else QR. The inverted rule loses relative accuracy on graded
input ([evidence](../perf/steqr.md#cta-steqr-chase-micro-structure-decisions)). `steqr_cta` has only a QL
loop: for QR it mirrors the block, runs QL and mirrors back.

## steqr: the relative deflation criterion

\f$e_i\f$ is set to zero when

\f[
e_i^2 \le u^2\,|d_i|\,|d_{i+1}| + \mathrm{safmin},
\f]

the test of `dsteqr`. Nothing scales with \f$\|T\|\f$, so small eigenvalues of a graded matrix keep their
accuracy; `safmin` only guards against underflow.

## steqr: safe scaling and the 2x2 solve

A block whose largest entry is near either end of the number range is scaled before the sweeps and
scaled back after. \f$2\times2\f$ blocks are solved in closed form (`laev2`).

## steqr: the CTA QL step

`implicit_ql_step` (`include/batchlas/device/lapack/steqr.hh`) chases the bulge upward through the band,
updating \f$d\f$ and \f$e\f$ explicitly. In the padded form
([full-warp partition](../perf/steqr.md#full-warp-partition)) every matrix in the sub-group runs as many
rotations as the longest one: those that are done apply exact identities, so the results do not change.
The shorter scalar recurrence of `dsteqr` was faster but failed to converge on a `stedc` leaf, and was
deleted ([STEQR: one QL step](../perf/steqr.md#steqr-one-ql-step)).

## steqr: the CTA kernel

One matrix per 4, 8, 16 or 32 lanes. Lane \f$i\f$ holds \f$d_i, e_i\f$ in registers and row \f$i\f$ of \f$Q\f$ in local
memory, so a rotation touches only its own row. The budget is \f$n\f$ times `max_sweeps` steps; an item that
exceeds it sets `info` to 1.

## steqr: the work-group kernel

`steqr_wg` repeats \f$n-1\f$ passes: list every unreduced block of the batch, sweep the blocks in parallel until
each deflates, replay the stored rotations on \f$Q\f$. `info` counts the off-diagonals left. `steqr_legacy` is
a separate copy, used only by NETLIB's `stedc`.

## steqr: routing, eigenvectors and output

`steqr_cta` runs for \f$n \le 32\f$ on a GPU with sub-group size 32, not on ROCm; otherwise `steqr_wg`. \f$Q\f$ starts
as the identity, or as the caller's matrix with `back_transform`. Pairs are sorted ascending by default.

## steqr: references

1. LAPACK `dsteqr`. https://www.netlib.org/lapack/double/dsteqr.f
2. J. H. Wilkinson, 1968. https://doi.org/10.1016/0024-3795(68)90017-7
3. E. Anderson, safe scaling, 2017. https://doi.org/10.1145/3061665
