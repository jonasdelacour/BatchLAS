# geev: eigenvalues of batched general matrices {#algo_geev}

> **Status:** current · timed on an RTX 4090 2026-12-31 (`7efbd1c`), see @ref geev-timing.

`geev` finds the \f$n\f$ eigenvalues of each square matrix of a batch, symmetric or not. It is LAPACK's
`?geev` [1] without eigenvectors: balance, reduce to Hessenberg form \f$H = Q^H A Q\f$, then run the
shifted QR iteration until \f$H\f$ is triangular (real matrices: quasi-triangular, with a
\f$2 \times 2\f$ block for each complex pair). The eigenvalues are complex for real input too, and come
in no particular order. A GPU queue runs the native kernel `wg`; a CPU queue calls LAPACKE.

## geev: one work-group per matrix

The kernel (`src/ops/geev/kernels/hqr.hh`) does everything in one launch, with one work-group per
matrix, so a matrix that converges early frees its lanes for the next one. The working copy sits in
local memory when it fits, with an odd leading dimension so that neighbouring lanes never share a
bank. A larger matrix is reduced in place in \f$A\f$. The lanes use work-group barriers and reductions
only, no sub-group operation, so the same kernel runs on CUDA, Metal and CPU devices.

| Step | LAPACK | How the lanes share it |
| --- | --- | --- |
| Scale into range | `?geev` | A power of two, only when the largest entry is near the end of the range. |
| Permute | `?gebal` | Each lane tests its own rows (columns) for isolation; the highest hit is swapped out. |
| Balance | `?gebal` | The lanes look for the next row and column worth scaling together, then scale it together. |
| Hessenberg | `?gehd2` | One reflector at a time; rows, then columns, are dealt out to the lanes. |
| QR sweeps | `?lahqr` | Francis double shift (complex: single shift); each \f$3 \times 3\f$ reflector takes two barriers. |
| Deflation | `?lahqr` | Each lane tests its own subdiagonals with Ahues and Tisseur's criterion [2]. |

A triangular matrix, also one hidden by a symmetric permutation, ends after the permutation step: its
eigenvalues are its diagonal, exactly. Balancing is by powers of two and adds no rounding [3].

Every tenth sweep without a deflation uses LAPACK's exceptional shifts, which matrices such as the
cyclic shift need. After \f$30 \max(10, n)\f$ sweeps the kernel gives up on what is left.

**Agreement between lanes.** A lane that left a loop one turn before the others would deadlock the
group. Every decision about a loop with a barrier in it is therefore taken from values that all lanes
read after the same barrier, or from an integer reduction; the one floating-point sum that steers a
loop is broadcast from one lane first.

## geev: results that need care

- **Not found.** `info` is \f$i > 0\f$ when the iteration gave up; the missing eigenvalues are among
  the first \f$i\f$ and read NaN, the others are valid.
- **NaN or infinity in the input.** All eigenvalues of that item are NaN and `info` is \f$n\f$. Other
  items are not affected.
- **Accuracy.** The computed values are exact for a matrix within a small multiple of
  \f$\varepsilon \lVert A \rVert\f$ of the balanced one. A defective or nearly defective eigenvalue moves far more
  than that: a \f$k \times k\f$ Jordan block spreads its eigenvalue by about \f$\varepsilon^{1/k}\f$.
  For Hermitian matrices `syev` is faster and has no such effect.
- **Eigenvectors** are not computed. Blocked reduction and aggressive early deflation, which pay for
  large matrices, are not implemented either.

## geev: timing {#geev-timing}

RTX 4090, one batch, milliseconds, matrices already on the GPU. PyTorch 2.16 is `torch.linalg.eigvals`
on the same GPU, which solves one matrix after the other.

| n | batch | float | PyTorch float | complex float | PyTorch complex float | double | PyTorch double |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 32768 | 0.58 | 8714 | 1.11 | 8740 | 14.3 | 11422 |
| 16 | 16384 | 0.92 | 7573 | 1.88 | 7988 | 22.5 | 9991 |
| 32 | 8192 | 1.86 | 7300 | 5.78 | 8539 | 37.6 | 10014 |
| 64 | 2048 | 5.52 | 3965 | 21.8 | 5497 | 58.8 | 5592 |
| 128 | 512 | 19.4 | 5212 | 75.5 | 6986 | 62.2 | 9513 |
| 256 | 128 | 74.9 | 3314 | 161 | 5171 | 183 | 5036 |

NumPy and PyTorch on that machine's CPU were timed too, but other jobs kept it busy, so those numbers are
not a reference: the fastest of them took 0.2 to 9.7 s for each of these batches.

- **Lanes per matrix.** Float: 32 to \f$n = 48\f$, 64 below 96, then 128. At \f$n = 128\f$, 32 lanes take 1.43
  times as long as 128. Double, which this GPU runs at 1/64 of float's rate, is the other way round: 128
  lanes take 1.96 times as long as 32 there (complex 2.31).
- **Local memory** makes float 1.6 to 5 times faster than the same kernel in place, at every order that fits.
  Double on this GPU is up to 2.3 times faster in place from \f$n = 64\f$ on (complex from 48). The kernel
  does not follow that, because it says little about GPUs with full-rate double precision.

## geev: tests {#geev-tests}

`tests/geev_tests.cc`, each kernel pinned: matrices built from known eigenvalues at every order 1 to 36,
around 64 and on both sides of the local-memory limit; permuted triangles exactly; badly scaled matrices
against the unscaled norm; norms at both ends of the range; the cyclic shift; rank one, zero and
identity; NaN and infinity; batch masks; 1024 identical items bit-identical.

## geev: references

1. LAPACK, `DGEEV`, `DGEBAL`, `DGEHD2`, `DLAHQR`, `DLANV2`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
2. M. Ahues and F. Tisseur, "A New Deflation Criterion for the QR Algorithm", LAPACK Working Note 122, 1997.
3. B. N. Parlett and C. Reinsch, "Balancing a Matrix for Calculation of Eigenvalues and Eigenvectors",
   Numerische Mathematik 13, 1969.
