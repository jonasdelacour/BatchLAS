# geev: eigenvalues of batched general matrices {#algo_geev}

> **Status:** current · TIMING_STATUS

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

TIMING_SECTION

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
