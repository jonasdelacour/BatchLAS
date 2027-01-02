# geev: eigenvalues of batched general matrices {#algo_geev}

> **Status:** current · timed on an RTX 4090 2026-12-31 (`7efbd1c`), see @ref geev-timing.

`geev` finds the eigenvalues of each square matrix of a batch, symmetric or not. It is LAPACK's `?geev` without
eigenvectors. The eigenvalues are complex for real input too, in no particular order. A GPU queue runs the
native kernel `wg`; a CPU queue calls LAPACKE.

## geev: one work-group per matrix

The kernel (`src/ops/geev/kernels/hqr.hh`) does everything in one launch: permute and balance (`?gebal`),
reduce to Hessenberg form (`?gehd2`), then double-shift QR sweeps (`?lahqr`) until the matrix is
(quasi-)triangular.

- The working copy is in local memory when it fits; a larger matrix is reduced in place in \f$A\f$.
- A triangular matrix, also a permuted one, ends after the permutation: its eigenvalues are its diagonal.
- Every tenth sweep without progress uses LAPACK's exceptional shifts. The limit is \f$30 \max(10, n)\f$ sweeps.
- Only work-group barriers and reductions are used, so the same kernel runs on CUDA, Metal and CPU devices.
- All lanes must leave a loop together, or the group deadlocks. Every such decision is therefore taken from
  values that all lanes read after the same barrier.

## geev: results that need care

- `info` \f$= i > 0\f$: the iteration gave up. Missing eigenvalues are among the first \f$i\f$ and read NaN.
- NaN or infinity in the input: that item's eigenvalues are all NaN and `info` is \f$n\f$.
- The values are exact for a matrix within rounding of the balanced one. A nearly defective eigenvalue can still
  move far: a \f$k \times k\f$ Jordan block spreads it by about \f$\varepsilon^{1/k}\f$.
- For Hermitian matrices use `syev`: it is faster and more accurate.

## geev: timing {#geev-timing}

RTX 4090, one batch, milliseconds. PyTorch 2.16 is `torch.linalg.eigvals` on the same GPU, which solves one matrix
after the other.

| n | batch | float | PyTorch float | complex float | double | PyTorch double |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 32768 | 0.58 | 8714 | 1.11 | 14.3 | 11422 |
| 32 | 8192 | 1.86 | 7300 | 5.78 | 37.6 | 10014 |
| 128 | 512 | 19.4 | 5212 | 75.5 | 62.2 | 9513 |
| 256 | 128 | 74.9 | 3314 | 161 | 183 | 5036 |

- **Lanes per matrix.** Float: 32 up to \f$n = 48\f$, 64 below 96, then 128. Double is faster with 32 on this GPU,
  which runs it at 1/64 of float's rate.
- **Local memory** makes float 1.6 to 5 times faster than in place. Double on this GPU is up to 2.3 times faster in
  place from \f$n = 64\f$; the kernel ignores that, because other GPUs differ.

## geev: tests {#geev-tests}

`tests/geev_tests.cc` covers known eigenvalues at every order 1 to 36 and around the local-memory limit,
permuted triangles, badly scaled matrices, the cyclic shift, NaN and infinity, and batch masks.
