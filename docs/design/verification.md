# Verification library {#design_verification}

> **Status:** current · checked 2026-10-29 · tolerances calibrated 2026-10-09 on threadripper02
> (RTX PRO 6000, sm_120)

Tests and benchmark harnesses check results with one facility: residual checks as `MatrixView` statics, and `batchlas::verify` for the
tolerance policy and the LAPACKE references. In a test the entry point is `EXPECT_VERIFY(T, kind, n, value)` (`tests/test_utils.hh`), which
prints value, bound, kind and n on failure.

## Verification: decisions

- **Where:** residuals, orthogonality and backward errors are statics of `MatrixView<T, MatrixFormat::Dense>` (`src/util/matrix_checks.cc`);
  `include/batchlas/verify/tolerance.hh` has the bounds, `reference.hh` the LAPACKE references, which return `false` without LAPACKE.
- **Independent:** no routed operation (gemm, potrf, ...) is called.
- **Arithmetic** is promoted to double. Maxima propagate NaN, so a NaN anywhere fails the check.
- **Memory:** views must be host-readable, and the caller waits on its queue first.
- **Items:** `{0, batch/2, batch−1}` by default, an explicit list, or `all_items()`. A check returns the worst value over them.
- **Structure:** operands are read as stored; apply `triangularize` / `hermitize` / `symmetrize` to a copy first.
- **Inputs:** `fill_random`, `fill_random_spd`, `fill_random_pivoted`, `fill_graded_hermitian`, device-side and seeded.

## Checks on a device without fp64 {#verification-no-fp64-device}

The checks need double kernels, which a Metal build lacks (`BATCHLAS_HAS_DEVICE_FP64=0`). When
`ctx.device().supports_fp64()` is false, `check_queue()` (`src/util/matrix_checks.cc`) waits on the
caller's queue and returns a leaked per-thread CPU `Queue`, where every promoted allocation, kernel
and norm runs. A `malloc_device` operand must be copied first. Policy:
[AdaptiveCpp Metal](sycl-implementations.md#sycl-impl-metal-fp64-policy).

## Verification: tolerance kinds

`bound<T>(kind, n)` \f$= c \cdot f(n) \cdot \varepsilon(T)\f$, where \f$\varepsilon\f$ (`eps`) is the unit roundoff of T's real type:

| `Check` | Quantity | \f$f(n)\f$ | \f$c\f$ |
| --- | --- | --- | --- |
| `factorization` | \f$\lVert A - LL^{H}\rVert\f$, \f$\lVert PA - LU\rVert\f$, \f$\lVert A - QR\rVert\f$, \f$\lVert A - U\Sigma V^{H}\rVert\f$, over \f$\lVert A\rVert_F\f$ | \f$n\f$ (svd: \f$\max(m, n)\f$) | 16 |
| `solve` | \f$\lVert AX - B\rVert_F / (\lVert A\rVert_F \lVert X\rVert_F)\f$; trsm's normwise residual | \f$n\f$ | 16 |
| `blas` | componentwise backward error (gemm, gemv, spmm, rank-k, trmm) | \f$k + 2\f$ | 8 |
| `orthogonality` | \f$\lVert Q^{H}Q - I\rVert_F\f$, Householder or direct orthogonalization (geqrf, orgqr, `form_q`, `ortho`) | rows of \f$Q\f$ | 32 |
| `orthogonality_rotations` | \f$\lVert Q^{H}Q - I\rVert_F\f$, iterative eigen/singular vectors (Jacobi, steqr/stedc syev, syevx, stein, bdsqr, bdsdc, gesvd) | columns checked | 256 |
| `eigen_residual` | \f$\lVert AV - V\Lambda\rVert_F / \lVert A\rVert_F\f$ | \f$n\f$ | 32 |
| `values` | \f$\max \lvert \lambda - \lambda_{\mathrm{ref}} \rvert / \lVert A\rVert_2\f$ | \f$n\f$ | 32 |

- **Two orthogonality kinds:** Householder products are orthogonal to a few ulps per column; vectors from many rotation sweeps lose
  orthogonality with the sweep count.
- **Slack:** `EXPECT_VERIFY_SLACK(..., Slack{factor, reason})` scales a site's bound. Every factor above 1 needs the maintainer's decision.
  `BATCHLAS_VERIFY_RECORD=<path>` ([read raw](environment.md#environment-verify-record-is-read-raw)) appends every checked value to a file.
- **Pivot ratio:** at most 1 under partial pivoting, so `pivot_ratio_bound<T>()` \f$= 1 + 64\,\varepsilon(T)\f$.

## Verification: calibration

Each \f$c\f$ is the smallest power of two at least 4x the largest \f$\mathrm{value} / (f(n)\,\varepsilon)\f$ seen over about 239k rows of the test
binaries (2026-10-09, `BATCHLAS_VERIFY_RECORD`). The largest needs were 3.75 (`factorization`), 3.04 (`solve`), 1.28 (`blas`), 6.0
(`orthogonality`), 59.4 (`orthogonality_rotations`, graded bdsdc), 5.09 (`eigen_residual`) and 4.66 (`values`).

Factors above 1 (`git grep 'Slack'` in `tests/` lists every site): graded orthogonality in `tests/bdsdc_tests.cc` (8 in float: the repair's
Gram-Schmidt at \f$\kappa \sim 10^6\f$) and its float `svd_residual` (2), and `inv_sqrt` in `tests/syfn_tests.cc` (100: the forward error scales with
\f$\operatorname{cond}(A)\f$).

Kept outside the library: independent oracles for a convention no residual sees, two implementations of one op compared with each
other, and exact small-integer data.

## Verification: acceptance

Each residual has a passing correct input and one deliberate corruption per axis it reads (an element, `ld`, batch `stride`, the last item, a
NaN), each of which fails (`tests/verify_residuals_tests.cc`). One definition of each helper, and no `HAVE_LAPACKE` macro other than
`BATCHLAS_VERIFY_HAVE_LAPACKE`.
