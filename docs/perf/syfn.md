# syfn: matrix functions of Hermitian matrices {#perf_syfn}

> **Status:** current · composition only, untimed

`syfn` forms \f$ F = V f(\Lambda) V^H \f$ per batch item. gfn2-xTB needs it for
the Loewdin orthogonaliser \f$ S^{-1/2} \f$ and the density matrix \f$ P = C f(\varepsilon) C^H \f$
with Fermi occupations \f$ f \f$.

## syfn composition {#syfn-composition}

Two entries (`include/batchlas/blas/functions/syfn.hh`):

| Entry | Does | Writes |
|---|---|---|
| `syfn(ctx, A, F, fn, uplo, ws, info)` | `syev` on a copy of the `uplo` triangle of `A`, then `syfn_from_eigen` | `F`, in full; `A` untouched; `F` may be `A` |
| `syfn_from_eigen(ctx, V, W, F, fn, ws, info)` | \f$ F = V \operatorname{diag}(f(W)) V^H \f$ from given pairs, `V` \f$n \times m\f$ with \f$m \le n\f$ | `F`, in full; its storage span must not overlap `V`'s (checked) |

- **The function** is a value, `SyfnFunction<Real>{kind, weights}`: `inv_sqrt()`, `sqrt()`, `inverse()`, `exp()`, or `with_weights(span)` with
  `m * batch` real weights packed like the eigenvalues. Any other function (Fermi occupations included) is computed by the caller as
  weights. With `syfn(A)` weight \f$j\f$ pairs with the \f$j\f$-th smallest eigenvalue. The weights must be device-accessible.
  both entries check them (the deducing spelling's own pointer check cannot see inside the struct).
- **Two product forms.** For `InvSqrt`, `Sqrt` and `Exp`, \f$ f \ge 0 \f$, so the columns are scaled
  by \f$ \sqrt{f(w_j)} \f$ and one public `herk` (real: `syrk`) forms \f$ Y Y^H \f$: half the flops of a gemm.
  `Inverse` and `Weights` may be negative, so the columns are scaled by \f$ f(w_j) \f$ and one public
  `gemm` forms \f$ Y V^H \f$.
- **Output.** `F` is written in full and is exactly Hermitian. `uplo` names only the input triangle.
- **Out of domain.** \f$ \lambda \le 0 \f$ for `InvSqrt`, \f$ \lambda < 0 \f$ for `Sqrt`,
  \f$ \lambda = 0 \f$ for `Inverse` get weight 0: `F` is \f$ f \f$ on the rest of the spectrum (for an
  exactly singular `Inverse`, the pseudo-inverse). `info[b]` counts them, LAPACK-style positive.
  In `syfn`, `info[b] > n` means `syev` did not converge for that item (`info - n` is its status,
  `F` unspecified), the `sygv` convention. No threshold is applied: a rounding-level positive
  eigenvalue of a numerically singular overlap is inverted as is; screen it with the weights entry.
- **No route of its own.** There is one algorithm, so `syfn` has no `BATCHLAS_SYFN_ROUTE`; it runs wherever `syev`, `herk`/`syrk` and
  `gemm` do, and `syfn_buffer_size` throws `NoRouteError` where `syev` has no route.
- **Workspace:** `syfn_from_eigen` takes \f$ n m + m \f$ scalars per item, `syfn` \f$ 2 n^2 + 2 n \f$ plus `syev`'s own. An out-of-order `Queue`
  is safe.

## syfn tests {#syfn-tests-and-breaks}

`tests/syfn_tests.cc` builds each item as \f$ Q \operatorname{diag}(d) Q^H \f$ with a known \f$ d \f$, so every reference is a closed form.
The function has not been timed.
