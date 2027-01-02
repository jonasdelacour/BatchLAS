# syfn: matrix functions of Hermitian matrices {#algo_syfn}

> **Status:** current · checked 2026-11-01.

`syfn` evaluates \f$f(A)\f$ for a batch of Hermitian matrices from one eigendecomposition and one matrix
product. `syfn_from_eigen` does the second half for eigenpairs the caller already has. Contract and
timings: @ref perf_syfn.

## syfn: problem and the spectral definition

\f[
A = V \Lambda V^H \quad\Longrightarrow\quad f(A) = V f(\Lambda) V^H = \sum_{j=1}^{n} f(\lambda_j)\, v_j v_j^H .
\f]

| `SyfnKind` | \f$f(\lambda)\f$ | Domain |
| --- | --- | --- |
| `InvSqrt` | \f$\lambda^{-1/2}\f$ | \f$\lambda > 0\f$ |
| `Sqrt` | \f$\lambda^{1/2}\f$ | \f$\lambda \ge 0\f$ |
| `Exp` | \f$e^{\lambda}\f$ | all |
| `Inverse` | \f$\lambda^{-1}\f$ | \f$\lambda \ne 0\f$ |
| `Weights` | the caller's \f$u_j\f$ | all |

## syfn: two factored forms of the sum

- `InvSqrt`, `Sqrt` and `Exp` are never negative: with \f$Y = V \operatorname{diag}(\sqrt{f(\lambda_j)})\f$,
  \f$f(A) = Y Y^H\f$, a `herk` at about half the work of a general product.
- `Inverse` and `Weights` can have either sign: with \f$Y = V \operatorname{diag}(f(\lambda_j))\f$,
  \f$f(A) = Y V^H\f$, a `gemm`.

`Exp` is not scaled: it overflows when \f$e^{\lambda_{\max}}\f$ does, and `info` does not say so.

## syfn: out-of-domain eigenvalues

They contribute zero, and `info` counts them. For `Inverse` with an exactly zero eigenvalue this is the
pseudo-inverse. There is no threshold: an eigenvalue at rounding level is inverted as it is. When the
eigensolver fails, `info` is \f$n\f$ plus its status and the result is unspecified.

## syfn: the algorithm

Copy \f$A\f$, call `syev`, scale the columns of \f$V\f$, form the product, and make the result exactly Hermitian by
copying the lower triangle over the upper. \f$A\f$ is not changed.

The result is \f$f(A + E)\f$ for an \f$E\f$ of rounding size [1], up to a rounding error of order
\f$\varepsilon \max_j |f(\lambda_j)|\f$. What remains is how sensitive \f$f\f$ itself is, such as
\f$\lambda^{-1/2}\f$ near zero.

## syfn: the given-eigenpair form

`syfn_from_eigen` takes \f$m \le n\f$ columns and \f$m\f$ values in any order. The columns need not be orthonormal:
orbitals \f$C\f$ with occupations \f$u\f$ as `Weights` give the density matrix \f$C \operatorname{diag}(u) C^H\f$.

## syfn: mapping to kernels

`syfn` has no route of its own; `syev`, `herk` and `gemm` choose theirs. Workspace per item is \f$2n^2 + 2n\f$
elements plus `syev`'s, and \f$nm + m\f$ for `syfn_from_eigen`.

## syfn: references

1. N. J. Higham, *Functions of Matrices*, SIAM, 2008. https://doi.org/10.1137/1.9780898717778
