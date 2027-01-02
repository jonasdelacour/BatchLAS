# ortho: orthonormal bases for batches of vector blocks {#algo_ortho}

> **Status:** current · checked 2026-11-01.

`ortho` replaces \f$k\f$ vectors of length \f$m \ge k\f$ by an orthonormal basis of their span, in place. A
second entry point first projects out an external orthonormal basis. Timings: @ref perf_ortho.

## ortho: choosing an algorithm

\f$\kappa\f$ is the condition number of the block, \f$u\f$ the unit roundoff.

| `OrthoAlgorithm` | Use when | Work |
| --- | --- | --- |
| `Cholesky` | well conditioned; orthogonality is lost as \f$\kappa^2 u\f$ | Gram matrix, `potrf`, `trsm` |
| `Chol2` (default) | \f$\kappa\f$ below about \f$u^{-1/2}\f$ | twice the above |
| `ShiftChol3` | \f$\kappa\f$ up to about \f$u^{-1}\f$ | shift, three times the above |
| `SVQB`, `SVQB2` | as `Cholesky`, `Chol2` | Gram matrix, `syev`, `gemm` |
| `CGS2` | numerically full rank | two projections per vector |
| `Householder` | any | `geqrf`, `orgqr` |

On a non-GPU device every request runs Householder (@ref perf_ortho has the reason).

## ortho: problem and notation

`transA = NoTrans` means the vectors are the columns of `A`, otherwise the rows. Complex rows need
`ConjTrans`; `Trans` gives wrong results.

## ortho: CholeskyQR and CholeskyQR2

With the Gram matrix \f$C = A^H A = R^H R\f$, the basis is \f$Q = A R^{-1}\f$. One pass loses orthogonality as
\f$O(\kappa^2 u)\f$, and `potrf` fails when \f$\kappa^2 u \gtrsim 1\f$. A second pass starts from a nearly
orthonormal block and reaches \f$O(u)\f$ [1].

## ortho: shifted CholeskyQR3

`ShiftChol3` factors \f$C + sI\f$ with \f$s = 11\,p\,\varepsilon\,\|A\|_F^2\f$, \f$p = mk + k(k+1)\f$, which always
completes and brings \f$\kappa\f$ into CholeskyQR2's range [2]. The code's shift is at least twice the
published one, because it uses \f$\varepsilon\f$ and the Frobenius norm.

## ortho: SVQB

SVQB scales \f$C\f$ to unit diagonal and uses its eigendecomposition [3]:
\f$DCD = U\Theta U^H\f$, \f$Q = A D U \Theta^{-1/2}\f$. Eigenvalues below \f$\varepsilon\theta_{\max}\f$ are raised to
that value, so a rank-deficient block gives columns that are not orthonormal instead of a failure.

## ortho: classical Gram-Schmidt with reorthogonalisation

`CGS2` projects each vector twice against the earlier ones and normalises it. Orthogonality is
\f$O(u)\f$ for a numerically full-rank block [4]. An exactly dependent vector gives NaN.

## ortho: Householder QR

`geqrf` then `orgqr` (@ref algo_geqrf). \f$Q\f$ is orthonormal to \f$O(u)\f$ whatever \f$\kappa\f$ is.

## ortho: orthogonalising against an external basis

Given orthonormal \f$M\f$, each of `iterations` passes (default 2) does \f$A \leftarrow A - M(M^H A)\f$ and then the
chosen method. It throws `batchlas::invalid_argument` when \f$M\f$ and \f$A\f$ together have more than \f$m\f$
vectors.

## ortho: references

1. Y. Yamamoto et al., CholeskyQR2, 2015. https://etna.ricam.oeaw.ac.at/vol.44.2015/pp306-326.dir/pp306-326.pdf
2. T. Fukaya et al., shifted CholeskyQR, 2020. https://doi.org/10.1137/18M1218212
3. A. Stathopoulos, K. Wu, SVQB, 2002. https://doi.org/10.1137/S1064827500370883
4. L. Giraud et al., Gram-Schmidt rounding errors, 2005. https://doi.org/10.1007/s00211-005-0615-4
