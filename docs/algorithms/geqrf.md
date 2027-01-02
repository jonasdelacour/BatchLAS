# geqrf: Householder QR, and forming and applying Q {#algo_geqrf}

> **Status:** current · checked 2026-11-01.

`geqrf` factors \f$A = QR\f$ and stores \f$Q\f$ as Householder reflectors in place of \f$A\f$. `ormqr`
applies \f$Q\f$ or \f$Q^H\f$; `orgqr` forms its leading columns. Timings: @ref perf_qr.

## geqrf: problem and storage

\f$Q = H_1 \cdots H_k\f$, \f$H_j = I - \tau_j v_j v_j^H\f$, \f$k = \min(m, n)\f$. Storage is LAPACK's: \f$R\f$ in
the upper triangle, \f$v_j\f$ below the diagonal with its leading 1 implied, \f$\tau_j\f$ in `tau[b*k + j]`
for batch item \f$b\f$. For complex data \f$\tau_j\f$ is complex, so \f$H_j^H \ne H_j\f$.

## geqrf: the Householder reflector

For a column \f$(\alpha; x)\f$ (`src/ops/geqrf/geqrf_cta_device.hh`):

\f[
\beta = -\operatorname{sign}(\operatorname{Re}\alpha)\,\lVert (\alpha; x) \rVert_2, \qquad
\tau = \frac{\beta - \alpha}{\beta}, \qquad v = \begin{bmatrix} 1 \\ x / (\alpha - \beta) \end{bmatrix}.
\f]

The sign avoids cancellation, and \f$\beta\f$ is always real. The norm is taken on the column divided by
its largest entry, in place of LAPACK's underflow loop.

## geqrf: the unblocked factorization

`geqr2` eliminates one column at a time and applies \f$H_j^H\f$ to the columns on its right:
\f$A \leftarrow A - \bar\tau_j v_j (v_j^H A)\f$.

## geqrf: the compact WY form

A product of \f$r\f$ reflectors is \f$I - V T V^H\f$ with \f$T\f$ upper triangular [1]. `larft` builds it
column by column: \f$T_{jj} = \tau_j\f$,
\f$T_{1:j-1,j} = -\tau_j\, T_{1:j-1,1:j-1}\, V_{:,1:j-1}^H v_j\f$ (`src/kernels/common/larft_wy.hh`).

## geqrf: the blocked right-looking update

For a panel with reflectors \f$V\f$ and the columns \f$C\f$ on its right:

\f[
W_1 = V^H C, \quad W_2 = T^H W_1, \quad C \leftarrow C - V W_2 .
\f]

Three routed `gemm`s per panel; width 16 for `double`, 32 otherwise. Blocked and unblocked QR are both
backward stable column by column [2].

## geqrf: kernels and routing

Native routes need a GPU with sub-group size 32 and a homogeneous batch; the rules and the race pick
among those that fit (@ref design_rules_and_race).

| Route | Limit | Kernel |
| --- | --- | --- |
| `tiny` | square, \f$n \le 32\f$ | one matrix per 8, 16 or 32 lanes, row \f$i\f$ in lane \f$i\f$'s registers |
| `cta` | the matrix fits local memory | one work-group per matrix, or one sub-group when \f$m, n \le 32\f$ |
| `blocked` | any shape | panel, `larft`, three `gemm`s |
| `vendor` | masks only on NETLIB | the vendor library |

The `blocked` panel runs in registers (`double`, width at most 16, height at most 128), else in local
memory, else in global memory.

## ormqr: applying Q

Reflectors are grouped into blocks \f$Q_i = I - V_i T_i V_i^H\f$ and applied as above, from the left or
from the right (\f$C \leftarrow C - (CV)\operatorname{op}(T)V^H\f$). \f$QC\f$ and \f$CQ^H\f$ run the last block
first, the other two the first block first. Complex `Trans` throws: use `ConjTrans`. `ormqx_cta` is the
small kernel that `gesvd` and `syev_cta` call for square \f$n \le 32\f$; it is not a route.

## orgqr: forming Q

`orgqr` applies \f$Q\f$ to the first \f$n\f$ columns of the identity with the routed `ormqr` and copies the
result over \f$A\f$.

## geqrf: references

1. R. Schreiber, C. Van Loan, compact WY, 1989. https://doi.org/10.1137/0910005
2. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2002, ch. 19. https://doi.org/10.1137/1.9780898718027
3. LAPACK `zlarfg`, `zgeqr2`, `zgeqrf`, `zunmqr`, `zungqr`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
