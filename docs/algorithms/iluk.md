# iluk: incomplete LU with level of fill {#algo_iluk}

> **Status:** current · checked 2026-11-01.

`iluk_factorize` computes \f$A_b \approx L_b U_b\f$ for a batch of sparse matrices that share one CSR
pattern, without pivoting. `iluk_apply` solves \f$L_b U_b x = r\f$. Timings: @ref perf_iluk.

## iluk: problem and notation

Every active item must have the same pattern (checked) with sorted columns (not checked). One CSR
factor holds \f$L\f$ below the diagonal, unit diagonal implied, and \f$U\f$ on and above it.

| `ILUKParams` field | Meaning | Default |
| --- | --- | --- |
| `levels_of_fill` | level \f$k\f$ of the pattern | 0 |
| `drop_tolerance` | \f$\tau\f$, relative to the row's largest entry | \f$10^{-4}\f$ |
| `fill_factor` | kept entries per row, as a ratio to the row of \f$A\f$ | 10 |
| `diag_pivot_threshold` | \f$\delta\f$, the pivot floor | 0.1 |
| `diagonal_shift` | \f$\sigma\f$, tried before the floor | \f$10^{-8}\f$ |
| `modified_ilu` | add dropped values to the diagonal | true |

## iluk: the symbolic level-of-fill pattern

Entries of \f$A\f$ have level 0. Eliminating row \f$i\f$ with row \f$j\f$ proposes
\f$\mathrm{lev}_{ic} = \max(\mathrm{lev}_{ij}, \mathrm{lev}_{jc}) + 1\f$; entries above \f$k\f$ are never created.
This is the max rule of [1, §10.3.3]. It equals the more common sum rule for \f$k \le 1\f$ and keeps more
entries for \f$k \ge 2\f$. The pattern is computed once for the batch, and later steps only remove entries.

## iluk: the numeric IKJ elimination

Row-wise Gaussian elimination restricted to that pattern: for each \f$j < i\f$ in row \f$i\f$, in order,

\f[
w_j \leftarrow w_j / u_{jj}, \qquad w_c \leftarrow w_c - w_j\, u_{jc} \quad (c > j).
\f]

## iluk: thresholding and fill control

After a row is eliminated, with \f$s\f$ its largest entry:

1. Off-diagonals with \f$|w_c| \le \tau \max(s, 1)\f$ are dropped.
2. Of the rest, the largest up to the fill quota are kept, over \f$L\f$ and \f$U\f$ together.
3. Each dropped value is added to the diagonal.

Step 3 compensates only dropped values, not updates outside the pattern, so the row sums of \f$LU\f$ and
\f$A\f$ differ in general, unlike classical MILU.

## iluk: pivot stabilization

With \f$\theta = \max(|\sigma|, \delta \max(s, 1))\f$, the pivot stays if \f$|w_i| \ge \theta\f$; else the shift
\f$\sigma\f$ is tried; else the pivot becomes \f$\theta\f$. Dropping values can make a pivot tiny on a general
matrix, and the floor bounds the growth. With \f$\sigma = \delta = 0\f$ a zero pivot throws
`convergence_error`.

## iluk: batching and the host/device split

The device path runs from 32 items on; `BATCHLAS_ILUK_DEVICE=0|1` pins the choice. Both give the same
factor. On the device, rows that do not depend on each other form one launch. An entry survives if any
active item kept it; the others store zero there.

## iluk: the preconditioner apply

One work-group of 128 work-items per right-hand side does the forward and the backward solve. Both run
level by level on the final pattern [1, §11.6.3], so the serial chain is the number of levels, not \f$n\f$.

## iluk: references

1. Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., 2003. https://doi.org/10.1137/1.9780898718003
