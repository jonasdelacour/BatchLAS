# sytrd: tridiagonal reduction, one-stage and two-stage {#algo_sytrd}

> **Status:** current · checked 2026-11-01.

A Hermitian \f$A\f$ is reduced to a real tridiagonal \f$T\f$ by Householder reflectors before a tridiagonal
eigensolver runs. `sytrd_blocked` goes there directly; `sytrd_sy2sb` and `sytrd_sb2st_hh` go through a band.
Only Lower storage is implemented, so `syev` mirrors Upper input. Timings: @ref perf_sytrd, @ref perf_syev.

## sytrd: the Householder similarity step

Each step takes the column below the diagonal, forms its reflector \f$H = I - \tau v v^H\f$, and updates the
trailing matrix by a rank-2 correction:

\f[
p = \tau A_{22} v, \qquad w = p - \tfrac{\tau}{2}\,(v^H p)\, v, \qquad A_{22} \leftarrow A_{22} - v w^H - w v^H .
\f]

`sytrd_cta` runs this for \f$n \le 32\f$, one sub-group per matrix. The reduction is backward stable while nothing
over- or underflows: unlike `xLARFG`, the reflector here is not rescaled.

## sytrd: complex reflectors and the phase similarity

Here \f$\tau\f$ is real for complex data too, so the subdiagonal \f$t_i\f$ comes out complex (LAPACK does the
opposite). A diagonal unitary \f$D\f$, \f$\delta_{i+1} = \delta_i t_i/|t_i|\f$, makes it \f$|t_i|\f$, and the
eigenvectors are multiplied by \f$D\f$ afterwards. The two-stage path does this for real data as well.

## sytrd: the LATRD panel and the lazy rank-2k update

As `dlatrd`, a panel of \f$b\f$ columns collects \f$V\f$ and \f$W\f$ and the trailing matrix is updated once:
\f$A_{22} \leftarrow A_{22} - V W^H - W V^H\f$. Each \f$w_i\f$ still needs a matrix-vector product with the whole
trailing matrix, which is about half of all the work.

- The panel runs in one work-group per matrix, or several from a panel height of 768.
- A trailing matrix up to order 128 is updated by a native kernel, a larger one by `syr2k`, `her2k` or two
  `gemm`s.

## sytrd: dense to band (sy2sb)

Stage 1 reduces \f$A\f$ to a band of width \f$k_d\f$ (default 32) [1]. Per panel: QR of the block below the band,
\f$Q = I - V \mathcal{T} V^H\f$, then

\f[
Y = A_{22} V \mathcal{T}, \qquad Y \leftarrow Y - \tfrac12 V(\mathcal{T}^H V^H Y), \qquad
A_{22} \leftarrow A_{22} - V Y^H - Y V^H .
\f]

Everything but the panel QR is level 3.

## sytrd: band to tridiagonal by bulge chasing (sb2st)

Stage 2 clears one column per sweep with reflectors of length at most \f$k_d\f$. Each creates a bulge below the
band, which the next reflector moves \f$k_d\f$ rows down until it leaves the matrix, the sequence of LAPACK's
`xSB2ST_KERNELS`. The working band holds \f$2k_d\f$ subdiagonals. One work-group of 256 chases one matrix. The
schedule depends only on \f$(n, k_d)\f$, so the host replays it for the eigenvectors.

`sytrd_sb2st` is an older Givens version that drops the rotations; `syev` does not call it, nor
`sytrd_band_reduction`.

## sytrd: eigenvector back-transformation

\f$X = Q_1 Q_2 D Z\f$ (two-stage) or \f$X = Q D Z\f$ (one-stage), applied from right to left and never formed.
Reflectors of one sweep of \f$Q_2\f$ touch different rows, so a sweep is applied at once; \f$Q_1\f$ and \f$Q\f$ use the
blocked `ormqr`. Which path runs: @ref algo_syev.

## sytrd: references

1. A. Haidar, H. Ltaief, J. Dongarra, two-stage reduction, 2011. https://doi.org/10.1145/2063384.2063394
2. J. J. Dongarra et al., block reduction, 1989. https://doi.org/10.1016/0377-0427(89)90367-1
3. LAPACK `dlatrd`, `dsytrd_sy2sb`, `dsytrd_sb2st`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
