# Level-3: symm, hemm, syrk, herk, syr2k, her2k, trmm {#perf_level3}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-09-05 to 2026-10-26

Kernels, their limits and the measurements behind the seven level-3 ops. How one is chosen: @ref design_rules_and_race.
gemm is on @ref perf_gemm, trsm on @ref perf_trsm.

## Level-3: the families

Every native family needs a GPU and homogeneous operands. Every launch splits the batch into sub-views of at most
`Device::max_groups_yz` items (`for_each_chunk`, `src/ops/level3/batched.hh`), so `can_run` has no batch term.

| op | spelling | what it does | dtypes |
|---|---|---|---|
| symm, hemm | `mirror` | the wide gemm tile, staging A from its named triangle | all (hemm complex) |
| symm, hemm | `expand` | writes the full matrix, then the public `gemm` | all (hemm complex) |
| syrk, herk | `gram` | one tile covers C; \f$n \le 128\f$ | all |
| syrk, syr2k, herk, her2k | `triangular` | 128x128x8 tiles of one half | all but cdouble |
| syrk, syr2k, herk, her2k | `fold` | `gemm` into scratch, then folds one triangle | all (herk, her2k complex) |
| trmm | `triangular` | row tiles that skip the zero half; `Side::Left` only | all |
| trmm | `expand` | writes the full triangle, then `gemm` | all |
| all | `vendor` | `?<op>` per item | all (ROCm symm/syrk/syr2k real only) |

complex<double> has no `triangular`: 64 accumulators of 16 bytes fill the 255-register file. Pin words:
[the level-3 pin words](dispatch.md#the-level-3-pin-words). `level3_tile_substitution_enabled` (`src/select/vendor.hh`) stays
float-or-CUDA-with-cuBLAS because `sytrd_blocked`, `ortho` and `ormqr_blocked` read it.

### Level-3: hemm, herk and her2k families measured on sm_89 {#level3-hermitian-families-measured-sm89}

cfloat, 2026-10-22; ms for the whole batch. The per-item vendor loop loses 5x-200x at every batch \f$\ge 128\f$ cell below
\f$n = 1024\f$.

| op, shape | batch | winner | runner-up | other |
|---|---|---|---|---|
| herk N \f$n=256\f$ \f$k=64\f$ | 1024 | `triangular` 1.64 | `fold` 1.75 | vendor 7.64 |
| herk N \f$n=256\f$ \f$k=512\f$ | 1024 | `fold` 5.97 | `triangular` 6.68 | vendor 34.5 |
| herk N \f$n=512\f$ \f$k=8\f$ | 128 | `triangular` 0.480 | vendor 0.699 | `fold` 0.774 |
| herk N \f$n=1024\f$ \f$k=8\f$ | 128 | vendor 1.415 | `triangular` 1.509 | `fold` 2.96 |
| her2k \f$n=256\f$ \f$k=512\f$ | 1024 | `fold` 6.40 | `triangular` 11.3 | vendor 63.6 |
| her2k \f$n=1024\f$ \f$k=64\f$ | 128 | `triangular` 3.67 | vendor 3.70 | `fold` 4.01 |

- **herk cfloat:** `triangular` first at \f$256 \le n \le 768\f$ (except \f$n = 256\f$, \f$k \ge 512\f$, where `fold` wins by 12%) and
  at \f$n \le 128\f$ with \f$k \le 8\f$ and batch \f$\ge 1024\f$; \f$n > 768\f$ keeps `vendor` first.
- **her2k cfloat:** `triangular` is two fused products and pays for k: first only at \f$k \le 8\f$ (\f$n \ge 256\f$, or \f$n \ge 128\f$
  at batch \f$\ge 1024\f$) and at \f$n \ge 1024\f$ with \f$k \le 64\f$; `fold` elsewhere.

### Level-3: syrk and syr2k fold measured on sm_89 {#level3-syrk-fold-measured-sm89}

For one or a few matrices with a long inner size, `gemm` can spread the sum over the whole GPU; the tiles of `gram` and `triangular`
cannot. RTX 4090, one matrix, \f$n=128\f$, \f$k=4096\f$, microseconds (2027-01-02); "other" is the faster of `gram` and `triangular`:

| op | dtype | other | `fold` | cuBLAS |
|---|---|---|---|---|
| syrk | float | 341 | 80 | 225 |
| syrk | cfloat | 1682 | 116 | 208 |
| syr2k | cfloat | 2883 | 117 | 414 |

It computes both triangles, so it loses, by up to 3.9x in float, to `triangular` from \f$n = 1024\f$, or from \f$n = 512\f$ with many
matrices. The rules start it above \f$k = 8\f$ and stop it at \f$n \le 512\f$ and a bound on \f$n^2\f$ times the batch.

## Level-3: the mirror family {#level-3-the-mirror-family}

`mirror` (symm and hemm) computes the product without the \f$n \times n\f$ scratch `expand` writes. It serves `syev_two_stage`'s sy2sb
update \f$Y = A_{22} P\f$, which reads only \f$A_{22}\f$'s lower triangle.

### Level-3: mirror's tile loader {#level-3-mirror-tile-loader}

`symm_mirror.cc` is the wide 64x64 double-buffered gemm (@ref perf_gemm) with its own loader for the symmetric operand. A slab
strictly inside the named triangle loads naturally; one strictly inside the other reads the mirror `A(kk, i)` contiguously
(hemm negates the imaginary parts in registers); one touching the diagonal goes element by element. complex<double> takes the
\f$k = 8\f$ slab and double gemm's 16x16 tiled kernel. Limits are in `src/ops/symm/mirror_tile.hh`.

### Level-3: mirror measured on sm_89 {#level-3-mirror-measured-sm89}

Median ms, \f$n = 32\f$ (the sy2sb panel):

| op | m | batch | mirror | expand | vendor |
|---|---|---|---|---|---|
| symm float | 256 | 1024 | **0.281** | 0.871 | 19.9 |
| symm float | 2048 | 128 | **2.15** | 6.72 | 17.7 |
| hemm cfloat | 1024 | 128 | **1.36** | 3.13 | 6.61 |
| hemm cfloat | 512 | 8 | 0.068 | **0.052** | 0.214 |

`mirror` wins every float cell with \f$m\f$ or \f$n \le 128\f$; `expand` wins the square float cells from 512 up by 1.15-1.25x.
`tests/symm_mirror_tests.cc` covers it with a poisoned unnamed triangle, batch 1024 and the 65535 | 65536 grid edges.

## Boundaries and their evidence

Float unless stated:

| route edge | admit side | bracketing non-winner |
|---|---|---|
| syrk `triangular`: \f$n \ge 257\f$ | 1.45x \f$n=512\f$ \f$b = 512\f$; 1.63x \f$n=1024\f$ \f$b = 64\f$ | \f$n = 256\f$: 0.84x-1.22x (a diagonal tile is computed whole) |
| syrk `gram`: \f$n \le 128\f$ | 4.29x vs gemm at \f$n=32\f$ \f$b = 2048\f$ (933 GB/s, the roofline); 2.01x at \f$n=64\f$ | \f$n = 128\f$: 0.99x float, 2.10x double (FP64 makes it compute bound) |
| syr2k `triangular`: batch \f$\ge 2\f$ | 1.06x-226x every shape | batch 1: vendor 1.18-1.60x below \f$n = 1280\f$, 4-10x at deep k, small n |
| symm/hemm `expand`: batch \f$\ge 4\f$ or \f$\max(m, n) \ge 256\f$ | 1.2x-72x over the per-item loop | batch \f$\le 2\f$, \f$n \le 128\f$: loses by up to 2.5x |
| trmm `expand` on every Right row | 1.15x-162x (49 square cells), 1.22x-32x (64 skewed) | none (`cublas?trmm` has a ~110 us floor) |
| herk `fold`: batch \f$\ge 4\f$ and \f$n \le 768\f$ | 1.6x-72x at \f$n \le 512\f$ | batch \f$\le 2\f$ a wash or loss; 0.82x-0.93x from \f$n = 896\f$ |
| her2k `fold`: batch \f$\ge 2\f$ or \f$n \ge 128\f$ | 1.4x-128x | batch 1: 0.74x at \f$n=32\f$, 0.89x at \f$n=64\f$ |

herk needs the \f$n\f$ ceiling because its gemm computes both triangles, and one `cublas?herk` already saturates the device there.

## Level-3: kernel design notes

### syrk gram tiles: kernel design

`src/ops/syrk/kernels/syrk_gram_tiles.hh`: a single-tile batched SYRK for the tall skinny A and small square C of
`ortho`.

- **Why a second kernel.** The 128-wide triangular tile spends \f$128 \cdot 128 \cdot k\f$ arithmetic on an \f$n^2/2\f$ answer, a 32x
  overcharge at \f$n = 32\f$.
- **One shared tile.** Both operands of \f$A^T A\f$ are the same columns, so \f$A\f$ crosses the bus once.
- **Only the triangle's thread tiles are carried**: 136 of 256 at \f$n = 128\f$.
- **Layout.** The shared tile is `[k][n]` with stride exactly \f$n\f$; packet q of row kk lives at `q ^ (kk/4)`, conflict-free.
- **Contiguous thread rows are a correctness invariant**; see [the band-split syrk bug](#the-band-split-syrk-bug).
- **Thread tile by scalar.** Float uses a 4-wide tile (544 threads); complex an 8-wide one (160), because of its registers.

### syrk and syr2k triangular tiles: kernel design

`syrk_triangular_tiles.hh` and `syr2k_triangular_tiles.hh`, sharing the grid in `src/kernels/common/triangular_tiles.hh`.

- **The saving.** The grid is indexed over the triangular tile set (`triangular_tile_decode`), so tiles outside the
  triangle are never launched; diagonal tiles are computed whole and their epilogue drops the other half.
- **Inner loop.** Operands staged `[k][row]` at an aligned stride; the \f$8 \times 8\f$ thread tile split into two 4-wide bands 64 apart,
  so each LDS.128 is bank-conflict free.
- **syr2k is fused.** Both products accumulate into one set of accumulators; two batched GEMMs would clobber the caller's
  other half. Issuing the products sequentially rather than interleaved is worth 1.53x.
- **Diagonal aliasing.** On the diagonal the bj-side pointers alias the bi-side ones; `on_diagonal` is block-uniform.

### trmm triangular tiles: kernel design

`src/ops/trmm/kernels/trmm_triangular_tiles.hh`.

- **A loop bound, not a mask.** With \f$\mathrm{op}(A)\f$ upper triangular, an output tile rooted at row \f$m_0\f$ starts its reduction at
  \f$p = m_0\f$; only the k-tile straddling the diagonal is masked. The skipped end is
  `lower_eff = (uplo == Lower) != transposed`.
- **The tile is sized to m.** ormqr's \f$W_2 = T^H W_1\f$ has \f$m\f$ in the tens, where a 128-row tile spends 4x the arithmetic.
- **Lanes.** A 128-wide side gets 16 lanes of 8; narrower sides keep the 4-wide band and drop lanes.
- **Complex thread tile at \f$\mathrm{TileM} \ge 64\f$** is 4x16; at 32, halving the columns is slower.
- **Staging follows op(A)'s contiguous direction**; a warp walking a transposed A by lda pulls one sector per lane.

### trmm: choosing the row tile by scalar type

`trmm_row_tile` trades arithmetic against re-reading B. Float is bandwidth bound, so the widest tile that fits wins; double and
complex are compute bound, so the narrowest wins (1.01-1.04x). Double takes 16 through \f$m = 64\f$; complex 16 through \f$m = 32\f$, 32
through \f$m = 64\f$; both 64 above; float 32 through \f$m = 32\f$, 64 through \f$m = 512\f$, 128 above. Wide types never take 128: an \f$8 \times 8\f$
complex<double> tile fills the register file and the launch is rejected. `BATCHLAS_TRMM_TILE_M` pins the tile.
the tile.

### Level-3: the complex MAC and return-by-value rules

`src/kernels/common/triangular_tiles.hh`, shared by every tile kernel.

- **`accumulate` writes the complex MAC by hand.** `std::complex<float>::operator*` lowers to `__mulsc3` with an Inf/NaN branch
  per multiply, more than 10x slower.
- **Return the accumulator by value.** A `T&` out-parameter spills the accumulator array to local memory (43% on float).
- **`tile_load4` is 128-bit only for float.** The reinterpret asserts an alignment `sycl::local_accessor` never promised.

## Negative results {#level3-negative-results}

A specialised level-3 op beats the GEMM it replaces only where it reaches a batched native kernel; otherwise it is a

| Alternative | Result | Verdict |
|---|---|---|
| herk on the Gram tile kernel (cfloat) | loses to gemm + fold: 2.08 vs 1.57 ms (\f$n=128\f$ \f$b = 512\f$) | kept reachable as `gram` |
| WY block factor \f$W_2 = T^H W_1\f$ as trmm | per type, see [the ormqr WY trmm gate](qr.md#ormqr-wy-trmm-gate) | real types only |
| sytrd trailing update as syr2k | see [sytrd: the rank-2k trailing update](sytrd.md#sytrd-the-rank-2k-trailing-update-in-the-blocked-reduction) | float, cfloat only |

### syrk for the ortho gram matrix

`src/ops/ortho/ortho.cc` builds \f$C = A^H A\f$. `syrk_gram_tiles` takes float \f$k = 32\f$ from 1.450 (gemm) to 0.895 ms (\f$m = 1024\f$
\f$b = 512\f$). `gram_max_k` is 64 for float and 128 for double. `svqb_alg` keeps its GEMM: a one-triangle result would multiply
uninitialised workspace. Per precision: [ortho](ortho.md#ortho-the-gram-matrix-through-syrk-per-precision).

## Correctness findings {#level3-correctness-findings}

### The band-split syrk bug

Splitting each Gram-tile thread's 8 rows into two 4-wide bands 64 apart breaks taking the triangle at thread-tile
granularity: thread (0,1) owns (64,4), in the lower triangle while its tile is not, so nothing wrote it (silent, \f$n > 64\f$
only). Guard: `SyrkTest.NarrowShapesMatchGemmReference`.

### Level-3: generic syrk and syr2k fallbacks fold one triangle

`fold_symmetric_product_into_triangle` folds only the named triangle, \f$C_{ij} := \mathrm{product}_{ij} + \beta\, C_{ij}\f$; with \f$\beta = 0\f$ \f$C\f$ is not
read.

### her2k alpha alignment fault

cuBLASLt (through `cublas?her2k`) vector-loads the host `alpha` at 16-byte alignment; `std::complex<double>` is 8-byte aligned, so
the call can fault. The vendor wrappers copy alpha/beta into `alignas(16)` locals.

## Level-3: code-structure decisions

### Level-3: one set of shape validators

`src/backends/level3_shape.hh` holds the shape contracts once; only the exception type differs. They live in
`batchlas::backend::shape`, because a `backend::detail` makes `netlib_lapack.cc`'s unqualified `detail::` resolve wrongly. The vendor
family never calls the public entry, which would recurse.

### Level-3: scratch expansions and their ceilings

`triangular_expand.hh`, `src/expansion_budget.hh`; used by the `expand` and `fold` families.

- The scratch is a workspace lease, not a `Matrix`: a `Matrix` migrates pages on first touch and could be freed while kernels
  are enqueued.
- **Three ceilings, met by chunking:** grid z (65535 on CUDA); SYCL's `int` global id; a scratch budget of a quarter of global
  memory (`BATCHLAS_EXPAND_MAX_BYTES` lowers it). `can_run` refuses only a single item that does not fit.
- **A guard must model the whole predicate.** `sytrd_blocked` and `sytrd_sy2sb` ask her2k's own selection
  (`ops::her2k::picks_batched_route`) rather than replicating its size ceiling.

## Open debts {#level3-open-debts}

- **trmm tile kernel is `Side::Left` only.** `ormbr` has the same WY update, unwired.
- **ROCm** has only the gemm-based families and the rocBLAS loop. Never run here.
- **Vendor-free gaps:** complex<double> syr2k, and complex<double> syrk above \f$n = 128\f$.

## Level-3: raw evidence

Git tag `perf-evidence/vendor-independence`: `experiments/TRMM_SYRK_BATCHED_KERNELS.md` and `experiments/GEMM_TO_LEVEL3_SURVEY.md`.
