# potrs and potri {#perf_potri}

> **Status:** current · potri timed and tuned on RTX 4090 (sm_89), CUDA 13.2, 2026-10-26; potrs untimed

`potrs` solves with a Cholesky factor, `potri` inverts from one. Both have native kernels and need no vendor library.

## potrs and potri {#potrs-and-potri}

- **`potrs(A, B, uplo)`** is `posv`'s second half: `B := A^-1 B` from the factor, no workspace, no `info`
  ([potrs selection](potrs.md#potrs-selection)). `src/ops/potrs/kernels/potrs_trsm.cc` is the one implementation, which posv's `cta` and
  `blocked` also run.
- **`potri(A, uplo, full, ws, info)`** follows LAPACK `?potri`: `?trtri` then `?lauum`, in place, only the
  `uplo` triangle read or written; `full = true` also writes the conjugate transpose. cuSOLVER and rocSOLVER have no batched
  `potri`; a CPU queue has LAPACK's as `vendor`.
- **`info`** is `?potri`'s: the 1-based index of the first exactly zero factor diagonal entry. Such an item is left unchanged. A
  non-empty `info` shorter than the batch throws `invalid_argument`.
- **Diagonal:** the imaginary part of the diagonal is written as zero, `full` or not.
- **Any queue:** everything also runs on a CPU queue. Every potri launch is one-dimensional, so the batch never lands on CUDA grid y
  or z.

## potri selection {#potri-selection}

| family | what it is | limit |
|---|---|---|
| `cta` | trtri + lauum in one launch | `n <= cta_ceiling<T>(q)` |
| `blocked:nb=64`, `blocked:nb=128` (float only), `blocked:nb=32` (complex only) | the blocked algorithm | `min(nb, n) <= cta_ceiling<T>(q)` |
| `vendor` | LAPACKE `?potri` per item, the batch shared between the cores | CPU queue, built with LAPACKE |

`cta_ceiling` is the largest order whose padded tile fits local memory and whose register tiles fit two per work-item; `can_run` and
the launch share it. sm_89: float 152, double and cfloat 108, cdouble 76. \f$\mathrm{nb} = 32\f$ exists because 32 KiB of local memory
(Apple) puts complex's ceiling under 64.

`cta` wins every cell it can run; `blocked:nb=64` above it; float nb=128 from \f$n \approx 330\f$. Batch 2048, ms: float 149 `cta` 0.90 against
1.46; float 330 nb=128 7.00 against 7.74; cfloat 96 `cta` 0.76 against 1.18.

On a CPU queue `vendor` leads, and races `cta` where that one can win: many tiny matrices, and complex ones up to order 128
(`potri_cpu` in `src/select/rules.cc`). M5 Max, 2027-01-02, 40 shapes per type: `vendor` takes 0.34 (float) and 0.27 (cfloat) of the
native default's time on average; `cta` is up to 1.7x faster than `vendor` on some batches of orders 3 to 16.

## potri: the algorithm {#potri-the-algorithm}

Upper is Lower on `L = U^H` (`A^-1 = X^H X`, `X = L^-1`); kernels load `conj` of the transposed
position.

**cta** (one work-group per item): the block sits in a tile padded to TS (4; 2 for cdouble) with an odd leading dimension; strict
lower holds `M = L diag(L)^-1`, upper holds `P = diag(L) L^-1` transposed, so the solve never overwrites what it reads. trti2 is
right-looking by TS pivots: one barrier per tile row, then a rank-\f$\mathrm{TS}\f$ update per tile. lauu2 then accumulates `X^H X` in the same
register tiles. Modes `Trtri` (every \f$\mathrm{nb} \times \mathrm{nb}\f$ diagonal block) and `Lauum` (one block) serve blocked.

**blocked:nb** (`kernels/potri_blocked.cc`), LAPACK's blocked loops on public ops (each child takes its
own table):

- trtri: one `Trtri` launch for all diagonal blocks, then per block column two trmm.
- lauum: trmm + gemm into `W`, copy back, `Lauum` on the diagonal block, then herk (complex) / syrk
  (real).
- `W` is one `n x nb` panel per item; the batch runs in parts by potrf's rule.
- A failed item stays unchanged without a host round trip (`ops::potri::Stash`): the `Trtri` launch writes `info` and stashes the
  item's triangle; the last `Lauum` launch restores it, and `potri_finish` skips it.

## potri measured against the identity solve {#potri-measured-against-the-identity-solve}

Against solving \f$A X = I\f$: float geometric mean 2.75x (40 cells), cfloat 2.97x (38 cells), sm_89, 2026-10-26.

## potri: what the tests pin {#potri-what-the-tests-pin}

`tests/potri_tests.cc` checks `A * A^-1 = I` on every candidate, both triangles, graded spectra, a poisoned unreferenced triangle, the
failed item unchanged, and a launch at the cta ceiling. Diagonally dominant inputs miss a broken substitution at that ceiling and a
dropped lauum gemm; graded inputs catch both.
