# Routing and performance evidence {#perf_evidence}

The measurements behind the native kernels: what each one's limits are, how it compares with the vendor library, and what was tried
and dropped. Read an op's page before changing its kernel. [Rules and race](../design/rules-and-race.md) says how a kernel is chosen.

| Page | Ops |
|---|---|
| [dispatch.md](dispatch.md) | the `BATCHLAS_<OP>_ROUTE` words, buffer-size queries, coverage instrument, dispatch bugs |
| [gemm.md](gemm.md), [gemv.md](gemv.md), [level3.md](level3.md), [trsm.md](trsm.md) | `gemm`, `gemv`, `symm` `hemm` `syrk` `herk` `syr2k` `her2k` `trmm`, `trsm` |
| [potrf.md](potrf.md), [potri.md](potri.md), [potrs.md](potrs.md) | `potrf` `posv`, `potri`, `potrs` |
| [lu.md](lu.md), [sytrf.md](sytrf.md), [qr.md](qr.md) | `getrf` `getrs` `getri`, `sytrf` `sytrs` `sysv`, `geqrf` `orgqr` `ormqr` |
| [small-n-baseline.md](small-n-baseline.md) | small-n factorizations against the vendor |
| [syev.md](syev.md), [sytrd.md](sytrd.md), [steqr.md](steqr.md), [stedc.md](stedc.md) | `syev` and its reductions and tridiagonal solvers |
| [syevx.md](syevx.md), [sygvd.md](sygvd.md), [syfn.md](syfn.md), [gesvd.md](gesvd.md) | selected-range, generalized, matrix-function and SVD solvers |
| [spmm.md](spmm.md), [ortho.md](ortho.md), [iluk.md](iluk.md) | `spmm`, `ortho`, `iluk` |
| [tuning.md](tuning.md), [blackwell.md](blackwell.md) | the `tuning_params.hh` constants and `BATCHLAS_TUNE_*`; the sm_120 retune |
| [batch-sensitivity.md](batch-sensitivity.md) | why per-item time depends on batch, and the cold protocol |
| [sycl-implementations.md](sycl-implementations.md) | DPC++ against AdaptiveCpp, performance and accuracy |
| [device-la.md](device-la.md) | the in-kernel `batchlas::device` layer: the v1 cost, migration timings, accepted exceptions |

## perf index: two rules

**The shipped code decides what ships; the notes explain why.** `BATCHLAS_SELECT_TRACE=1` shows which kernel a shape takes.

**`can_run` is correctness, rules are speed.** A speed threshold in `can_run` makes the shape unservable without a vendor library and
turns a pin into a throw.

## perf index: measurement rules

- **At saturation** (batch \f$\ge 128\f$). Below it a ratio measures overhead.
- **One harness on the box at a time.** A sweep on the other 4090 once read a cell 5.5x slow.
- **JIT warmed**, medians of interleaved A/B, L2 scrubbed before every sample
  ([cold protocol](batch-sensitivity.md#batch-sensitivity-the-cold-protocol)).
- **Every boundary needs a bracketing non-winner.** A window edge with no measured loss just outside it is a guess.

The full protocol is the agent guide's §10 (@ref dev_agent_guide).

## perf index: older measurements {#perf-index-older-measurements}

These pages keep what backs today's kernels. Until 2027-01 they also held full grids, superseded campaigns and lists of planted test
breaks; those are in git history (`git log --follow -- docs/perf/<page>.md`).

## perf index: the removed tables

Until 2026-12-28 each op ranked its kernels from a measured table, `tuned/<op>.<device>.txt`. They are in git at commit `0402c61b`:

```
git show 0402c61b:tuned/gemm.sm_120.txt
```

## perf index: the raw data

CSV files, logs and profiler captures behind the older pages are at the tag **`perf-evidence/vendor-independence`**. Every
`experiments/...` path on these pages resolves only there:

```
git show perf-evidence/vendor-independence:experiments/wp6_lu/bench/README.md
```

### New raw data lives in `benchmarks/results/`, in Git LFS

`.gitattributes` routes `benchmarks/results/` through Git LFS (`git lfs install` once, `git lfs pull`
to fetch). Committing without `git-lfs` stores the raw file; `.github/ci/check_lfs_pointers.py` fails
CI on it. Fix with `git lfs install`, then `git add --renormalize benchmarks/results`.

## perf index: all evidence pages

@subpage perf_dispatch "Dispatch"

@subpage perf_gemm "GEMM"

@subpage perf_gemv "GEMV"

@subpage perf_level3 "Level 3 (symm, hemm, syrk, herk, syr2k, her2k, trmm)"

@subpage perf_trsm "TRSM"

@subpage perf_potrf "Cholesky (potrf, posv)"

@subpage perf_potri "potrs and potri"

@subpage perf_potrs "potrs"

@subpage perf_lu "LU (getrf, getrs, getri, gesv)"

@subpage perf_sytrf "LDL^T (sytrf, sytrs, sysv)"

@subpage perf_qr "QR (geqrf, orgqr, ormqr)"

@subpage perf_spmm "SpMM"

@subpage perf_syev "syev"

@subpage perf_syevx "syevx"

@subpage perf_sygvd "sygvd (generalized eigenproblem)"

@subpage perf_syfn "syfn (matrix functions)"

@subpage perf_steqr "steqr"

@subpage perf_stedc "stedc"

@subpage perf_sytrd "sytrd (tridiagonal and band reduction)"

@subpage perf_ortho "ortho"

@subpage perf_iluk "ILU(k)"

@subpage perf_gesvd "gesvd"

@subpage perf_small_n_baseline "Small-n factorization baseline"

@subpage perf_tuning "Tuning constants"

@subpage perf_blackwell "Blackwell (sm_120) retune"

@subpage perf_batch_sensitivity "Batch-size sensitivity"

@subpage perf_sycl_implementations "DPC++ vs AdaptiveCpp"

@subpage perf_device_la "Device API migration"
