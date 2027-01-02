# Changelog {#changelog}

> **Status:** current · every user-visible change, newest first

All notable changes to BatchLAS are recorded here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). From 1.0.0 the major version is
the library's `SOVERSION`, and `find_package(BatchLAS 1.x)` accepts any 1.y install
(`SameMajorVersion`). What the promise covers is in
[versioning and compatibility](guide/compatibility.md); how a release is cut is in
[releasing](developer/releasing.md). Numbers like `#258` are pull requests on
[github.com/jonasdelacour/BatchLAS](https://github.com/jonasdelacour/BatchLAS/pulls?q=is%3Apr);
short hexadecimal ids are commits of the 1.0 release branch.

## [Unreleased] {#changelog-unreleased}

Existing code keeps compiling, with two things to check: an empty problem no longer throws, and some
`BATCHLAS_*` on/off variables read a few spellings differently (both under Changed).

### Added {#changelog-unreleased-added}

- Batched tridiagonal solves: `gtsv` (general, partial pivoting), `pttrf` and `pttrs` (Hermitian
  positive definite \f$L D L^H\f$), LAPACK semantics with per-item `info`. They need no workspace, take
  any number of right-hand sides, and read packed or interleaved diagonals (@ref algo_gtsv, #294).
- Batched band solves in LAPACK band storage: `gbtrf` and `gbtrs` (square general matrices, partial
  pivoting), `pbtrf` and `pbtrs` (Hermitian positive definite), with per-item `info` and no workspace
  (@ref algo_band, #298).
- `inv` takes an optional trailing `info` span with one status per item, so a singular matrix can be
  told from a good inverse. The call without it is unchanged and still does not report one.
- Every operation has the same short call: matrices, then an optional options struct, with the
  workspace leased from the queue. New for `gesv`, `posv`, `potrs`, `potri`, `sytrf`, `sytrs`, `sysv`,
  `sygst`, `sygvd`, `syfn`, `syevx`, `spmm` and `inv`: `posv(ctx, A, B, {.uplo = Uplo::Upper})`,
  `syevx(ctx, A, W, 4)`. The positional spellings are unchanged.
- The options argument has a default: `gemm(ctx, A, B, C)` and `trsm(ctx, A, B)` compile.
- `herk`, `her2k` and `hemm` accept real matrices and run `syrk`, `syr2k` and `symm`.
- `linalg::solve_symmetric` (symmetric indefinite), `linalg::eigh(ctx, A, B)` and
  `linalg::eigvalsh(ctx, A, B)` (generalized eigenproblem), and `linalg::matrix_function` (inverse
  square root, square root, inverse, exponential, or your own weights).
- The `linalg` layer accepts a batch mask, which it refused before. An inactive item is not computed
  and reads 0 in every result.
- `env_flag` (`<batchlas/util/env.hh>`), the parser behind every on/off variable.
- `BATCHLAS_SELECT` picks how an op chooses its kernel: `rules`
  uses a short built-in rule list, and `race` also times the likeliest kernels during a program's own
  calls and remembers the winner (@ref design_rules_and_race).

- `packaging/conda/recipe.yaml` builds a Linux conda package of the library and the Python module from
  conda-forge's AdaptiveCpp ([building guide](guide/build.md#guide_build_conda)).
- AdaptiveCpp: `-DBATCHLAS_ENABLE_CUDA=ON` builds the CUDA backend on a machine without an NVIDIA GPU
  when `acpp` has its CUDA runtime backend. It was a configure error.
- `geev`, `linalg::eigvals` and Python's `linalg.eigvals(a)` find the eigenvalues of general, not only
  symmetric, square matrices in a batch, as in NumPy but without eigenvectors (@ref algo_geev, #329).
- `linalg::lstsq` and Python's `linalg.lstsq(a, b)` solve a batch of least squares problems, such as many
  small fits, for matrices of full rank.
- `linalg::solve_banded` and Python's `linalg.solve_banded((l, u), ab, b)` solve a batch of tridiagonal or other
  band systems from their diagonals, as in SciPy.
- `linalg::slogdet` and Python's `linalg.slogdet(a)` return the sign and the logarithm of every determinant in
  a batch, as in NumPy.
- Python: `linalg.qr(a)` returns `Q` and `R` of every matrix in a batch, for NumPy and for GPU arrays.
- Python: `linalg.matrix_function(a, "sqrt")` computes the square root, inverse square root, exponential
  or inverse of every Hermitian matrix in a batch, as C++ `linalg::matrix_function` does.
- Python: a thirteenth example notebook solves a whole problem, the energy gaps of thousands of molecules of
  different sizes in one call, and checks it against SciPy.
- Python: on Linux without an NVIDIA card, `import batchlas` no longer prints AdaptiveCpp's two warnings
  about missing GPU drivers. With a card in the computer they still appear.
- Python: `python -m batchlas` checks an installation. It solves a small batch on every device and, if no
  GPU is used, says why.
- Python: `linalg.eigh(a, b)` and `linalg.eigvalsh(a, b)` solve the generalized eigenproblem, as in SciPy.
- Python: `linalg.lu_solve(linalg.lu(a), b)` and `linalg.cho_solve(linalg.cholesky(a), b)` solve with factors
  computed before, so repeated solves with the same matrices factor them only once.
- Python: `linalg.matmul`, `matvec`, `solve`, `solve_spd` and `solve_triangular` use an operand without batch
  axes for every item of the other one.
- Python: `batchlas.linalg` takes PyTorch, JAX and CuPy arrays that are on an NVIDIA GPU and returns
  arrays of the same library on that GPU, without a trip through main memory. PyTorch and CuPy arrays
  on a GPU were refused before; a JAX one was copied to the CPU and came back as a NumPy array.
- Python: `batchlas.linalg` takes a list of matrices of different sizes and returns a list, so molecules or
  meshes no longer have to be padded and cut by hand. Such a list was refused before.
- Python: `device="gpus"` in `batchlas.linalg` cuts a batch of NumPy arrays into equal parts and runs one on
  every GPU of the same model.
- Python: a batch of NumPy arrays too large for the GPU's free memory runs in parts in `batchlas.linalg`,
  one after another, and gives one result. It crashed, or took up to 30 times as long as the parts.
- Python: `batchlas.linalg` calls from several threads run at the same time. A call from a second thread
  used to fail with `ApiMisuseError` once another thread had used the same device.
- `linalg::copy_strided_into` copies a batch of matrices of any memory layout, such as a row-major array.

### Changed {#changelog-unreleased-changed}

- On the CPU, a batch is shared between the processor cores, where LAPACK and BLAS took one matrix after another.
  As many threads run as your BLAS would use, so `OMP_NUM_THREADS=1` keeps it to one
  ([how it decides](design/runtime-internals.md#runtime-internals-host-batches)).
- Python: NumPy arrays from 32 KB on go to an NVIDIA GPU and back with a driver copy and a kernel instead
  of element by element on one processor core, and `batchlas.linalg` keeps its operands in the GPU's own
  memory. The module holds on to at most 256 MB of GPU memory between calls for this.
- **GPU queues choose kernels by racing them** (@ref design_rules_and_race) instead of by the tuned
  tables. The first tens of calls of a new shape run different kernels, wait for the queue, and can
  differ in the last bits. Winners are kept in `~/.cache/batchlas`. Set `BATCHLAS_SELECT=rules` for a
  choice that never varies. CPU queues take the fixed rules.
- Faster `syev` (`eigh`, `eigvalsh`) on GPUs for float matrices of order 33 to 106 and complex float to 74:
  the reduction to tridiagonal form runs in local memory. On an RTX 4090 at batch 128 eigenvectors take about
  0.7 and eigenvalues alone 0.5 of the time, and the gain shrinks as the batch grows. Results differ in the
  last bits ([measurements](perf/syev.md#syev-resident-reduction)).
- `device::stedc` and `device::syevd` return 1 whenever the tridiagonal holds a NaN or an infinity.
- Faster at odd and prime sizes on NVIDIA GPUs: eigenvectors of 105 x 105 matrices take about half the
  time. Some kernels ran one thread per work-group there, which also slowed `sygvd`, `orgqr` and `getri`.
- Faster `getri`, and so `inv`, for small and medium matrices on GPUs: one kernel (`fused`) inverts a
  matrix that fits in local memory. On an RTX 4090 it takes half the time of the older kernel, or less, at
  batch 128, in float up to order 107 and in complex float up to 75 (@ref perf_lu).
- Faster `gemv` without transposition for one or a few wide matrices on GPUs: a new kernel, `split`. On an RTX 4090
  one 1024 x 1024 matrix takes about a third (float) or a quarter (complex float) of the older kernel's time.
- Faster `syrk` and `syr2k` for one or a few matrices with a long inner size on GPUs: a new kernel family, `fold`. On an
  RTX 4090 one 128 x 4096 product takes a quarter (float) or less (complex float 1/14) of the older kernels' time
  ([measurements](perf/level3.md#level3-syrk-fold-measured-sm89)).
- \f$n = 0\f$ is a no-op in every operation on square matrices, and a requested `info` reads 0. `gesv`,
  `posv`, `potrs`, `potri` and `trsm` threw; `sytrf`, `sysv`, `sygvd` and `syfn` left `info` unwritten;
  on the CPU `potrf`, `getrf`, `syev` and `syevx` reported a negative `info`, because LAPACK refuses a
  leading dimension of 0. With no right-hand side `gesv` and `posv` factor `A`, and `potrs` does nothing.
- Every on/off variable accepts the same spellings: `1`/`0`, `true`/`false`, `on`/`off`, `yes`/`no`, in
  any letter case. An empty or unrecognised value now means the default everywhere. This turns around
  `BATCHLAS_SKIP_POINTER_CHECKS=false` (it disabled the checks), `BATCHLAS_SYEVX_SOFT_LOCK=off` (it
  enabled locking) and an empty `BATCHLAS_DEBUG_FILTER_DEGREE` (it enabled the trace).

### Deprecated {#changelog-unreleased-deprecated}

- `lanczos` and Python's `batchlas.lanczos`, to be removed in 3.0. Use `syevx` for part of the
  spectrum, or `syev` for all of it. A call gives a compiler warning, or a `DeprecationWarning`.

### Fixed {#changelog-unreleased-fixed}

- Python: a program whose first BatchLAS calls come from several threads, as with `device="gpus"`, no longer
  hangs when the package was built with pybind11 2.11 (the version in Ubuntu 24.04).
- `inv`, the native `getri` and the generalized eigensolver `sygvd` run more than 65535 matrices in one call on
  a CUDA device. From some sizes on (seen at \f$n = 32\f$ and 64) such a call crashed the process.
- Python: an item that `batchlas.linalg` cannot solve, because its matrix holds a NaN, is singular or is
  not positive definite, is NaN in every result. It used to keep zeros, the right-hand side or old memory,
  and on a GPU often believable numbers with `info` 0. The other items are unaffected.
- `linalg`: `info` is -1 for an item whose matrix holds a NaN or an infinity, on every device. Several GPU kernels reported 0. The new `linalg::flag_broken` does the check.
- `linalg::eigvalsh`, which returns no `info`, gives NaN values for an item that failed.
- On the CPU a NaN in the input of `geqrf`, `orgqr`, `ormqr`, `getrs`, `getri` or `sytrs` reaches the result. They
  returned their input unchanged, and `linalg::qr` finite wrong factors.
- `svd` and `gesvd` on the CPU no longer hang on a matrix with an infinite entry. The item gets NaN and a non-zero `info`.
- `syevx` with more `neigs` than the matrix has eigenvalues, and `ortho` with more vectors than their length
  or a basis of another length, throw `invalid_argument` instead of returning junk.
- One process can use several NVIDIA GPUs with the vendor routes. The first GPU a cuBLAS, cuSOLVER or cuSPARSE
  route ran on got its handle, and the same route on another GPU then failed with
  `CUDA_ERROR_ILLEGAL_ADDRESS`. Queues of different threads no longer share a handle either.
- `sytrd_blocked` with several threads: large matrices shared one block of scratch memory per process, so two
  calls at once could mix it up, also on one GPU. Each thread now has its own.
- Python: `import batchlas` before NumPy no longer breaks linear algebra in a conda environment. NumPy's
  calls, and BatchLAS's on the CPU, crashed, and NumPy's `solve` and `inv` could return wrong numbers
  without an error. The system's BLAS was loaded on top of conda's OpenBLAS.
- `bdsqr`, `sytrd_blocked` and `sytrd_sy2sb` honour the increment of their vector arguments. They read
  and wrote the entries as if they were adjacent, so a call with `inc > 1` got wrong numbers without an
  error, or `bdsqr` reported that it did not converge.
- `gemm` on a CUDA device threw "Number of work-groups exceed limit" for very long matrices (from about half
  a million rows or a million columns, depending on the kernel). It now picks a kernel that can run them.
- `potrs`, `potri` and `sysv` throw `invalid_argument` for a heterogeneous batch. They threw
  `internal_error`, which means a defect in BatchLAS.
- `gemv` throws `invalid_argument` when `x` or `y` does not match `A` in length or batch size. Such a
  call went to the vendor library before, which wrote past a `y` that was too short.
- `spmm` and `spmm_buffer_size` throw `invalid_argument` when the extents or batch sizes of `A`, `B` and `C`
  do not match. Such a call went unchecked to the vendor library before.
- `ortho_buffer_size` against an external basis includes the alignment padding, so a workspace of exactly
  that size is enough. `ortho` could throw `workspace_error` with one before.
- `ortho_buffer_size`, `lanczos_buffer_size`, `ritz_values_buffer_size`, `inv_buffer_size` and the
  routines themselves no longer overflow 32-bit element counts at large batch sizes (1024 x 256 `ortho`
  against an external basis at batch 32768, `lanczos` with n = 2048 at batch 512).
- `inv` and `inv_buffer_size` throw `invalid_argument` for a matrix that is not square. A tall one was
  read and written out of bounds.
- The option overloads of `ormqr` throw `invalid_argument` when `C` does not have the order of `Q` on the
  side it is applied to, and those of `orgqr` when `A` has fewer rows than columns. The host LAPACK
  refused such a call without an error and left the input as the result.
- `cond` in the spectral norm returns 0 for an empty matrix, as the other norms do. It could crash.
- `norm` and `cond` in the spectral norm are right for matrices that are not symmetric or Hermitian, also in
  Python, where it is the default of `batchlas.cond`. They read only the lower triangle and gave a wrong
  number without a warning. They now read all of `A`. If only one triangle of a symmetric matrix is filled,
  say which: `linalg::cond(ctx, A, NormType::Spectral, Uplo::Lower)`, and in Python
  `linalg.cond(a, 2, hermitian_uplo="lower")` or `batchlas.cond(a, uplo="lower")`.
- Python: `getrs` and `getri` check that the pivots are row indices, `orgqr` and `ormqr` check the shape of
  `tau`, and a sparse matrix with an inconsistent `indptr` or a column index out of range is refused.
  These calls could corrupt memory or crash the interpreter; they raise `ValueError` now.
- Python: when an operation fails after it started work on the device, the call waits for that work
  before it raises. Its buffers were freed under the running kernels before, which could crash later.
- `trmm` in single precision on CUDA no longer calls cuBLAS for a left-side matrix of order 64 or more
  with 2097152 to 4194303 columns, where cuBLAS fails with an error. It takes a native kernel instead.
- Calls that take a `Matrix` or `MatrixView`, such as `potrf(ctx, A, PotrfOptions{})`, compile with
  clang 19, which AdaptiveCpp 25.10 can be built on. They stopped at an ambiguous specialization of
  `container_elem`.
- Python calls without `backend=` use the backend of the device they run on. A library built with CUDA
  called cuBLAS on a machine without an NVIDIA GPU, which failed with a `DeviceError`.
- `steqr` and `steqr_cta` with `JobType::NoEigenVectors` accept a workspace of the size their `_buffer_size`
  returns when the eigenvector argument is a 1 x 1 stand-in. They threw `workspace_error` on GPU queues for
  n <= 32, also from Python with `compute_vectors=False`.
- `make install CMAKE_ARGS=-DBATCHLAS_BUILD_PYTHON=ON` builds the Python module before installing it. It
  stopped at the install step because the `release` presets built only the library.

## [2.0.1] - 2026-12-26 {#changelog-2-0-1}

Two fixes for wrong results on GPUs. The API and the ABI are those of 2.0.0.

### Fixed {#changelog-2-0-1-fixed}

- `syev_two_stage` with eigenvectors (#289), on a GPU backend, could return and free the reflector
  schedule while its Q2 back-transform kernel was still to read it: a crash or wrong eigenvectors.
  It now waits for that kernel before returning.
- DPC++ (#290): vendor calls (cuBLAS, cuSOLVER, cuSPARSE and the ROCm libraries) no longer overtake
  a pending `host_task`, or work queued behind one, on the same queue. They read unfinished data
  before. Such a call now blocks the caller until that work is done. Every vendor call costs about
  0.9 µs more than in 2.0.0 (measured on an RTX 4090).

## [2.0.0] - 2026-12-24 {#changelog-2-0-0}

A major release: #272 and #273 break source and binary compatibility with 1.0.0. The SONAME is
now `libbatchlas*.so.2` (`.2.dylib` on macOS) and `find_package(BatchLAS 1.0)` refuses this
version, so ask for 2.0 and rebuild everything that links BatchLAS. The entries marked
**Breaking** say what to change.

### Added {#changelog-2-0-0-added}

- Host-side device API diagnostics ([guide](guide/device-api.md#device-guide-look-up)):
  `device::tier_name`, `explain_tier`, `describe_info`, `check_info` and `check_info_or_throw`
  (`<batchlas/device/diagnose.hh>`) say which tier with_tier picks and why, and what an `info`
  value means; `device::l3::can_launch` and `l3::require_launch`
  (`<batchlas/device/level3/launch_check.hh>`) check that a device runs an in-group level 3
  configuration. The device guide's `info` descriptions of syev, sytrd, steqr, potri, trtri,
  ortho, gesvd, bdsqr, stedc and iluk_factorize now match the code.
- `device::launch<Routine, Tier, T>::run(args...)` calls the routine `Routine` names in its tier,
  with the routine tag's modes, so one `launch` type describes the whole in-kernel call: with
  `using Potrf = device::launch<device::routine::potrf<Uplo::Lower>, Tier, T>`,
  `Potrf::run(ex, A, ws, s.live)` is `device::potrf<Uplo::Lower, Tier>(ex, A, ws, s.live)`. Every
  routine tag has a `device::routine_call`: the LAPACK ones in `<batchlas/device/lapack_run.hh>`
  (included by `<batchlas/device/lapack.hh>`), the sparse ones in
  `<batchlas/device/sparse_run.hh>`. The device examples use `run`, with the routine tag named
  `<Op>Routine` and its launch `<Op>`.
- `Queue::enqueue(const Event&)` (#272): `q.enqueue(batchlas::event_from_sycl(ev))` and a `const Event`
  compile; `enqueue(Event&)` stays.
- `SyevOptions::info` (#272): the option-struct `syev` reports per-item convergence status like the
  positional `info` span, so reading it no longer needs a hard-coded `Backend`.
- `device::workspace(local, global)` builds a routine's `Workspace` from memory a caller's own
  kernel owns (its `local_accessor` arena and an optional global slice); a DPC++ debug build
  asserts the 16-byte alignment. The device API guide's new
  [Your own kernel and arena](guide/device-api.md#device-guide-own-kernel) section and
  `examples/device/potrf_own_kernel.cc` show the recipe and how to choose a tier for a run-time n.
- `device::ldexp_bits(x, e)` and `device::abs_bits(x)` (`<batchlas/device/scalar.hh>`): \f$x
  \cdot 2^e\f$ and a magnitude ordering computed on the IEEE bits, exact for subnormal values on a
  backend whose arithmetic flushes them (Metal fp32) (#284).
- `device::syevd<J, UL, tier::Blocked<32>>` (`<batchlas/device/lapack/syevd.hh>`): xSYEVD /
  xHEEVD in one work-group, `syev`'s `sytrd` and `ormqr` around the in-group `stedc`. Its global
  workspace is about \f$3n^2\f$ elements per matrix (`syev` Blocked: about \f$1.2n^2\f$). Without
  vectors it also runs `stedc` (`NoEigenVectors`, about \f$3n^2\f$ reals of workspace), not
  LAPACK's xSTERF: its W is bit for bit that of the run with vectors, not `syev`'s.
- `l3::cfg::ForWidth<T, W>`, W in {32, 64, 128, 256} (#271): the level 3 preset with W work-items.
  As the `Alg` of a `tier::Blocked` it runs device `getrf`, `getrs`, `gesv` and `syev` on a
  work-group of W items ([guide](guide/device-api.md)).

### Changed {#changelog-2-0-0-changed}

- **Breaking: the global-scope names are opt-in** (#272). The headers no longer re-export `Device`,
  `DeviceType`, `DeviceProperty`, `Event`, `EventImpl`, `Queue`, `QueueImpl`, `Policy`, `Vendor`,
  `str_to_vendor`, `Span`, `is_std_array`, `UnifiedVector`, `BumpAllocator` and
  `workspace_bytes` at global scope by default; they collided with consumers that own a `::Device`.
  Migration: spell the names `batchlas::Queue` (or add `using namespace batchlas;`, or
  `using batchlas::Queue;`, in your own source), or define `BATCHLAS_GLOBAL_NAMES` before the
  first BatchLAS include to get the 1.0 behaviour back. `BATCHLAS_NO_GLOBAL_NAMES` is still
  accepted, and wins when both are defined.
- **Breaking: the installed package no longer sets a C++ standard** (#272): `batchlas.pc` drops
  `-std=c++20` and `BatchLAS::batchlas` drops its `cxx_std_20` compile feature, so a project that passes `-std=c++23`
  itself builds with AdaptiveCpp (which rejects two `-std` flags). Name C++20 or later yourself;
  `find_package(BatchLAS)` fails on a `CMAKE_CXX_STANDARD` below 20.
- An AdaptiveCpp `cuda:sm_XX` install no longer exports `--acpp-cuda-path` in
  `BatchLAS_SYCL_COMPILE_OPTIONS` or `batchlas.pc`: the consumer's acpp picks its CUDA toolkit.
- Quieter configure: a vendor-free build prints `Vendor BLAS: OFF` instead of `Found cuBLAS` and
  `Found LAPACKE`, and a consumer on another clang >= 16 gets one status line instead of the
  compiler-mismatch warning.
- **Breaking: pivots are 1-based `int64_t` on every backend and at every public boundary** (#273).
  1.0 packed int32 pivots into the first half of the `int64_t` span on every backend but `NETLIB`.
  Migration: drop any `as_span<int>()` or `reinterpret_cast` to `int32_t` and read item \f$b\f$'s
  pivot \f$i\f$ as `pivots[b * min(m, n) + i]`. `MatrixView::getrf_residual`, `lu_solve_residual`
  and `pivots_valid` take a `VectorView<std::int64_t>`; their `std::int32_t` forms are gone. The
  device API takes `int` or `std::int64_t` pivot vectors.
- **Breaking (ABI): `SyevOptions` has a new member, `info`** (#272), so its size and layout differ from
  1.0's. Source that names `jobz` and `uplo` compiles unchanged; recompile everything that passes a
  `SyevOptions` between binaries.
- `device::stedc` (and with it `device::bdsdc`) runs LAPACK's tree: (d, e) scaled by a power of two,
  leaves of at most 32 solved by `steqr<Cta<32>>`, the merges level by level. Its eigenvalues and
  vectors change in the last bits, its `buffer_size` changes, and `info` is also 1 when a leaf does
  not converge.
- Device `sytrd` in `tier::Blocked<NB>` takes 0.46-0.59x its earlier time in real types and 0.50-0.68x
  in complex ones (\f$n\f$ = 160 to 320, RTX 4090;
  [evidence](perf/stedc.md#stedc-syevd-after-the-sytrd-and-merge-rework)). Its last bits change, and so
  does its local workspace, which now grows with \f$n\f$ up to 16 KB (real) or 24 KB (complex).

### Fixed {#changelog-2-0-0-fixed}

- The `*_buffer_size` queries no longer reject a view whose data pointer is null: they read only
  shapes, so a caller can size a workspace before allocating the operands.
- Device `syev` in `tier::Blocked<NB>` accepts `W` as a bare `Real*`, as documented; it did not
  compile.
- The installed consumer example (`examples/consumer/main.cc`) no longer discards an `Event`, so it
  builds without the `[[nodiscard]]` warning.
- `stedc` (the host route and `device::stedc`) returned `info` 1, with tridiagonal residuals up to
  \f$6 \cdot 10^{-12}\f$, on 0.2-3% of matrices with an exactly repeated spectrum, and on the fp64 glued
  Wilkinson matrix at \f$n = 511, 512\f$. `laed2` now uses xLAED2's deflation test, \f$|t c s| \le
  \mathrm{tol}\f$ against the last kept pole, in place of a gap test on adjacent poles
  ([evidence](perf/stedc.md#stedc-the-pair-deflation-test)).
- `device::stedc` scaled a tridiagonal whose largest entry is subnormal by an infinite factor.
  Each entry is now scaled by a power of two on its IEEE bits (`device::ldexp_bits`), exactly,
  also on Metal, whose fp32 arithmetic flushes subnormals to zero (#284).
- Device `syev` and `syevd` in `tier::Blocked<NB>` first scale a matrix whose largest entry is
  below \f$\sqrt{\mathrm{safmin}}\f$ by a power of two, as xSYEVD does. On Metal such a matrix
  returned zero eigenvalues (#284).
- `device::stedc` called the host `VectorView` accessors, whose debug asserts left
  `__assert_fail` unresolved when an AdaptiveCpp CUDA consumer built without `NDEBUG`.
- `device::stedc` ranked NaN poles with collisions, so on a non-finite matrix its merges read
  columns through unwritten workspace indices (an illegal address in `device::syevd`). NaN now
  ranks last; such a matrix returns `info` 1.
- `stedc` and `device::syevd` (the host route's merges and the device ops) could return `info` 1 when
  two poles of a merge lay a few ulps apart: `laed4` chose a root's origin at a rounded midpoint
  ([evidence](perf/stedc.md#stedc-convergence-reporting-through-info)).
- `sytrd`, `gebrd` and the band reductions scaled a double reflector norm over float's exponent
  range only: a matrix near \f$10^{-250}\f$ gave wrong eigenpairs with `info` 0, one near
  \f$10^{250}\f$ NaN.
- `device::stedc`'s leaves use the lockstep `steqr` solver. In a very large consumer kernel the
  nested one exhausted the convergence barriers and triggered a ptxas 12 miscompile
  ([evidence](perf/steqr.md#the-sub-group-wide-form-steqr_cta_solve_lockstep)).

## [1.0.0] - 2026-11-22 {#changelog-1-0-0}

First release. Everything below is new relative to "no release"; the groups say what a user of a
pre-release commit (version 0.1.0) will notice.

### Added {#changelog-1-0-0-added}

**Batched operations** (one call factors, solves or decomposes every matrix of a batch):

- Level-3 and level-2 BLAS: `gemm`, `gemv`, `symm`, `syrk`, `syr2k`, `trmm`, `trsm`, and the
  Hermitian `hemm`, `herk`, `her2k`, with native kernels at cuBLAS parity on `sm_89` and `sm_120`
  (#60, #62, #188, #190, #195).
- Factorizations and solvers: `potrf`, `potrs`, `potri`, `posv`; `getrf`, `getrs`, `getri`,
  `gesv`, `inv` (#5, #115, #202); `geqrf`, `orgqr`, `ormqr` (#10, #21); Bunch-Kaufman
  `sytrf`, `sytrs`, `sysv` (#206); non-square `getrf` and `geqrf`, and `Upper` `potrf` (#195).
- Symmetric and Hermitian eigenvalues: `syev` (one-sided Jacobi, fused CTA, blocked and two-stage
  drivers, #39, #40, #45), `syevx` with LAPACK-style index (`il`/`iu`) and value (`vl`/`vu`)
  ranges through direct, Chebyshev-filtered and LOBPCG solvers (#44, #49, #54), `lanczos`,
  `ritz_values` (#24, #32), the generalized problem `sygst`, `sygvd`/`hegvd`, `sygvd_factored`
  (#205), the matrix function `syfn` (#203) and eigenvector alignment `syev_align` (#204).
- Tridiagonal and band reduction: `sytrd`, `steqr`, `stedc` (level-synchronous divide and
  conquer, #43, #55), `stebz`, `stein`, `tridiagonal_solver`.
- SVD: `gesvd` (one-sided Jacobi and blocked bidiagonalization, thin vectors, complex), `gebrd`,
  `bdsqr`, `bdsdc`, `ormbr` (#66, #67, #195).
- Sparse: CSR `spmm` and `iluk` (ILU(k)) as a LOBPCG preconditioner (#46, #105).
- Utilities: `ortho`, `norm`, `cond`, `transpose` (#6), `lascl`, matrix and CSR generators.
- Scalar types `float`, `double`, `std::complex<float>` and `std::complex<double>` (#31); Apple
  GPUs run `float` and `std::complex<float>` only.
- Masked batches: every op honours a `MatrixView` mask and skips the masked-out matrices (#210,
  #211, #212).

**Backends and platforms:**

- `CUDA` backend: native SYCL kernels routed per shape against cuBLAS, cuSOLVER and cuSPARSE.
- `NETLIB` backend: host LAPACKE/CBLAS plus native kernels on a CPU device (#7, #26).
- Vendor-free builds (`-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF`): native batched `gemm`, `trsm`, `potrf`,
  QR, LU, `gemv` and `spmm` on the GPU (#94, #109), native factorizations at n = 4..512 (#115) and
  double `syev` for n = 449..1600 (#201).
- Host-native routes in vendor-free builds: a host queue with no LAPACKE/CBLAS runs BatchLAS's own
  kernels, the ones the GPU runs, through the `BATCHLAS_HAS_HOST_NATIVE` gate (a5827d36). Adopted
  by `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `trmm`, `trsm` (93a04e38); `getrf`,
  `getri`, `getrs`, `gesv` (4ffe6fb8); `potrf`, `potrs`, `posv`, `sytrf`, `sytrs`, `sysv`, with
  `potri` through its children (f189aa8e); `geqrf`, `orgqr`, `ormqr` (4b9afda2); `gesvd` blocked,
  `sygst` blocked, `sygvd` (masked batches too) and `syfn` (f3110eca); `syev` blocked, `syevx`
  Direct, `steqr` and `stedc` divide and conquer (5d813bbd, 021e11db). `gemm`, `gemv` and `spmm`
  already ran natively on a vendor-free host. Which families stay GPU-only there, and why, is in
  [the host-native gate](design/vendor-independence.md#the-host-native-gate). These host routes
  honour a batch mask where a host BLAS refuses one: `gemm`, the level-3 ops, `potrf`, `posv`,
  `potrs`, `sygvd_factored`, blocked `ormqr`, `ortho`, `ritz_values`, `syfn`, `syfn_from_eigen`,
  `syev_align` and `lanczos` (tested in 8684a076).

- Two SYCL implementations from one tree: DPC++ (`intel/llvm` with CUDA) and AdaptiveCpp 25.10
  (#162, #178, #180); AdaptiveCpp on Linux is **experimental** and carries its own failure ledgers.
- Apple GPUs through AdaptiveCpp Metal (`Backend::SYCL`, `float` and `complex<float>` on the GPU,
  `double` on the host) with tuned `apple_m5_max` tables (#182, #216, #217, #218).

**Kernel selection and tuning:**

- Flat, per-device kernel selection: each op reads `tuned/<op>.<device>.txt`; tables ship for
  RTX 4090 (`sm_89`), RTX PRO 6000 (`sm_120`) and Apple M5 Max (#144, #146, #147, #164).
- `BATCHLAS_<OP>_ROUTE=<choice>` pins one op's kernel and `BATCHLAS_SELECT_TRACE=1` prints every
  choice (#109, #144, #224).
- `batchlas_tune`, a tiered tuning engine to measure tables for new hardware (#152, #186, #191).
- `batchlas::verify`, one verification library shared by tests, benchmarks and the tuner (#163).

**APIs:**

- A C++20 API (C++23 consumers supported) built on `Queue`, `Matrix`/`MatrixView`, option structs
  with designated initializers and returned `Event`s; workspaces sized by `*_buffer_size` and
  leased per queue (#50, #92, #183).
- A `batchlas::` exception hierarchy (`invalid_argument`, `unsupported`, `convergence_error`, ...)
  with per-item convergence status (#113, #194).
- `batchlas::linalg`: `matmul`, `solve`, `eigh`, `svd` and elementwise operations (#185).
- `batchlas::device`: BLAS and LAPACK callable from inside your own SYCL kernels (#250), usable
  header-only from a plain checkout with `-I <checkout>/include` (#259; f5b78b5c, fffe59a0).
- Four new ctest-checked device API examples in `examples/device/`: `geqrf_orgqr.cc` (QR with Q
  formed), `sytrf_sytrs.cc` (an LDL^T solve), `gesvd_any_n.cc` (the SVD at any n) and
  `spmm_csr.cc` (a CSR sparse-dense product), each in `float` and, where the device has fp64,
  `double` (ctest `device_example_geqrf_orgqr`, `_sytrf_sytrs`, `_gesvd_any_n`, `_spmm_csr`).
- `<batchlas/version.hh>` with `BATCHLAS_VERSION_MAJOR`, `_MINOR`, `_PATCH` and
  `BATCHLAS_VERSION_STRING`, included by `<batchlas.hh>` and usable header-only; the Python module
  exports the same string as `batchlas.__version__` (48ddcc27).
- `queue_from_sycl` interop with an existing `sycl::queue` (#199).
- Optional Python bindings (pybind11) with NumPy/SciPy interop, `batchlas.linalg` and a
  notebook examples suite (#41, #185).

**Build, install and documentation:**

- `make`, `make install`, `make check` over CMake presets; an installed CMake package
  (`find_package(BatchLAS CONFIG)`, target `BatchLAS::batchlas`) and a `batchlas.pc` pkg-config
  file (#70, #114, #258).
- Versioned shared libraries (`SOVERSION`), one exported target and a bounded export surface
  (#114); `@loader_path` install rpaths on macOS (#218).
- A source-only GitHub Release per `v*` tag, its notes taken from this file
  (`.github/workflows/release.yml`, 21fd1d35).
- A documentation site with the API reference, user guides, algorithm pages and the measurements
  behind every routing decision (#149, #153, #233, #234); the versioning and compatibility promise
  classifies every installed header as covered or not (94a82d64, 31bcc10c).
- CI: static checks, AdaptiveCpp compile and consumer jobs, and a GPU build-and-test gate (#111,
  #170). The consumer test checks that `find_package` accepts 1.0 and refuses 0.99, 1.1 and 2.0
  (955fc341, 2b905dcf, 54847b98).

**Docs (the device API reference):**

- A user guide to the in-kernel device API, [the device API](guide/device-api.md), with the
  compiled examples; [device-la.md](design/device-la.md) is now the design record, and the
  device measurements moved to [perf/device-la.md](perf/device-la.md).
- The API reference "In-kernel BLAS and LAPACK" is split into child groups (launch, executors,
  operands, arithmetic, BLAS levels 1 to 3, seven LAPACK families, sparse, and low-level);
  `batchlas::device::detail` is hidden, and the device inline macros no longer appear in
  signatures.
- The semantic-versioning promise for the device API covers the members of those child groups
  except the low-level group
  ([versioning and compatibility](guide/compatibility.md)).
- Every device header has a Doxygen file brief and lists its members in its group: the core,
  launch and operand headers (`device.hh`, `core`, `arith`, `exec`, `grid`, `operand`, `interop`,
  `view`, `scalar`, `reduce`, `sg_partition`, `tier`, `launch`, `workspace`); BLAS levels 1 to 3,
  the LAPACK auxiliaries and sparse, with each routine's contract; the solvers (`potrf`, `potrs`,
  `posv`, `potri`, `trtri`, `lauum`, `getrf`, `getrs`, `getri`, `gesv`, `inv`, `sytrf`, `sytrs`,
  `sysv`, `sygst`) with their tiers, workspace and every `info` value; QR and SVD (`geqrf`,
  `larft`, `larfb`, `orgqr`, `ormqr`, `ormbr`, `ortho`, `gebrd`, `gesvd`, `bdsqr`, `bdsdc`); and
  the eigensolvers (`syev`, `sytrd`, `sy2sb`, `sb2st`, `steqr`, `stedc`, `stebz`, `stein`,
  `ritz_values`), each with its 32-wide sub-group requirement.
- Panel kernels, tuned-gemm internals and kernel-specific helpers are listed in the low-level
  group, which the compatibility promise does not cover.
- The device signature index moves under API reference, In-kernel BLAS and LAPACK. It is grouped
  by device API group and header, wrapped to 80 columns, and gives each signature its brief and a
  link to the member; low-level helpers are listed apart. Its page is now
  `group__design__device__la__api.html` (old bookmarks to `design_device_la_api.html` break).
- Docs theme: code examples no longer break lines inside linked identifiers, table code no longer
  breaks mid-identifier, scrollable code blocks and tables show a visible scrollbar, and two pages
  no longer show a stray backslash in code.

- Vendor-free hosts also run `syevx`'s DirectSubset, LOBPCG and Filtered families and `ormbr` natively,
  each honouring a batch mask (fd7f8fc7, 88092f2c, e485696e). Tests that used to skip there run: `gemm`
  with k = 0, blocked `sytrs` parts, the level-3 and `syfn` mask cases, the `sytrf` device API and
  blocked `gesvd` parity (c7d34ace, a6ed12c3, 953f010f).

### Changed {#changelog-1-0-0-changed}

- The library version is 1.0.0 and `SOVERSION` is 1 (`libbatchlas*.so.1`, `libbatchlas*.1.dylib`);
  the CMake package version check moved from `ExactVersion` to `SameMajorVersion`. Configure stops
  when `include/batchlas/version.hh` disagrees with `project(BatchLAS VERSION ...)` (48ddcc27).
- Public types live in `namespace batchlas`; nothing is declared in the consumer's global
  namespace (#110).
- `BATCHLAS_*` environment variables are read once into a `Settings` object (#112).
- `Matrix` is a `MatrixView`; the owning-argument forwarders are gone (#183).
- Headers install under `<prefix>/include/batchlas/`, included as `<batchlas/...>` (#70, #184).
- The Apple GPU build needs AdaptiveCpp with every local patch in
  `scripts/macos/adaptivecpp-patches/`, now 0001 to 0015. Patch 0014 infers Metal pointer address
  spaces over PHI and select cycles, and 0015 binds null pointer kernel arguments as null; without
  0014 the `complex<float>` paths of `potrf`, `posv`,
  `potrs`, `potri`, `sygvd` and `ortho` fail to compile their shaders (388da162, cb7244fe,
  3bc8fa93, b2284df3). See
  [macOS: Apple GPU through AdaptiveCpp Metal](guide/build.md#macos-apple-gpu-through-adaptivecpp-metal).
- `gesvd` in CTA mode solves the bidiagonal directly (`bdsdc`/`bdsqr`) like blocked, instead of
  through the normal equations; `BATCHLAS_GESVD_BIDIAG=normal` still selects the old path
  (61d8703e).
- The CTA entry points (`sytrd_cta`, `gebrd_cta`, `ormqx_cta`, `syev_jacobi_cta`,
  `syev_cta_fused`, `gesvdj_cta`) throw `batchlas::unsupported` on a CPU queue instead of failing
  in the SYCL runtime, and every caller that picks a CTA kernel by sub-group size also asks for a
  GPU (4a73d559).
- `potri` gains a `blocked:nb=32` candidate for complex types, last in candidate order, so a device
  with 32 KiB of local memory has a kernel above the CTA ceiling; `can_run` and the launch read the
  same ceiling (7e5d7baa).
- Blocked `sytrs` splits the batch into near-equal parts, so its `trsm` and `gemm` children select
  at one batch size and every item of a batch gets the same bits (9693cc0a).
- On a vendor-free host, `gesvd` refuses a masked batch (its `gebrd` and `ormbr` children cannot
  skip an item), and `syev` runs `blocked` only (f3110eca, e9e516da).

- `gesvd` with `BATCHLAS_GESVD_BIDIAG=normal`: a thin tall U is forced to the direct bidiagonal
  solve in CTA mode too, as in blocked mode, and complex types never take the normal equations
  (d166fba4).
- `her2k` past the device's grid runs as `fold` slices on every CUDA build, vendor-free included
  (3fe1b945).

### Fixed {#changelog-1-0-0-fixed}

- `gesvd_cta` left singular vectors lost orthogonality as eps times kappa squared
  ([defect 18](design/known-defects.md#defect-18-gesvd_cta-left-vectors-lose-orthogonality-as-eps-times-kappa-squared),
  61d8703e).
- Apple GPU (Metal) wrong answers:
  - `sygst` blocked, and through it `sygvd`: a partly live sub-group passed `sygs2_group`'s
    barriers twice, because AdaptiveCpp's Metal code repeats a barrier on both sides of a per-item
    branch (b733fbab). The diagonal group now fits the device's local memory, so `complex<float>`
    `blocked:nb=32` runs on Apple (55903879).
  - `syev_cta` returned a wrong largest eigenvalue on graded input: Metal flushes subnormals, and
    `larfg_lanes`' unscaled sum of squares lost every |x| below 2^-63; the norm is now scaled
    by a power of two (53fcac77).
  - Jacobi's float rotation cosine on AdaptiveCpp takes the FMA Newton step the NVPTX path uses
    (53fcac77).
  - `potri` admitted orders its CTA kernel could not launch (7e5d7baa).
  - `steqr_wg` returned a non-orthonormal `Z` for masked `float` batches: a per-pass fill of the
    rotation slots lost writes in AdaptiveCpp's batched Metal command buffer (the null-binding bug
    patch 0015 fixes, below). The sweep kernel now writes every rotation slot itself and the fill is
    gone (2dea7e5a).
  - `latrd_lower_run` (the blocked `sytrd` panel), the `latrd` grid kernel and `sb2st_hh_chase`
    scale a reflector's norm by a power of two before the sum of squares, as `larfg_lanes` does, so
    tiny entries keep their norm where subnormals flush (da319bdf, a66f431d, 02b51e38, 28a0b78a).
- DPC++ OpenCL CPU (vendor-free host) wrong answers and crashes:
  - `portable::group_broadcast` reached only lanes 0..15 of a 32-wide sub-group, which broke the
    blocked device `syev` from n = 18; it is now exact for every trivially copyable type (34eb2e99,
    1066d690).
  - `portable::joint_exclusive_scan` carried a wrong value between chunks, so device `stedc`
    gathered out of bounds (ed2c6148).
  - `ormqx_cta` did not pin its sub-group size to 32 and returned item-dependent garbage on a
    narrower sub-group (265915cb).
  - `sygs2_group`'s unrolled loads were miscompiled for `complex<double>` (85e71a45), and the
    `gesv` tiny tier's CPU image solved float n = 31, 32 wrongly (b9f9a8f0, 4fe69005).
  - `sytrd_sb2st`'s work-group kernel let later sub-groups read the next step's counters; they are
    now double-buffered (ef5757dc).
  - `syev` blocked and `syevx` Direct under-sized their workspace when the device asks for
    128-byte alignment (09d24192).
- `steqr` scaled a block of subnormal entries by infinity; `stedc`'s graded float leaves now
  converge (84782e3e).
- `linalg` wrappers freed a queue's buffers while a copy was still running when a call inside them
  threw; they now drain the queue first (81b11727).
- `steqr`: inverted QL/QR direction choice (#122) and a pathological runtime in the legacy path
  (#42).
- `stedc`: a FusedCta deadlock (#55) and values-only mode (#220).
- Work-group broadcasts fenced on AdaptiveCpp multipass CUDA/HIP, fixing wrong `syev` and
  `gesvd` results there (#219).
- Packed CTA kernels no longer return before a barrier (#209).
- ILU(k) factorization (#46); raw-view vendor calls, `lanczos`, AdaptiveCpp queue ordering and
  `trsm` with `alpha = 0` (#220).
- Backend parity and kernel-numerics fixes from the readiness audit (#168, #169, #171, #173, #175,
  #176).
- CPU-only builds (#126) and builds for NVIDIA architectures DPC++ has no alias for (#129).

- Apple GPU (Metal): AdaptiveCpp's Metal runtime left a null pointer kernel argument's buffer slot
  unset in flat argument mode, so a kernel read a stale pointer bound by an earlier encoder of the
  same command buffer. That was the lost `steqr_wg` fill above; patch 0015 binds null as null
  (cc59373d, ee120f5a).
- `gebrd` (`gebd2` and the group panel) and the legacy `sytrd` small path scale their reflector
  norms by a power of two, so entries below 2^-63 keep their reflector; the unused unscaled `larfg`
  branch is gone (bbad010e, b7907a00).
- The spectral norm (blocked `syev`) of a rank-deficient float matrix turned NaN: a column whose
  entries had all decayed to subnormals got an infinite reflector scale. `larfg_scalars` now
  returns the identity when 1 / (alpha - beta) overflows; every finite case is bit-identical
  (19794733).
- `syevx` Direct, Filtered and DirectSubset under-reported their workspace by up to one alignment
  quantum on an unaligned workspace base and threw `workspace_error`; they now size it with a
  `measuring()` replay (7dd5cbb4, 88092f2c).
- `gesvd` in CTA mode under `BATCHLAS_GESVD_BIDIAG=normal` could write past a thin tall U; only the
  CTA entry's thin-job refusal kept it unreachable (d166fba4).
- `syevx` DirectSubset needs a device with 32-wide sub-groups (`sytrd_sy2sb`'s WY update). Auto and
  `BATCHLAS_SYEVX_ALGORITHM` run Direct elsewhere (AdaptiveCpp's OpenMP host), and an explicit
  `SyevxAlgorithm::DirectSubset`, `syevx_direct_subset` or its size query throws
  `batchlas::unsupported` before any launch, instead of failing mid-call in `larft` (757348c6).

### Known limitations {#changelog-1-0-0-known-limitations}

- Some norms still use an unscaled sum of squares: `ortho`'s normalisation, `lanczos`' beta,
  `ritz_values`, `syevx` LOBPCG, `house2` in the tridiagonal solver and `lange` (Frobenius). On a
  device that flushes subnormals (Apple GPUs) they lose accuracy when every entry of a vector is
  below about 2^-63; no test input reaches that, and they are scheduled for 1.x
  ([known defects](design/known-defects.md)).
- AdaptiveCpp on Linux (generic and multipass CUDA) is experimental in 1.0.0: it is built and tested,
  but its known failures (`tests/known-failures-acpp*.txt`) are not release-blocking. ROCm is
  unsupported (code paths only).

[Unreleased]: https://github.com/jonasdelacour/BatchLAS/compare/v2.0.1...HEAD
[2.0.1]: https://github.com/jonasdelacour/BatchLAS/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/jonasdelacour/BatchLAS/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/jonasdelacour/BatchLAS/releases/tag/v1.0.0
