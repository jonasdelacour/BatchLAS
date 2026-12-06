# Consuming BatchLAS from an outside CMake project {#consumer_example}

A standalone project that calls `find_package(BatchLAS 1.0 CONFIG REQUIRED)`, runs a batched
`gemm` and checks the result against a hand-computed reference. It is never
`add_subdirectory()`'d: everything it needs must come from the install prefix.

```
consumer/
  CMakeLists.txt                     # the whole recipe
  main.cc                            # batched gemm + reference, layout documented
  decoy_include/blas/enums.hh              # include-collision probe, see below
  decoy_include/util/workspace.hh          #   "
  decoy_include/internal/ormqr_blocked.hh  #   "
```

`../consumer_test.sh` runs this from CTest: it installs to a temporary prefix, then configures,
builds, runs and checks. To run it by hand:

```bash
examples/consumer_test.sh --build-dir build --compiler /opt/dpcpp-cuda/bin/clang++
```

## Three requirements

**1. `-DCMAKE_CXX_COMPILER` must be the SYCL compiler that built BatchLAS.** Set it for the whole
project and for every project that links BatchLAS:

```bash
cmake -S examples/consumer -B build-consumer \
      -DCMAKE_CXX_COMPILER=/opt/dpcpp-cuda/bin/clang++ \
      -DCMAKE_PREFIX_PATH="$HOME/inst"
```

- A consumer that submits its own kernels needs the SYCL flags of the implementation BatchLAS was
  built with: `-fsycl` for DPC++, `--acpp-targets=...` for AdaptiveCpp. The package names them in
  `BatchLAS_SYCL_COMPILE_OPTIONS` / `BatchLAS_SYCL_LINK_OPTIONS` (`BatchLAS_SYCL_IMPL` says which
  implementation). This example applies them (`BATCHLAS_CONSUMER_USE_SYCL_FLAGS`, on by default).
  The exported package does not force SYCL flags onto consumer translation units.
- BatchLAS's public templates carry C++20 `requires` clauses. Clang mangles the constraint into the
  symbol name and GCC does not. Headers compile under `g++` (checked with GCC 15.2), then the link
  fails with `undefined reference to batchlas::Matrix<float, ...>::Matrix<float, ...>(int, int, int, int, int)`,
  for a symbol that `nm` shows as present. A host-only translation unit, one that writes no
  kernels, may use a plain Clang instead: `clang++-20` and `clang++-21` built, linked and ran this
  example against a DPC++ build and an AdaptiveCpp install, with the SYCL implementation's headers
  on the include path and its runtime on the link line. A translation unit that writes kernels
  needs the SYCL compiler.

`find_package(BatchLAS CONFIG REQUIRED)` succeeds under the wrong compiler, so the failure appears
later, in code that does not mention BatchLAS.

**2. Call `ctx.wait()` before reading results.** Every call is asynchronous and returns an `Event`.
Reading the output early returns the buffer's old contents (usually the zeros it was initialised
with). That is a silently wrong answer, not a crash. `main.cc` marks the line this depends on.

Pointers passed to a `MatrixView` must be device-accessible (USM); a host pointer throws
`batchlas::invalid_argument` on a GPU but passes on a CPU device, so test on the device you ship
on. The owning `Matrix` allocates USM shared memory, so host-side fills are fine.

**3. DPC++: `LD_LIBRARY_PATH` must cover the SYCL runtime.**

```bash
LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib:"$HOME/inst/lib" ./build-consumer/hello_batched_gemm
```

A DPC++ executable links `libsycl.so.9` and has no RUNPATH that finds it; the RUNPATH a DPC++
install of BatchLAS records for its own libraries is not inherited, and the runtime loads its
device adapters from the same directory. Add the compiler's runtime directory
(`<dir of the compiler>/../lib`). CMake gives the executable an RPATH for the BatchLAS libraries
it links. Adding `<prefix>/lib` is harmless if the package is relocated.

AdaptiveCpp needs nothing: `acpp` writes its own `lib` directory and the CUDA toolkit's `lib64`
into the executable's RUNPATH, so the example runs with `LD_LIBRARY_PATH` unset (checked with
`--acpp-targets=cuda:sm_89`).

## Layout contract

Dense matrices are column-major and batched by stride. Element `(i, j)` of batch item `b` is at

```cpp
view.data_ptr()[b * view.stride() + j * view.ld() + i]
```

`Matrix(rows, cols, batch)` packs `ld() == rows` and `stride() == rows * cols`; a view over another
buffer can have larger values (@ref design_matrix_model).

## The decoy headers

Each file in `decoy_include/` is a bare `#error` named like a top-level header a library could
claim (`blas/enums.hh`, `util/workspace.hh`, `internal/ormqr_blocked.hh`). The consumer's own
include directories are searched before the imported `-isystem` ones, so an unprefixed include in a
BatchLAS header would pick one up. `consumer_test.sh` rebuilds with `-DBATCHLAS_CONSUMER_DECOY=ON`
and also checks nothing is installed at `<prefix>/include/{blas,util,internal}`.

## The version checks

`consumer_test.sh` also requires the installed `<batchlas/version.hh>`, the package's
`BatchLAS_VERSION`, the `batchlas version = ...` line the example prints and the libraries' SONAME
major to agree. The example's own request, 1.0, must be accepted (ExactVersion would refuse it). It
then configures the example again with `-DBATCHLAS_CONSUMER_REQUIRE_VERSION=0.99`, `=1.1` and `=2.0`
and fails unless `find_package` refuses all three: 0.99 is what AnyNewerVersion would accept, and
1.1 and 2.0 catch a hand-written version file that accepts too much. Before that it runs the same
requests against CMake's own ExactVersion and AnyNewerVersion files, so a probe that no longer tells
the modes apart fails the test
([versioning and compatibility](../../docs/cpp-api.md#versioning-and-compatibility)).
