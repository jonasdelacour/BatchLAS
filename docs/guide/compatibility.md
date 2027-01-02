# Versions and compatibility {#guide_compatibility}

> **Status:** current

BatchLAS follows [Semantic Versioning](https://semver.org). Within one major version, code written
against the covered API keeps compiling, and a program linked against one 2.x runs with a later 2.x
built by the same compiler. A minor release only adds; a patch release only fixes. The promise is kept
by review, not by a tool.

| Ask for the version | Result |
| --- | --- |
| `<batchlas/version.hh>` (in `<batchlas.hh>`) | `BATCHLAS_VERSION_MAJOR`, `_MINOR`, `_PATCH`, `BATCHLAS_VERSION_STRING` |
| `find_package(BatchLAS 2.0 CONFIG)` | any 2.x at or above 2.0 |
| `pkg-config --modversion batchlas`, `batchlas.__version__` in Python | the full number |
| the SONAME | the major version: `libbatchlas*.so.2`, `libbatchlas*.2.dylib` |

## Covered {#compatibility-covered}

- `<batchlas.hh>` and everything it declares in `namespace batchlas`, and the headers under
  `<batchlas/blas/>`.
- `<batchlas/error.hh>`, `<batchlas/no_route.hh>` (a minor release may add an `Op`),
  `<batchlas/settings.hh>`, `<batchlas/version.hh>` and `<batchlas/sycl_interop.hh>`.
- `<batchlas/config.hh>`: including it, and its macros `BATCHLAS_DEVICE_NO_VECTOR_TYPES`,
  `BATCHLAS_SYCL_IMPL_ACPP` and `BATCHLAS_ACPP_SLM_OPTIN`.
- The device API: the members of the child groups of @ref api_device, except @ref api_device_lowlevel.
- What the Python modules `batchlas` and `batchlas.linalg` export.

## Not covered {#compatibility-not-covered}

These may change in any release:

- `<batchlas/internal/...>`, `<batchlas/device/detail/...>`, `batchlas::device::detail` and
  @ref api_device_lowlevel.
- The headers under `<batchlas/util/...>`. `Device`, `Event`, `Queue`, `Span`, `UnifiedVector` and
  `WorkspaceLease` are covered, but include `<batchlas.hh>` for them.
- The generated `<batchlas/backend_config.h>` and `<batchlas/export.hh>`, and
  `<batchlas/acpp/annexg_complex.hh>`.
- Which kernel runs, and with it the speed and the last bits of a result: `<batchlas/tuning_params.hh>`,
  the selection rules, the `BATCHLAS_*` tuning variables and the `BATCHLAS_<OP>_ROUTE` spellings.
- Anything that isn't installed, such as `<batchlas/verify/...>` and the benchmark tools, and the
  ROCm backend, which is never built or run.
