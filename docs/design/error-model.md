# Error model {#design_error_model}

> **Status:** current.

Failures BatchLAS diagnoses are thrown as `batchlas::` types. Each derives from its former `std::`
base and from the empty tag `batchlas::exception`. Callers catch by reason, by origin, or as
`std::exception`. User summary: [What gets thrown](../cpp-api.md#what-gets-thrown). Export
requirements: @ref design_symbol_visibility.

## error model: why a hierarchy exists

Each leaf keeps its `std::` base, so existing handlers match, in Python too. The runtime arm must derive from `std::runtime_error`.

## error model: failures that stay outside the hierarchy

`std::bad_alloc` and `sycl::exception` are not wrapped, so `catch (const batchlas::exception&)` does not see them.

## error model: kernel selection throws {#error-model-kernel-selection-throws-outside-the-hierarchy}

Flat kernel selection (`src/select/`) throws only `batchlas::` types:

- `invalid_argument`: `BATCHLAS_<OP>_ROUTE` or a `ScopedPin` does not parse, is not a compiled candidate, or cannot run the shape.
- `NoRouteError`, an `unsupported`: no vendor library and no native kernel for the request.
- `internal_error`: a rule names an unknown spelling.

## error model: the three tag-base rules

`batchlas::exception` is an empty tag. It makes `catch (const batchlas::exception&)` match every class
in the header and nothing else. All three rules fail silently when broken. `tests/error_model_tests.cc`
asserts them.

1. **Do not derive the tag from `std::exception`.** Each leaf already has one `std::exception`
   subobject. A second one makes `catch (const std::exception&)` ambiguous, and the exception calls
   `std::terminate`.
2. **Inherit the tag virtually in every leaf.** Only `detail::exception_bridge<StdBase>` spells the
   inheritance. A class with two arms would otherwise get two tag subobjects, and the tag catch would
   stop matching it. The cost is one vptr on the error path.
3. **Do not declare `what()` on the tag.** It does not override a pure virtual, so every leaf becomes
   abstract and the build fails. Use `message()` to read the text from a tag handler.

Rule four (every class carries `BATCHLAS_API`) is in
[symbol visibility: exception typeinfo must be exported](symbol-visibility.md#symbol-visibility-exception-typeinfo-must-be-exported).

## error model: what each class tells a caller

| Class | Meaning | Retry? |
| --- | --- | --- |
| `invalid_argument` | The call violates the API contract. | No; fix the call. |
| `out_of_range` | An index is outside its container (`MatrixView::at`, `batch_item`). | No. Kept separate so Python raises `IndexError`. |
| `error` | Base of the runtime arm. The library never throws it directly; `benchmarks/` throws it for an OS I/O failure (open, lock, write, a failed child command). | n/a |
| `unsupported` | No route, kernel or backend in this build on this device serves the request. | Not as asked; another route, backend, type or shape may work. |
| `device_error` | The device or its vendor runtime failed. | Sometimes. A repeating status code is a real fault. |
| `workspace_error` | Scratch is too small, or the arena ran out. | Yes: re-query `*_buffer_size()`, or halve the batch. |
| `convergence_error` | An iteration did not converge, or a factorisation broke down (LAPACK `info > 0`). | With different parameters. |
| `internal_error` | BatchLAS is internally inconsistent. | Never; report it. |
| `api_misuse` | A valid call in the wrong state, order or thread. | Reorder the calls, or confine the object to one thread. |

`gesv`, `posv`, `potrs`, `potri` and `sysv` throw `invalid_argument` for a heterogeneous batch. An empty problem is a no-op, not an error.

## error model: Python exception classes {#error-model-python-exception-classes}

`python/batchlas/bindings/runtime.cc` registers one class per C++ class and a translator; all are
exported from `batchlas`.

| C++ | Python | Builtin base |
| --- | --- | --- |
| `exception` | `BatchLASException` | `Exception` |
| `invalid_argument`, and any other `std::invalid_argument` | `InvalidArgumentError` | `ValueError` |
| `out_of_range`, and any other `std::out_of_range` | `OutOfRangeError` | `IndexError` |
| `error` | `BatchLASError` | `RuntimeError` |
| `unsupported`, `device_error`, `workspace_error`, `convergence_error`, `internal_error`, `api_misuse` | `UnsupportedError`, `DeviceError`, `WorkspaceError`, `ConvergenceError`, `InternalError`, `ApiMisuseError` (each a `BatchLASError`) | `RuntimeError` |
| `NoRouteError` | `NoRouteError` (an `UnsupportedError`), with `op`, `backend` and `dtype` attributes | `RuntimeError` |

## error model: batch-wide convergence errors

A `convergence_error` says some item failed, not which. Per-item status is reported by `potrf`, `getrf`
and `getri` (factorisation) and by `syev`, `syevx`, `gesvd`, `steqr` and `stedc` (convergence). See
[Convergence status](../cpp-api.md#convergence-status-syev-syevx-gesvd-steqr-stedc).

`info` is an accumulator: the called entry point zeroes it and nested solves only raise it. `stein` has no convergence test.
