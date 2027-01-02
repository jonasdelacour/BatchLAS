# API conventions {#design_api_conventions}

> **Status:** current

Why the entry points in `include/batchlas/blas/` look the way they do. User-facing rules:
[the C++ API guide](../cpp-api.md); exception classes: @ref design_error_model.

## api conventions: the backend is bound to the Queue by with_backend

`with_backend(ctx, f)` turns the queue's runtime `Backend` into an `std::integral_constant` and
passes it to `f`:

```cpp
with_backend(ctx, [&](auto B) { return gemm<B.value, T>(ctx, ...); });
```

- Only backends compiled into the build have a `case`; any other throws `batchlas::unsupported`.
- Naming a backend never pins a kernel. `BATCHLAS_<OP>_ROUTE` pins it ([flat kernel selection](flat-kernel-selection.md)).
- Two spellings: `gemm(ctx, ...)` takes the backend from the queue, `gemm<B>(ctx, ...)` fixes it. Library code under `src/ops/` must use `<B>`.

## api conventions: the variadic dispatch overload and its requires-clause

`BATCHLAS_DISPATCH_ON_QUEUE(NAME)` defines the backend-deducing overload of
`template <Backend Back, ...> R NAME(Queue&, ...)`, so callers write `NAME(ctx, ...)`.

- It forwards a pack. The signature is not restated, and the primary's default arguments still apply.
- The requires-clause is mandatory. Without it the overload accepts any argument list and fails inside its body.
- Even constrained, the pack binds prvalues better than `const MA&`, so `getrf(ctx, A.view(), pivots)` reaches `getrf<Backend>` past the option
  overload's checks. Repeat checks on both overloads.

## api conventions: shape checks live on both option overloads

- Shape preconditions (`detail::require_square`, `require_same_rows`, `require_span_at_least`, ...; `blas/options.hh`) throw
  `batchlas::invalid_argument`, on both the deducing overload and `template <Backend B, ...>`.
- Output spans use `>=`, not `==`: a caller may slice one arena across several calls.
- `geqrf` has no squareness check, and its `tau` must hold `min(m, n)` entries per item.
- Positional primaries that take an explicit workspace are unchecked: native drivers call them per iteration.

## api conventions: a Matrix is a MatrixView

`Matrix<T, F>` publicly derives from `MatrixView<T, F>` over its own storage, and `Vector<T>` from
`VectorView<T>`. An owning argument binds to a view parameter as its base, and template deduction
accepts it (derived-to-base deduction), so every entry point and every `MatrixView` member takes
it with no forwarder and no `.view()`.

- The owning class holds the storage and re-points the view half after every allocation.
- A generic parameter (`auto v`, `const T&`, a CTAD or braced context) takes the `Matrix` itself:
  by value that is a deep copy, and a catch-all `f(const T&)` beats `f(const MatrixView<T>&)`.
  Pass `.view()` there.

## api conventions: the USM pointer check

A bare pointer from host memory (`std::vector`, `new`, `malloc`) reaches the device as a wild
address. The result is `CUDA_ERROR_ILLEGAL_ADDRESS`, then an abort that no `catch` can stop.
Checked spellings throw `batchlas::invalid_argument` naming the argument
(`Queue::require_device_accessible`): by position from the dispatch macro, by name from option
overloads (`BATCHLAS_CHECK_ARGS`, e.g. `gemm: A`).

- Not checked: an empty `Span`, and a view that addresses no element (`MatrixView<T>()` is the spelling for an unused optional matrix).
- Cost: about 70 ns per pointer argument. On a CPU device any non-null pointer passes.
- Off switch: `BATCHLAS_SKIP_POINTER_CHECKS=1`, honoured only when `BATCHLAS_ALLOW_UNSAFE_ENV` is ON and latched on first use.

## api conventions: two workspace spellings, never a defaulted span

Option overloads come in pairs: one takes `Span<std::byte> ws`, the other leases scratch from the
queue's arena, sized by the matching `*_buffer_size`.

- Do not merge them with `Span<std::byte> ws = {}` and a null check: a `BumpAllocator` sizing pass hands out non-null, unbacked pointers, so a null
  check cannot tell a sizing pass from a caller's workspace (@ref design_workspace).
- Sizing branches exactly as the call does.
- On an out-of-order queue, releasing an arena lease drains the queue. Pass your own span to stay asynchronous.

## api conventions: T comes from the matrices, never from the option struct

Option structs are templates on `T`. The option overloads deduce `T` from the matrices, through
`T = detail::dense_scalar_t<MA>`. An option struct in a deduced position makes `{.alpha = 2.0f}`
ill-formed.

- `HerkOptions`: `alpha` and `beta` are real. A complex `alpha` would make \f$\alpha A A^H\f$ non-Hermitian.
- `Her2kOptions`: `alpha` is complex and `beta` is real. \f$\alpha A B^H + \bar\alpha B A^H\f$ is Hermitian for any `alpha`.
- `GesvdOptions::hermitian_uplo` is a `std::optional<Uplo>`. An engaged value selects the Hermitian overload.

## api conventions: the bare braces potrf trap

`potrf`'s option and positional overloads both accept `{}`. A bare `{}` matches `Uplo` exactly, so
`potrf(ctx, A, {}, ws)` means `Uplo{}` (Upper), not the default `PotrfOptions`.

A deleted overload taking `detail::EmptyBracesAreAmbiguous` makes the bare `{}` a compile error.
**Write `PotrfOptions{}` or `Uplo::Lower`.** `blas/extensions.hh` has the same guard.

## api conventions: per-item info spans

A trailing `Span<int32_t> info` receives one `int32` per batch item: `0` for success, and for
`potrf` a value `> 0` is the leading minor at which positive definiteness failed. `-1` means that the
matrix holds a NaN or an infinity: `detail::report_broken` looks at the input, because several kernels
return ordinary numbers for it. It is the
caller's USM, written in place. An empty span means "no status wanted"; a non-empty span shorter than the batch is rejected. Every
`linalg` factorisation and solve requests `info` and returns it in the result.

## api conventions: the linalg layer

- Value-returning, backend from the Queue, workspace from the arena: `batchlas::linalg`.
  Out-parameter, caller's workspace: `batchlas::`.
- Qualify every forwarding alias as `\::batchlas::`. An unqualified `inv` inside `linalg::inv`
  recurses forever. Inside `batchlas::linalg`, `detail::` means `linalg::detail`, so write
  `\::batchlas::detail::require_square`.
- `~Matrix` and `~UnifiedVector` free USM without waiting, so a wrapper that owns a local copy of `A` waits before returning.
- A batch mask on any operand is the call's mask. Results are zeroed first, so an inactive item never exposes uninitialised memory.
- `MatmulOptions` has no `beta`: `matmul` allocates `C`. Other option structs are reused, not mirrored.

### api conventions: linalg wrappers order their own launches

A wrapper that launches more than once (copy, then factor) runs its body through
`detail::on_in_order_queue` (`batchlas/util/sycl-device-queue.hh`), the mechanism the multi-launch
drivers use. On an out-of-order `Queue` the factorisation would otherwise read the copy before it is written. Guard:
`LinalgWrappers.OutOfOrder*`.

### api conventions: linalg::solve keeps its Transpose branch

`gesv` takes only `NoTrans`. `Trans` and `ConjTrans` use the hand-composed `getrf` + `getrs`.
Do not flatten the branch. An empty problem is a no-op.

### api conventions: linalg::solve_spd is a separate entry point

`solve_spd` is spelled on `posv`. It costs about half the arithmetic of `solve` but makes the SPD claim the caller's; a
non-positive-definite item gives a non-zero `info`.

## api conventions: cond generators default to CGS2

`random_with_log10_cond_metric` and `random_hermitian_with_log10_cond_metric` default `algo` to
`OrthoAlgorithm::CGS2`. Cholesky-QR squares the condition number, so float items can come out
non-finite. Householder leaves some items singular. Neither reliably hits the requested
\f$\kappa\f$.

## api conventions: generators without a dispatch overload

The `random_*_with_log10_cond_metric` generators in `blas/extra.hh` have no
`BATCHLAS_DISPATCH_ON_QUEUE`. Their `T` is non-deduced, so the macro would create an overload that
can never be selected. Call them as
`f<Backend, T>(...)`.

## api conventions: bitwise repeatability under a pinned route

Two calls with identical arguments (the same input bits, `ld`, `stride`, batch size) return the same bits when they run on the same device,
under the same route and from the same build. Pin the route, or use `BATCHLAS_SELECT=rules`: a race changes the route between calls until it
settles. Nothing is promised across devices, builds, compilers or vendor-library versions.

Tested for syev only (`SyevTest.PinnedRouteIsBitwiseRepeatable`). Floating-point atomic sums break the property in the native `spmm` scatter,
the LOBPCG projections and the column sums of `norm`.
