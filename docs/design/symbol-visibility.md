# Symbol visibility {#design_symbol_visibility}

> **Status:** current

`BATCHLAS_API` is generated into `<build>/include/batchlas/export.hh` by `generate_export_header()`. Where its placement looks arbitrary, it is
required.

## symbol visibility: build modes

- Hidden visibility applies only when `BATCHLAS_MONOLITHIC_LIBRARY=ON` and `BATCHLAS_HIDDEN_VISIBILITY=ON` (default `ON` in a monolithic tree without
  tests). The split build keeps default visibility: weak data objects defined in every component library merge only that way.
- A missing annotation is invisible in the split build and in any tree that builds tests. It breaks a consumer's link, and no CI job links a
  hidden-visibility install.

## symbol visibility: enums used as template arguments

GCC and Clang give an instantiation the minimum visibility of its template and its arguments.
`Backend` and `MatrixFormat` are template parameters across the public surface. An unannotated
enum hides those instantiations (`gemm<Backend::CUDA, float>` becomes a local `t` symbol), and
`BATCHLAS_API` on the function does nothing; the consumer sees an undefined reference at link time
with no compiler diagnostic. Annotate every enum in `include/batchlas/blas/enums.hh` that becomes a
template argument.

## symbol visibility: BinaryOp is a template-argument enum too

`batchlas::linalg::BinaryOp` (`include/batchlas/blas/linalg-ops.hh`) is annotated for the same reason.
Without it, all four `elementwise_into<float, BinaryOp::*>` specialisations stay hidden.

## symbol visibility: the export attribute on the Matrix class template

`BATCHLAS_API` is on the class templates `Matrix`, `MatrixView` and `VectorView`
(`include/batchlas/blas/matrix.hh`), not on the explicit instantiations in `src/matrix.cc`: most of those instantiate member templates, which a
whole-class instantiation does not reach.

Do not put the attribute on an explicit instantiation. g++ 13 rejects
`template class __attribute__((visibility("default"))) F<double,1>;`; clang accepts it.

## symbol visibility: exception typeinfo must be exported

Every class in `include/batchlas/error.hh` carries `BATCHLAS_API`, including `detail::exception_bridge`,
and so does `NoRouteError` (`include/batchlas/no_route.hh`).
None has an out-of-line member, so vtables and typeinfo have vague linkage. Catch-by-type works only
because every copy has default visibility and the linker merges them. Under `-fvisibility=hidden` a
consumer's `catch (const batchlas::error&)` stops matching a throw from the library, and the exception
calls `std::terminate`. A throw/catch test cannot check this on x86-64, where libstdc++ falls back to `strcmp`; only reading the annotations
discriminates.

## symbol visibility: WorkspaceLease is exported at class level

`WorkspaceLease` is annotated on the class, not its members, because inline public members call the
private `release_(bool)`. Without the class annotation a consumer gets an unresolved reference to it.

## symbol visibility: Event carries per-member exports

`Event` is `struct [[nodiscard]] Event` (`include/batchlas/util/sycl-device-queue.hh`), with
`BATCHLAS_API` on each out-of-line member.
g++ 13 rejects a class-key with both a C++11 and a GNU attribute, in either order (`-std=c++20`), so the
class-level form does not compile there. Clang accepts both. `Event` has no virtual member, so
per-member annotation is equivalent.

`[[nodiscard]]` is on the type. Dropping an `Event` is harmless on the default in-order `Queue` but a silent race on an out-of-order one. In-tree
discards are written `(void)`.

## symbol visibility: exported inline Queue members

`Queue::attach_to_current_thread()` and `Queue::native_handle()` carry `BATCHLAS_API` on the member, even
though the class is annotated. Both are `[[gnu::used]] inline` in `src/queue.hh`
(`BATCHLAS_QUEUE_EXPORTED_INLINE`, plain `inline` in the device pass), as are the `sycl_queue`,
`sycl_event` and `event_from_sycl` helpers there. `used` keeps the symbol but does not set visibility, and
`-fvisibility-inlines-hidden` hides inline members whatever the class says.
