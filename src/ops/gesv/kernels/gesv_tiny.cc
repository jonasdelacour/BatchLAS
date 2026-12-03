// SPDX-License-Identifier: MIT
// Native batched GESV, the fused register-resident tier for order n <= 32, nrhs <= 4: the
// dispatch. The kernel and its invariants are gesv_tiny_kernel.hh; its <T, N, NR> rows are
// compiled by the generated shards (BATCHLAS_GESV_TINY_SHARDS), so they build in parallel.

#include <src/ops/gesv/kernels/gesv_tiny.hh>
#include <src/kernels/common/info_target.hh>
#include <src/kernels/common/launch.hh>
#include <src/kernels/common/tiny_device.hh>

#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/resident_capacity.hh>

#include <batchlas/error.hh>
#include <batchlas/util/mempool.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>

namespace batchlas::ops::gesv {

namespace {

// The RHS ladder is {1, 2, 4}: nrhs 3 runs in NR = 4 with one zero column. Every RHS loop
// stops at nrhs (kernel-uniform): a zero pad column sends each divide down its slow path.
// evidence: docs/perf/lu.md#the-rhs-pad-column-cost. 0 means "above the tier".
constexpr int tiny_rhs_bucket(int nrhs) {
    if (nrhs < 1) return 0;
    if (nrhs <= 2) return nrhs;
    if (nrhs <= kGesvTinyMaxRhs) return kGesvTinyMaxRhs;
    return 0;
}

}  // namespace

template <typename Scalar>
int gesv_tiny_max_n() {
    return tiny_cap<Scalar>();
}

template <typename Scalar>
std::size_t gesv_tiny_buffer_size(Queue& ctx,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    static_cast<void>(B);
    const int batch = static_cast<int>(A.batch_size());
    if (batch < 1) return 0;
    return detail::info_scratch_bytes(ctx, batch);
}

// Every can_run gate is re-applied here, because direct callers reach this without the
// selector. There is no batched vendor gesv, so a refused shape must take another native
// family (src/ops/gesv/choice.hh).
template <typename T>
Event gesv_tiny_dispatch(Queue& ctx,
                         const MatrixView<T, MatrixFormat::Dense>& A,
                         const MatrixView<T, MatrixFormat::Dense>& B,
                         Span<int64_t> pivots,
                         Span<std::byte> workspace,
                         Span<int32_t> info_out) {
    const int n = static_cast<int>(A.cols());
    const int nrhs = static_cast<int>(B.cols());
    const int batch = static_cast<int>(A.batch_size());

    if (nrhs < 1) {
        throw batchlas::invalid_argument("gesv_tiny: degenerate extents");
    }
    if (B.rows() != A.rows()) {
        throw batchlas::invalid_argument("gesv_tiny: B must have A.rows() rows");
    }
    if (B.batch_size() != A.batch_size()) {
        throw batchlas::invalid_argument("gesv_tiny: A and B must share a batch size");
    }
    // Homogeneous is not merely a limit: the unrolled body's `if (j >= n) continue` skips a
    // collective, which is legal only because n is kernel-uniform.
    native::require_launchable(ctx, "gesv_tiny", A, {.square = true, .min_wg = resident::kTinyWgSize}, B);
    if (pivots.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(batch)) {
        throw batchlas::invalid_argument("gesv_tiny: pivot span is shorter than n * batch");
    }

    const int bucket = tiny_native::tiny_bucket_ge(n);
    if (bucket < 1 || bucket > tiny_cap<T>()) {
        throw batchlas::unsupported(
            "gesv_tiny: order " + std::to_string(n) +
            " is above this type's register-resident ceiling of " +
            std::to_string(tiny_cap<T>()));
    }
    const int rbucket = tiny_rhs_bucket(nrhs);
    if (rbucket < 1) {
        throw batchlas::unsupported(
            "gesv_tiny: nrhs " + std::to_string(nrhs) + " is above the tier's " +
            std::to_string(kGesvTinyMaxRhs));
    }

    BumpAllocator pool(workspace);
    Span<int32_t> info = detail::info_target(ctx, pool, info_out, static_cast<std::size_t>(batch));

    auto piv_i32 = pivots.as_span<int>();
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(batchlas::detail::call_mask("gesv_tiny", A, B));

    // A nested switch rather than a table: every <T, N, NR> row it names is instantiated by a
    // shard, so a row no shard lists is a link error, not a silent fallback.
#define BATCHLAS_GESV_TINY_ARM(NN, RR)                                                 \
    if constexpr (tiny_cap<T>() >= (NN)) {                                             \
        return gesv_tiny_launch<T, NN, RR>(ctx, A.data_ptr(), A.ld(), A.stride(),       \
                                           B.data_ptr(), B.ld(), B.stride(), n, nrhs,   \
                                           batch, piv_i32.data(), info.data(), mask);   \
    }

    if (rbucket == 1) {
        switch (bucket) {
            case 8:  BATCHLAS_GESV_TINY_ARM(8, 1)  break;
            case 16: BATCHLAS_GESV_TINY_ARM(16, 1) break;
            case 32: BATCHLAS_GESV_TINY_ARM(32, 1) break;
            default: break;
        }
    } else if (rbucket == 2) {
        switch (bucket) {
            case 8:  BATCHLAS_GESV_TINY_ARM(8, 2)  break;
            case 16: BATCHLAS_GESV_TINY_ARM(16, 2) break;
            case 32: BATCHLAS_GESV_TINY_ARM(32, 2) break;
            default: break;
        }
    } else {
        switch (bucket) {
            case 8:  BATCHLAS_GESV_TINY_ARM(8, kGesvTinyMaxRhs)  break;
            case 16: BATCHLAS_GESV_TINY_ARM(16, kGesvTinyMaxRhs) break;
            case 32: BATCHLAS_GESV_TINY_ARM(32, kGesvTinyMaxRhs) break;
            default: break;
        }
    }
#undef BATCHLAS_GESV_TINY_ARM

    // Unreachable: thrown rather than falling through to a partial solve.
    throw batchlas::unsupported(
        "gesv_tiny: no instantiation for order " + std::to_string(n) +
        " with nrhs " + std::to_string(nrhs));
}

// Per scalar type only; the <T, N, NR> rows the switch above names come from the shards.
#define BATCHLAS_GESV_TINY_INSTANTIATE(T)                                                   \
    template int gesv_tiny_max_n<T>();                                                      \
    template std::size_t gesv_tiny_buffer_size<T>(                                          \
        Queue&, const MatrixView<T, MatrixFormat::Dense>&,                                  \
        const MatrixView<T, MatrixFormat::Dense>&);                                         \
    template Event gesv_tiny_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&, \
                                         const MatrixView<T, MatrixFormat::Dense>&,         \
                                         Span<int64_t>, Span<std::byte>, Span<int32_t>);

BATCHLAS_GESV_TINY_INSTANTIATE(float)
BATCHLAS_GESV_TINY_INSTANTIATE(double)
BATCHLAS_GESV_TINY_INSTANTIATE(std::complex<float>)
BATCHLAS_GESV_TINY_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_GESV_TINY_INSTANTIATE

}  // namespace batchlas::ops::gesv
