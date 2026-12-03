// SPDX-License-Identifier: MIT
// Native batched POSV, the fused register-resident tier for order n <= 32, nrhs <= 4: the
// dispatch. The kernel and its design notes are posv_tiny_kernel.hh; its <T, N, NR> rows are
// compiled by the generated shards (BATCHLAS_POSV_TINY_SHARDS), so they build in parallel.

#include <src/ops/posv/kernels/posv_tiny.hh>
#include <src/kernels/common/info_target.hh>
#include <src/kernels/common/launch.hh>
#include <src/kernels/common/tiny_device.hh>

#include <src/queue.hh>
#include <src/util/resident_capacity.hh>
#include <src/util/batch_mask.hh>

#include <batchlas/error.hh>
#include <batchlas/util/mempool.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>

namespace batchlas::ops::posv {

namespace {

// The RHS ladder is {1, 2, 4}; every RHS loop stops at nrhs, see gesv_tiny.cc.
constexpr int tiny_rhs_bucket(int nrhs) {
    if (nrhs < 1) return 0;
    if (nrhs <= 2) return nrhs;
    if (nrhs <= kPosvTinyMaxRhs) return kPosvTinyMaxRhs;
    return 0;
}

}  // namespace

template <typename Scalar>
int posv_tiny_max_n() {
    return tiny_cap<Scalar>();
}

template <typename Scalar>
std::size_t posv_tiny_buffer_size(Queue& ctx,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    static_cast<void>(B);
    const int batch = static_cast<int>(A.batch_size());
    if (batch < 1) return 0;
    return detail::info_scratch_bytes(ctx, batch);
}

// Every can_run gate is re-applied here; direct callers reach this without the selector.
template <typename T>
Event posv_tiny_dispatch(Queue& ctx,
                         const MatrixView<T, MatrixFormat::Dense>& A,
                         const MatrixView<T, MatrixFormat::Dense>& B,
                         Uplo uplo,
                         Span<std::byte> workspace,
                         Span<int32_t> info_out) {
    const int n = static_cast<int>(A.rows());
    const int nrhs = static_cast<int>(B.cols());
    const int batch = static_cast<int>(A.batch_size());

    if (nrhs < 1) {
        throw batchlas::invalid_argument("posv_tiny: degenerate extents");
    }
    if (B.rows() != A.rows()) {
        throw batchlas::invalid_argument("posv_tiny: B must have A.rows() rows");
    }
    if (B.batch_size() != A.batch_size()) {
        throw batchlas::invalid_argument("posv_tiny: A and B must share a batch size");
    }
    native::require_launchable(ctx, "posv_tiny", A, {.square = true, .min_wg = resident::kTinyWgSize}, B);
    const int bucket = tiny_native::tiny_bucket_ge(n);
    if (bucket < 1 || bucket > tiny_cap<T>()) {
        throw batchlas::unsupported(
            "posv_tiny: order " + std::to_string(n) +
            " is above this type's register-resident ceiling of " +
            std::to_string(tiny_cap<T>()));
    }
    const int rbucket = tiny_rhs_bucket(nrhs);
    if (rbucket < 1) {
        throw batchlas::unsupported(
            "posv_tiny: nrhs " + std::to_string(nrhs) + " is above the tier's " +
            std::to_string(kPosvTinyMaxRhs));
    }

    BumpAllocator pool(workspace);
    Span<int32_t> info = detail::info_target(ctx, pool, info_out, static_cast<std::size_t>(batch));

    const bool upper = (uplo == Uplo::Upper);
    const std::uint8_t* const mask = detail::mask_ptr(detail::call_mask("posv", A, B));

#define BATCHLAS_POSV_TINY_ARM(NN, RR)                                                 \
    if constexpr (tiny_cap<T>() >= (NN)) {                                             \
        return mask ? posv_tiny_launch<T, NN, RR, true>(ctx, A.data_ptr(), A.ld(),        \
                          A.stride(), B.data_ptr(), B.ld(), B.stride(), upper, n, nrhs, \
                          batch, info.data(), mask)                                     \
                    : posv_tiny_launch<T, NN, RR, false>(ctx, A.data_ptr(), A.ld(),     \
                          A.stride(), B.data_ptr(), B.ld(), B.stride(), upper, n, nrhs, \
                          batch, info.data(), nullptr);                                 \
    }

    if (rbucket == 1) {
        switch (bucket) {
            case 8:  BATCHLAS_POSV_TINY_ARM(8, 1)  break;
            case 16: BATCHLAS_POSV_TINY_ARM(16, 1) break;
            case 32: BATCHLAS_POSV_TINY_ARM(32, 1) break;
            default: break;
        }
    } else if (rbucket == 2) {
        switch (bucket) {
            case 8:  BATCHLAS_POSV_TINY_ARM(8, 2)  break;
            case 16: BATCHLAS_POSV_TINY_ARM(16, 2) break;
            case 32: BATCHLAS_POSV_TINY_ARM(32, 2) break;
            default: break;
        }
    } else {
        switch (bucket) {
            case 8:  BATCHLAS_POSV_TINY_ARM(8, kPosvTinyMaxRhs)  break;
            case 16: BATCHLAS_POSV_TINY_ARM(16, kPosvTinyMaxRhs) break;
            case 32: BATCHLAS_POSV_TINY_ARM(32, kPosvTinyMaxRhs) break;
            default: break;
        }
    }
#undef BATCHLAS_POSV_TINY_ARM

    throw batchlas::unsupported(
        "posv_tiny: no instantiation for order " + std::to_string(n) +
        " with nrhs " + std::to_string(nrhs));
}

// Per scalar type only; the <T, N, NR> rows the switch above names come from the shards.
#define BATCHLAS_POSV_TINY_INSTANTIATE(T)                                                   \
    template int posv_tiny_max_n<T>();                                                      \
    template std::size_t posv_tiny_buffer_size<T>(                                          \
        Queue&, const MatrixView<T, MatrixFormat::Dense>&,                                  \
        const MatrixView<T, MatrixFormat::Dense>&);                                         \
    template Event posv_tiny_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&, \
                                         const MatrixView<T, MatrixFormat::Dense>&, Uplo,   \
                                         Span<std::byte>, Span<int32_t>);

BATCHLAS_POSV_TINY_INSTANTIATE(float)
BATCHLAS_POSV_TINY_INSTANTIATE(double)
BATCHLAS_POSV_TINY_INSTANTIATE(std::complex<float>)
BATCHLAS_POSV_TINY_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_POSV_TINY_INSTANTIATE

}  // namespace batchlas::ops::posv
