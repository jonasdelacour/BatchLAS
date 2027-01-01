// SPDX-License-Identifier: MIT
#pragma once

// Native batched GETRI declarations: the arm writes P straight into C, then two
// routed trsm calls; zero workspace. evidence: docs/perf/lu.md#getri-window-evidence

#include <src/util/internal-api.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/error.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace batchlas::ops::getri {

// Zero is the expected answer. Runs under BumpAllocator::measuring(): no workspace
// access, no kernel launch, no A.data_ptr() dereference -- metadata only.
template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t getri_blocked_buffer_size(Queue& ctx,
                                                            const MatrixView<Scalar, MatrixFormat::Dense>& A);

// Must be the public trsm -- a native trsm entry point called from a driver TU
// bypasses trsm's selection (src/ops/trsm). alpha comes THIRD, not last. Absent injection throws.
template <typename Scalar>
using GetriSolveTrsm = std::function<Event(
    Queue&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,
    Scalar, Side, Uplo, Transpose, Diag)>;

// Reachable without choose(), so it must re-check every clause of can_run(Blocked)
// (src/ops/getri/getri.cc) and throw. A is read-only, A == C is
// unsupported, and info is exact-zero semantics, not a tolerance. pivots keep getrf's
// format: a 1-based int64 interchange list on every backend.
template <typename Scalar>
BATCHLAS_INTERNAL_API Event getri_blocked_dispatch(Queue& ctx,
                                                   const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                   const MatrixView<Scalar, MatrixFormat::Dense>& C,
                                                   Span<int64_t> pivots,
                                                   Span<std::byte> workspace,
                                                   Span<int32_t> info,
                                                   GetriSolveTrsm<Scalar> solve_trsm = {});

// What both native drivers ask of C and the pivots, past can_run's clauses on A. Aliasing is refused
// everywhere: Blocked writes C before it reads A's triangles, and the route is a choice, not a contract.
template <typename Scalar>
void getri_check_operands(const std::string& who, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                          const MatrixView<Scalar, MatrixFormat::Dense>& C, Span<int64_t> pivots) {
    if (C.rows() != A.rows() || C.cols() != A.rows()) throw batchlas::invalid_argument(who + ": C must be square of A's order");
    if (C.batch_size() != A.batch_size()) throw batchlas::invalid_argument(who + ": A and C must agree on batch size");
    if (C.data_ptr() == A.data_ptr())
        throw batchlas::invalid_argument(who + ": in-place (C aliasing A) is not supported, as it is not by cublas<t>getriBatched");
    if (pivots.size() < static_cast<std::size_t>(A.rows()) * static_cast<std::size_t>(A.batch_size()))
        throw batchlas::invalid_argument(who + ": pivot span is shorter than n * batch");
}

// The one-launch tier: whether order n fits local memory (and the work-group), and the driver, which
// throws where it does not. No workspace. evidence: docs/perf/lu.md#getri-fused
constexpr int getri_fused_wg(int n) { return (n + 31) / 32 * 32; }
template <typename Scalar>
BATCHLAS_INTERNAL_API bool getri_fused_fits(std::int64_t n, std::size_t slm_budget, int max_wg);
template <typename Scalar>
BATCHLAS_INTERNAL_API Event getri_fused_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                 const MatrixView<Scalar, MatrixFormat::Dense>& C, Span<int64_t> pivots,
                                                 Span<int32_t> info);

}  // namespace batchlas::ops::getri
