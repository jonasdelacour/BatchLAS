// SPDX-License-Identifier: MIT
#pragma once

// Native batched POTRF, declarations only (no <sycl/sycl.hpp>). EVERY *_dispatch re-checks its
// limits, and can_run() in src/ops/potrf/potrf.cc must agree exactly. evidence: docs/perf/potrf.md

#include <src/util/internal-api.hh>
#include <src/util/resident_capacity.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace batchlas::ops::potrf {

// TINY tier (potrf_tiny.cc): it owns NO local memory, so the ceiling takes no budget argument
// and is a flat compile-time constant; 0 = absent. evidence: docs/perf/potrf.md#potrf-the-tiny-tier
template <typename Scalar>
BATCHLAS_INTERNAL_API int potrf_tiny_max_n();

// NOT zero: an empty or SHORT caller `info` span means "not requested" and draws scratch.
template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t potrf_tiny_buffer_size(
    Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

template <typename Scalar>
BATCHLAS_INTERNAL_API unsigned potrf_tiny_debug_launch(Queue& ctx, int n);  // G | S<<16

template <typename Scalar>
BATCHLAS_INTERNAL_API Event potrf_tiny_dispatch(Queue& ctx,
                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                Uplo uplo,
                                                Span<std::byte> workspace,
                                                Span<int32_t> info);

// Per-type CTA capacity for a budget in BYTES: the budget is a device property, and a
// hardcoded ceiling makes can_run promise an unlaunchable choice. `min_blocks_per_sm`
// scales it to the ADVERTISED capacity; 1 asks the residency question, which has a different
// answer. evidence: docs/perf/potrf.md#potrf-the-occupancy-rule
template <typename Scalar>
BATCHLAS_INTERNAL_API int potrf_cta_max_n_for_slm(
    std::size_t slm_budget_bytes,
    int min_blocks_per_sm = resident::kMinBlocksPerSm);

template <typename Scalar>
BATCHLAS_INTERNAL_API int potrf_cta_max_n();

// LPANEL tier (potrf_lpanel.cc): ONE \f$n \times NB\f$ panel in local memory instead of the whole
// matrix. TWO caps, hence the second argument -- the local-memory slice AND
// MAX_WORK_GROUP_SIZE, because the body needs one work-item per row. nb_hint 0 means the
// type's default NB; a value this build does not instantiate answers 0 here and throws at
// dispatch. evidence: docs/perf/potrf.md#the-lpanel-tier
template <typename Scalar>
BATCHLAS_INTERNAL_API int potrf_lpanel_max_n_for_slm(
    std::size_t slm_budget_bytes,
    int max_wg_size,
    int min_blocks_per_sm = resident::kMinBlocksPerSm,
    int nb_hint = 0);

template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t potrf_lpanel_buffer_size(   // short info span draws scratch
    Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

template <typename Scalar>
BATCHLAS_INTERNAL_API unsigned potrf_lpanel_debug_launch(   // NB<<16 | L<<4 | G, 0 if unfit
    Queue& ctx, int n, int batch,
    int min_blocks_per_sm = resident::kMinBlocksPerSm,
    int nb_hint = 0);

template <typename Scalar>
BATCHLAS_INTERNAL_API Event potrf_lpanel_dispatch(
    Queue& ctx,
    const MatrixView<Scalar, MatrixFormat::Dense>& A,
    Uplo uplo,   // LOWER ONLY: the left-looking update reads the already-factored triangle
    Span<std::byte> workspace,
    Span<int32_t> info,   // LAPACK's: 1-based, GLOBAL to this view, first failure wins
    int min_blocks_per_sm = resident::kMinBlocksPerSm,
    int nb_hint = 0);

// Replay the layout through BumpAllocator::measuring(): a hand-summed exact figure fails it.
template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t potrf_cta_buffer_size(Queue& ctx,
                                                        const MatrixView<Scalar, MatrixFormat::Dense>& A);

template <typename Scalar>
BATCHLAS_INTERNAL_API unsigned potrf_cta_debug_launch(
    Queue& ctx, int n, int batch,
    int min_blocks_per_sm = resident::kMinBlocksPerSm);  // G | L<<16, 0 if unfit

template <typename Scalar>
BATCHLAS_INTERNAL_API Event potrf_cta_dispatch(Queue& ctx,
                                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                               Uplo uplo,
                                               Span<std::byte> workspace,
                                               Span<int32_t> info,
                                               int min_blocks_per_sm = resident::kMinBlocksPerSm);

// TILED tier (potrf_tiled.cc): LOWER ONLY, any order. `fits` holds the launch's work-group, local
// memory and int-range terms, for can_run and the launcher alike.
template <typename Scalar>
BATCHLAS_INTERNAL_API bool potrf_tiled_fits(std::size_t slm_budget_bytes, int max_wg_size, int n, int batch);

template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t potrf_tiled_buffer_size(   // short info span draws scratch
    Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

template <typename Scalar>
BATCHLAS_INTERNAL_API Event potrf_tiled_dispatch(Queue& ctx,
                                                 const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                 Uplo uplo,
                                                 Span<std::byte> workspace,
                                                 Span<int32_t> info);

// Trailing-update GEMM, REQUIRED (empty throws): pass the public gemm.
template <typename Scalar>
using PotrfTrailingGemm = std::function<Event(
    Queue&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,
    Scalar, Scalar, Transpose, Transpose, ComputePrecision)>;

// The panel solve, REQUIRED (empty throws): pass the public trsm. ALPHA IS IN POSITION 4.
template <typename Scalar>
using PotrfPanelSolve = std::function<Event(
    Queue&,
    const MatrixView<Scalar, MatrixFormat::Dense>&,   // A: the ib x ib factored L11
    const MatrixView<Scalar, MatrixFormat::Dense>&,   // B: the m2 x ib panel, in place
    Scalar,                                           // alpha
    Side, Uplo, Transpose, Diag)>;

template <typename Scalar>
BATCHLAS_INTERNAL_API std::size_t potrf_blocked_buffer_size(Queue& ctx,
                                                            const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                            Uplo uplo);

template <typename Scalar>
BATCHLAS_INTERNAL_API unsigned potrf_blocked_debug_params(Queue& ctx, int n);  // nb | W<<16

// Either triangle (Upper is the transposed block-row schedule). `info` is LAPACK's (1-based, GLOBAL, first failure wins) while the leaf
// writes a sub-view-LOCAL index, so the driver translates and merges.
template <typename Scalar>
BATCHLAS_INTERNAL_API Event potrf_blocked_dispatch(Queue& ctx,
                                                   const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                   Uplo uplo,
                                                   Span<std::byte> workspace,
                                                   Span<int32_t> info,
                                                   PotrfTrailingGemm<Scalar> trailing_gemm,
                                                   PotrfPanelSolve<Scalar> panel_solve);

}  // namespace batchlas::ops::potrf
