// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Eigenpairs of Hermitian matrices from a nearby start (syev_warm).
/// @ingroup api_eigen

#include <batchlas/config.hh>
#include <cstddef>
#include <cstdint>

#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/queue-dispatch.hh>

namespace batchlas {

namespace sig {
template <typename Scalar>
using syev_warm = Event(Queue&,
                        const MatrixView<Scalar, MatrixFormat::Dense>&,
                        const MatrixView<Scalar, MatrixFormat::Dense>&,
                        Span<typename base_type<Scalar>::type>,
                        Uplo, int, Span<std::byte>, Span<int32_t>, Span<int32_t>);

template <typename Scalar>
using syev_warm_buffer_size = size_t(Queue&,
                                     const MatrixView<Scalar, MatrixFormat::Dense>&,
                                     const MatrixView<Scalar, MatrixFormat::Dense>&,
                                     Span<typename base_type<Scalar>::type>,
                                     Uplo, int);
}  // namespace sig

/// @brief All eigenpairs of Hermitian matrices, started from the eigenvectors of nearby ones.
///
/// For a sequence of slowly changing matrices, such as the steps of a self-consistent loop. Each pass
/// rotates every pair of columns of V at once towards the eigenvectors of A and restores their
/// orthogonality, with five matrix products (@ref algo_syev_warm). An item whose start is too far from
/// the answer, or that has not converged after @p max_passes, is solved by syev() instead, so the
/// result never depends on the quality of the start, only the time does. The accuracy is that of
/// syev() up to a small factor; eigenvector signs (phases) follow the start.
///
/// **Blocks**: the number of passes depends on the data.
/// @tparam B  backend
/// @tparam Scalar  float, double, std::complex<float> or std::complex<double>
/// @param[in]     ctx          queue the work is enqueued on
/// @param[in]     A            batch of \f$n \times n\f$ Hermitian matrices; only the @p uplo triangle is read
/// @param[in,out] V            in: the start, nearly orthonormal columns, such as the V of the previous
///                             call; out: orthonormal eigenvectors as columns. Must not overlap A
/// @param[out]    eigenvalues  \f$n \cdot \mathrm{batch}\f$ values, ascending per item
/// @param[in]     uplo         triangle of A that holds the matrix
/// @param[in]     max_passes   passes before syev() takes over; 0 ignores the start; -1 chooses: 0 on a
///                             CPU queue, where syev() is cheaper than two passes, 7 on a GPU
/// @param[out]    workspace    scratch of at least syev_warm_buffer_size() bytes; contents undefined on return
/// @param[out]    info         per item (empty = not requested): 0 success, otherwise syev()'s status
/// @param[out]    passes       per item (empty = not requested): passes used, 0 where syev() solved it
/// @return event of the last enqueued kernel
/// @throws batchlas::invalid_argument if the shapes disagree, V overlaps A, a span is too short,
///         a batch is heterogeneous or @p max_passes is below -1
/// @throws batchlas::workspace_error if @p workspace is too short
/// @ingroup api_eigen
template <Backend B, typename Scalar>
BATCHLAS_API Event syev_warm(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const MatrixView<Scalar, MatrixFormat::Dense>& V,
                             Span<typename base_type<Scalar>::type> eigenvalues,
                             Uplo uplo,
                             int max_passes,
                             Span<std::byte> workspace,
                             Span<int32_t> info,
                             Span<int32_t> passes);

/// @brief Workspace, in bytes, that syev_warm() needs: \f$ 5 n^2 + O(n) \f$ scalars per item plus syev()'s.
/// @param[in] ctx          queue the call will run on
/// @param[in] A            as passed to syev_warm()
/// @param[in] V            as passed to syev_warm()
/// @param[in] eigenvalues  as passed to syev_warm()
/// @param[in] uplo         triangle of A that holds the matrix
/// @param[in] max_passes   as passed to syev_warm()
/// @return workspace size in bytes
/// @throws batchlas::invalid_argument for operands syev_warm() rejects
/// @ingroup api_eigen_lowlevel
template <Backend B, typename Scalar>
BATCHLAS_API size_t syev_warm_buffer_size(Queue& ctx,
                                          const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                          const MatrixView<Scalar, MatrixFormat::Dense>& V,
                                          Span<typename base_type<Scalar>::type> eigenvalues,
                                          Uplo uplo,
                                          int max_passes);

BATCHLAS_DISPATCH_ON_QUEUE(syev_warm)
BATCHLAS_DISPATCH_ON_QUEUE(syev_warm_buffer_size)

}  // namespace batchlas
