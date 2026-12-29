// SPDX-License-Identifier: MIT
#pragma once
#include <batchlas/blas/extra.hh>

namespace batchlas::detail {

// norm() but for Spectral, in its own object so that residual checks do not link syev into every test.
template <typename Scalar, MatrixFormat MF>
Event lange_norm(Queue& ctx, const MatrixView<Scalar, MF>& A, NormType norm_type, Span<float_t<Scalar>> norms);

}  // namespace batchlas::detail
