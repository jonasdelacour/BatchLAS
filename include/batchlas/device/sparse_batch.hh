// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief BatchCsr: a batch of CSR matrices in one set of arrays, and `A[b]`, item b as the
 * CsrItem the sparse routines take.
 * @ingroup api_device_sparse
 *
 * Neither umbrella header nor `<batchlas/device/batch.hh>` includes this one: sparse stays
 * opt-in, as `<batchlas/device/sparse.hh>` is.
 */

#include <cstdint>
#include <type_traits>

#include <batchlas/device/core.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/sparse.hh>

namespace batchlas::device {

/// @brief A batch of m x n CSR matrices: item b's values and column indices start at
/// `b * nz_stride`, its item-local row offsets at `b * ro_stride`.
/// @ingroup api_device_sparse
///
/// Trivially copyable: capture it in the kernel by value. `A[b]` is the CsrItem built by hand
/// as `CsrItem<T>{val, col, ro, int64(b) * nz_stride, int64(b) * ro_stride, m, n}`.
/// @tparam T the element type (const for a read-only batch)
template <class T> struct BatchCsr {
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* val;  ///< The batch's values.
    const int* col;  ///< The batch's column indices.
    const int* ro;  ///< The batch's row offsets, m + 1 per item, each relative to its item.
    std::int64_t nz_stride;  ///< The element distance between items' values (and indices).
    std::int64_t ro_stride;  ///< The element distance between items' row offsets.
    int m;  ///< The rows of every item.
    int n;  ///< The columns of every item.

    /// @brief Item b as a CsrItem, its offsets formed in 64 bits.
    /// @param b the item, 0 to batch - 1 (a dead slot's b is never read through)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE CsrItem<T> operator[](int b) const {
        return {val, col, ro, std::int64_t(b) * nz_stride, std::int64_t(b) * ro_stride, m, n};
    }
    /// @brief The slot's item: `(*this)[s.b]`.
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE CsrItem<T> operator[](const MatrixSlot& s) const { return (*this)[s.b]; }
    /// @brief The same batch, read-only values.
    template <class U = T>
        requires(std::is_same_v<U, T> && !std::is_const_v<U>)
    BATCHLAS_DEVICE_INLINE constexpr operator BatchCsr<const U>() const { return {val, col, ro, nz_stride, ro_stride, m, n}; }
};

/// @brief A batch of m x n CSR matrices whose items lie nz_stride (values, indices) and ro_stride
/// (row offsets) elements apart.
/// @ingroup api_device_sparse
///
/// `batch_csr<const T>(...)` makes a read-only batch from non-const values.
/// @param val item 0's values
/// @param col item 0's column indices
/// @param ro item 0's row offsets
/// @param nz_stride the element distance between items' values and indices
/// @param ro_stride the element distance between items' row offsets, at least m + 1
/// @param m the rows
/// @param n the columns
/// @return the descriptor
template <class T>
BATCHLAS_DEVICE_INLINE constexpr BatchCsr<T> batch_csr(T* val, const int* col, const int* ro, std::int64_t nz_stride, std::int64_t ro_stride,
                                                       int m, int n) {
    return {val, col, ro, nz_stride, ro_stride, m, n};
}

}  // namespace batchlas::device
