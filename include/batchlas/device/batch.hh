// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief Batch descriptors: BatchMat and BatchVec, a batch of matrices or vectors in one
 * allocation, and `A[b]`, item b as the operand `device::mat` or `device::vec` builds.
 * @ingroup api_device_operands
 *
 * A kernel captures the descriptor and indexes it with the matrix index or the MatrixSlot:
 *
 *     const auto A = device::batch_square_mat(a, n, ld);       // host: item b at a + b * ld * n
 *     const auto P = device::batch_vec(ipiv, n);               // item b at ipiv + b * n
 *     ...
 *     const int info = Getrf::run(ex, A[s], P[s], ws, s.live); // kernel
 *
 * `A[s]` is `device::mat(a + s.b * stride, n, n, ld)`: the type and the address sum (`b * stride`
 * in 64 bits) of the hand-written spelling. A dead slot's `A[s]` points past the batch and is
 * never read (C9).
 */

#include <cassert>
#include <cstddef>
#include <type_traits>

#include <batchlas/device/core.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/operand.hh>

namespace batchlas::device {

/// @brief A batch of column-major m x n matrices in one allocation: item b at `p + b * stride`,
/// leading dimension ld.
/// @ingroup api_device_operands
///
/// Trivially copyable: capture it in the kernel by value. Make it with batch_mat, or take it
/// from an owner's `view()` (`<batchlas/device/usm_batch.hh>`).
///
/// Square items: batch_square_mat, or `square()`. Its `A[b]` is `device::mat(q, n, n, ld)`, one
/// extent for rows and columns as the hand-written square spelling has, so a routine's
/// `rows() == cols()` check folds away. A general batch's two extents are two kernel values, and
/// that check stays.
/// @tparam T the element type (const for a read-only batch)
/// @tparam Square true when every item is n x n (batch_square_mat, `square()`); then m equals n
template <class T, bool Square = false> struct BatchMat {
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* p;  ///< Item 0's first element.
    int m;  ///< The rows of every item.
    int n;  ///< The columns of every item.
    int ld;  ///< The leading dimension of every item.
    std::ptrdiff_t stride;  ///< The element distance between consecutive items.

    /// @brief Item b: `device::mat(p + b * stride, m, n, ld)` (`n, n` when Square), the product
    /// in 64 bits.
    /// @param b the item, 0 to batch - 1 (a dead slot's b is never read through)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Mat<T> operator[](int b) const { return device::mat(p + b * stride, Square ? n : m, n, ld); }
    /// @brief The slot's item: `(*this)[s.b]`.
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Mat<T> operator[](const MatrixSlot& s) const { return (*this)[s.b]; }
    /// @brief The same batch of n x n items, with one extent for rows and columns.
    /// @return the square descriptor; m must equal n (a debug build checks it)
    BATCHLAS_DEVICE_INLINE constexpr BatchMat<T, true> square() const {
        assert(m == n);
        return {p, n, n, ld, stride};
    }
    /// @brief The elements an allocation of `batch` items holds: `stride * batch`.
    /// @param batch the number of items
    constexpr std::size_t elements(int batch) const { return static_cast<std::size_t>(stride) * static_cast<std::size_t>(batch); }
    /// @brief The position of element (i, j) of item b in the allocation: `b * stride + j * ld + i`.
    /// @param i the row
    /// @param j the column
    /// @param b the item
    constexpr std::size_t index(int i, int j, int b) const {
        return static_cast<std::size_t>(b * stride + std::ptrdiff_t(j) * ld + i);
    }
    /// @brief The same batch, read-only.
    template <class U = T>
        requires(std::is_same_v<U, T> && !std::is_const_v<U>)
    BATCHLAS_DEVICE_INLINE constexpr operator BatchMat<const U, Square>() const { return {p, m, n, ld, stride}; }
};

/// @brief A batch of vectors in one allocation: item b is n elements at `p + b * stride`,
/// stride inc.
/// @ingroup api_device_operands
///
/// Inc is the item's stride type, as Vec's: Unit (`batch_vec(p, n[, stride])`, items are
/// `device::vec(q, n)`) or Dyn (`batch_vec(p, n, stride, inc)`, items are `device::vec(q, n, inc)`).
/// @tparam T the element type (const for a read-only batch)
/// @tparam Inc Unit or Dyn
// inc is an int even for Unit: no empty member in a type kernels capture (written for DPC++'s
// kernel-argument handling, not measured).
template <class T, class Inc = Unit> struct BatchVec {
    static_assert(std::is_same_v<Inc, Unit> || std::is_same_v<Inc, Dyn>, "BatchVec: Inc is Unit or Dyn");
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* p;  ///< Item 0's first element.
    int n;  ///< The elements of every item.
    std::ptrdiff_t stride;  ///< The element distance between consecutive items.
    int inc = 1;  ///< The stride within an item (1 when Inc is Unit).

    /// @brief Item b: `device::vec(p + b * stride, n)` (Unit) or `device::vec(p + b * stride, n,
    /// inc)` (Dyn), the product in 64 bits.
    /// @param b the item, 0 to batch - 1 (a dead slot's b is never read through)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Inc> operator[](int b) const {
        if constexpr (std::is_same_v<Inc, Unit>) return device::vec(p + b * stride, n);
        else return device::vec(p + b * stride, n, inc);
    }
    /// @brief The slot's item: `(*this)[s.b]`.
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Inc> operator[](const MatrixSlot& s) const { return (*this)[s.b]; }
    /// @brief The elements an allocation of `batch` items holds: `stride * batch`.
    /// @param batch the number of items
    constexpr std::size_t elements(int batch) const { return static_cast<std::size_t>(stride) * static_cast<std::size_t>(batch); }
    /// @brief The position of element i of item b in the allocation: `b * stride + i * inc`.
    /// @param i the element
    /// @param b the item
    constexpr std::size_t index(int i, int b) const { return static_cast<std::size_t>(b * stride + std::ptrdiff_t(i) * inc); }
    /// @brief The same batch, read-only.
    template <class U = T>
        requires(std::is_same_v<U, T> && !std::is_const_v<U>)
    BATCHLAS_DEVICE_INLINE constexpr operator BatchVec<const U, Inc>() const { return {p, n, stride, inc}; }
};

/// @brief m x n matrices at p, leading dimension ld, packed one after another (stride `ld * n`).
/// @ingroup api_device_operands
///
/// Square items: use batch_square_mat. Its routine sees one n for rows and columns, as the
/// hand-written `mat(q, n, n, ld)` does; here m and n are two run-time values.
/// @param p item 0's first element
/// @param m the rows
/// @param n the columns
/// @param ld the leading dimension, at least m
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchMat<T> batch_mat(T* p, int m, int n, int ld) {
    return {p, m, n, ld, std::ptrdiff_t(ld) * n};
}
/// @brief n x n matrices at p, leading dimension ld, packed one after another (stride `ld * n`).
/// @ingroup api_device_operands
///
/// `A[b]` is `device::mat(p + b * stride, n, n, ld)`: one extent for rows and columns.
/// @param p item 0's first element
/// @param n the order
/// @param ld the leading dimension, at least n
/// @return the square descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchMat<T, true> batch_square_mat(T* p, int n, int ld) {
    return {p, n, n, ld, std::ptrdiff_t(ld) * n};
}
/// @brief n x n matrices at p, leading dimension ld, stride elements apart.
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the order
/// @param ld the leading dimension, at least n
/// @param stride the element distance between items
/// @return the square descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchMat<T, true> batch_square_mat(T* p, int n, int ld, std::ptrdiff_t stride) {
    return {p, n, n, ld, stride};
}
/// @brief m x n matrices at p, leading dimension ld, stride elements apart.
/// @ingroup api_device_operands
///
/// Square items: use batch_square_mat (see the four-argument batch_mat).
/// @param p item 0's first element
/// @param m the rows
/// @param n the columns
/// @param ld the leading dimension, at least m
/// @param stride the element distance between items
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchMat<T> batch_mat(T* p, int m, int n, int ld, std::ptrdiff_t stride) {
    return {p, m, n, ld, stride};
}
/// @brief Contiguous vectors of n elements at p, packed one after another (stride n).
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the elements of an item
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T> batch_vec(T* p, int n) { return {p, n, std::ptrdiff_t(n)}; }
/// @brief Contiguous vectors of n elements at p, stride elements apart.
/// @ingroup api_device_operands
///
/// The third argument is the distance between items, not `device::vec`'s inc.
/// @param p item 0's first element
/// @param n the elements of an item
/// @param stride the element distance between items
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T> batch_vec(T* p, int n, std::ptrdiff_t stride) { return {p, n, stride}; }
/// @brief Vectors of n elements at p, stride elements apart, inc apart within an item.
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the elements of an item
/// @param stride the element distance between items
/// @param inc the element distance within an item
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T, Dyn> batch_vec(T* p, int n, std::ptrdiff_t stride, int inc) {
    return {p, n, stride, inc};
}

}  // namespace batchlas::device
