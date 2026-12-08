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
 * `A[s]` is `device::mat(a + s.b * stride, n, n, ld)` and `P[s]` is `device::vec(ipiv + s.b * n, n)`:
 * the types and address sums of the hand-written spelling (a 64-bit `b * stride` for matrices, an
 * int product for contiguous vectors). A dead slot's `A[s]` points past the batch and is never
 * read (C9).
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
/// Trivially copyable: capture it in the kernel by value. Make it with batch_mat or
/// batch_square_mat over the batch's device pointer.
///
/// Square items: batch_square_mat, or `square()`. Its `A[b]` is `device::mat(q, n, n, ld)`, one
/// extent for rows and columns as the hand-written square spelling has, so a routine's
/// `rows() == cols()` check folds away. A general batch's two extents are two kernel values, and
/// that check stays.
///
/// A right-hand side's item: `A.rhs(X, s)` has A's rows, so a solve's `B.rows() == A.rows()`
/// check folds away too; `X[s]` carries X's own row count.
///
/// Member order is part of the cost: DPC++ passes a captured descriptor as one by-value kernel
/// argument, and n and ld in one aligned 8-byte slot load as a pair, as two captured ints do.
/// Remainder (DPC++, sm_89): a hand-written `parallel_for` capturing the descriptor rather than
/// scalars gives potrf Reg<8> 3 more SASS instructions, as any captured struct does; a kernel
/// that captures the pointer and extents and builds `device::mat` itself has none.
/// @tparam T the element type (const for a read-only batch)
/// @tparam Square true when every item is n x n (batch_square_mat, `square()`); then m equals n
template <class T, bool Square = false> struct BatchMat {
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* p;  ///< Item 0's first element.
    int n;  ///< The columns of every item.
    int ld;  ///< The leading dimension of every item.
    int m;  ///< The rows of every item.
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
    /// @brief Item b of X as the right-hand side of item b: `device::mat(X.p + b * X.stride, rows,
    /// X.n, X.ld)` with this batch's rows (n when Square), as the hand-written
    /// `mat(x + b * sb, n, nrhs, ldb)`.
    /// @param X the right-hand sides, whose rows equal this batch's
    /// @param b the item
    /// @return X's item with this batch's row count
    template <class U, bool S> BATCHLAS_DEVICE_INLINE Mat<U> rhs(const BatchMat<U, S>& X, int b) const {
        return device::mat(X.p + b * X.stride, Square ? n : m, X.n, X.ld);
    }
    /// @brief The slot's right-hand side: `rhs(X, s.b)`.
    /// @param X the right-hand sides, whose rows equal this batch's
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return X's item with this batch's row count
    template <class U, bool S> BATCHLAS_DEVICE_INLINE Mat<U> rhs(const BatchMat<U, S>& X, const MatrixSlot& s) const { return rhs(X, s.b); }
    /// @brief The same batch of n x n items, with one extent for rows and columns.
    /// @return the square descriptor; m must equal n (a debug build checks it)
    BATCHLAS_DEVICE_INLINE constexpr BatchMat<T, true> square() const {
        assert(m == n);
        return {p, n, ld, n, stride};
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
    BATCHLAS_DEVICE_INLINE constexpr operator BatchMat<const U, Square>() const { return {p, n, ld, m, stride}; }
};

/// @brief A batch of vectors in one allocation: item b is n elements at `p + b * stride`,
/// stride inc.
/// @ingroup api_device_operands
///
/// Inc is the item's stride type, as Vec's: Unit (`batch_vec(p, n[, stride])`, items are
/// `device::vec(q, n)`, no inc member) or Dyn (`batch_vec(p, n, stride, inc)`, items are
/// `device::vec(q, n, inc)`). This primary template is the Dyn form.
/// @tparam T the element type (const for a read-only batch)
/// @tparam Inc Unit or Dyn
template <class T, class Inc = Unit> struct BatchVec {
    static_assert(std::is_same_v<Inc, Dyn>, "BatchVec: Inc is Unit or Dyn");
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* p;  ///< Item 0's first element.
    int n;  ///< The elements of every item.
    int inc;  ///< The element distance within an item.
    std::ptrdiff_t stride;  ///< The element distance between consecutive items.

    /// @brief Item b: `device::vec(p + b * stride, n, inc)`, the product in 64 bits.
    /// @param b the item, 0 to batch - 1 (a dead slot's b is never read through)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Dyn> operator[](int b) const { return device::vec(p + b * stride, n, inc); }
    /// @brief The slot's item: `(*this)[s.b]`.
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Dyn> operator[](const MatrixSlot& s) const { return (*this)[s.b]; }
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
    BATCHLAS_DEVICE_INLINE constexpr operator BatchVec<const U, Dyn>() const { return {p, n, inc, stride}; }
};

/// @brief A batch of contiguous vectors (Inc = Unit): item b is n elements at `p + b * stride`.
/// @ingroup api_device_operands
///
/// Pointer, n and stride only: a kernel captures nothing the hand-written `vec(q, n)` lacks.
/// `b * stride` is an int product, as the hand-written `vec(ipiv + b * n, n)`: batch * stride must
/// fit an int (the caller checks). A 64-bit product costs getrf+getrs Blocked<32> 8 registers.
/// @tparam T the element type (const for a read-only batch)
template <class T> struct BatchVec<T, Unit> {
    using value_type = std::remove_cv_t<T>;  ///< The element type without cv.
    T* p;  ///< Item 0's first element.
    int n;  ///< The elements of every item.
    int stride;  ///< The element distance between consecutive items.

    /// @brief Item b: `device::vec(p + b * stride, n)`, the product an int.
    /// @param b the item, 0 to batch - 1 (a dead slot's b is never read through)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Unit> operator[](int b) const { return device::vec(p + b * stride, n); }
    /// @brief The slot's item: `(*this)[s.b]`.
    /// @param s the executor's MatrixSlot (`launch<>::slot`)
    /// @return the item's operand
    BATCHLAS_DEVICE_INLINE Vec<T, Dyn, Unit> operator[](const MatrixSlot& s) const { return (*this)[s.b]; }
    /// @brief The elements an allocation of `batch` items holds: `stride * batch`.
    /// @param batch the number of items
    constexpr std::size_t elements(int batch) const { return static_cast<std::size_t>(stride) * static_cast<std::size_t>(batch); }
    /// @brief The position of element i of item b in the allocation: `b * stride + i`.
    /// @param i the element
    /// @param b the item
    constexpr std::size_t index(int i, int b) const { return static_cast<std::size_t>(std::ptrdiff_t(b) * stride + i); }
    /// @brief The same batch, read-only.
    template <class U = T>
        requires(std::is_same_v<U, T> && !std::is_const_v<U>)
    BATCHLAS_DEVICE_INLINE constexpr operator BatchVec<const U, Unit>() const { return {p, n, stride}; }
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
    return {p, n, ld, m, std::ptrdiff_t(ld) * n};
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
    return {p, n, ld, n, std::ptrdiff_t(ld) * n};
}
/// @brief n x n matrices at p, leading dimension ld, stride elements apart.
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the order
/// @param ld the leading dimension, at least n
/// @param stride the element distance between items
/// @return the square descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchMat<T, true> batch_square_mat(T* p, int n, int ld, std::ptrdiff_t stride) {
    return {p, n, ld, n, stride};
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
    return {p, n, ld, m, stride};
}
/// @brief Contiguous vectors of n elements at p, packed one after another (stride n).
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the elements of an item
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T> batch_vec(T* p, int n) { return {p, n, n}; }
/// @brief Contiguous vectors of n elements at p, stride elements apart.
/// @ingroup api_device_operands
///
/// The third argument is the distance between items, not `device::vec`'s inc.
/// @param p item 0's first element
/// @param n the elements of an item
/// @param stride the element distance between items
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T> batch_vec(T* p, int n, int stride) { return {p, n, stride}; }
/// @brief Vectors of n elements at p, stride elements apart, inc apart within an item.
/// @ingroup api_device_operands
/// @param p item 0's first element
/// @param n the elements of an item
/// @param stride the element distance between items
/// @param inc the element distance within an item
/// @return the descriptor
template <class T> BATCHLAS_DEVICE_INLINE constexpr BatchVec<T, Dyn> batch_vec(T* p, int n, std::ptrdiff_t stride, int inc) {
    return {p, n, inc, stride};
}

}  // namespace batchlas::device
