// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief Host owners of a batch in device USM: UsmBatchMat and UsmBatchVec allocate, upload,
 * download and free it; `view()` is the BatchMat or BatchVec a kernel captures.
 * @ingroup api_device_operands
 *
 *     auto A = device::UsmBatchMat<float>::square(q, batch, n, n + 3);  // n x n, ld n + 3
 *     device::UsmBatchMat<float> B(q, batch, n, nrhs);                  // n x nrhs, ld n
 *     device::UsmBatchVec<int> info(q, batch, 1);
 *     A.upload(host);                          // host[A.view().index(i, j, b)]
 *     const auto a = A.view();                 // capture the view, never the owner
 *     int* const inf = info.data();
 *     // kernel: const int r = Potrf::run(ex, a[s], ws, s.live); ... inf[s.b] = r;
 *     std::vector<float> l = A.download();
 *
 * Header-only: SYCL alone, no BatchLAS library. upload, download and the destructor first wait
 * for all work submitted to the owner's queue (`queue::wait()`), so on an out-of-order queue too
 * they order after every kernel that reads or writes the batch; then they wait for their copy.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <batchlas/device/batch.hh>
#include <batchlas/error.hh>

namespace batchlas::device {

/// @brief The owned device USM UsmBatchMat and UsmBatchVec share: `size()` elements at
/// `data()`, blocking copies in and out, freed in the destructor.
/// @ingroup api_device_operands
///
/// Not copyable, movable (the moved-from owner holds nothing). Made only through the two batch
/// owners.
/// @tparam T the element type, not const
template <class T> class UsmBatchBase {
    static_assert(!std::is_const_v<T>, "UsmBatchMat, UsmBatchVec: T is a non-const element type");

public:
    UsmBatchBase(const UsmBatchBase&) = delete;  ///< Not copyable: one owner frees the memory.
    UsmBatchBase& operator=(const UsmBatchBase&) = delete;  ///< Not copyable.
    /// @brief Takes o's memory; o holds nothing after.
    /// @param o the owner moved from
    UsmBatchBase(UsmBatchBase&& o) noexcept : q_(o.q_), p_(std::exchange(o.p_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    /// @brief Frees this owner's memory and takes o's.
    /// @param o the owner moved from
    /// @return this owner
    UsmBatchBase& operator=(UsmBatchBase&& o) noexcept {
        if (this != &o) {
            release();
            q_ = o.q_;
            p_ = std::exchange(o.p_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }
    /// @brief Waits for the owning queue's work, then frees the memory (`sycl::free`).
    ~UsmBatchBase() { release(); }

    /// @brief The first element in device memory (nullptr when size() is 0).
    T* data() const { return p_; }
    /// @brief The elements held: every item, padding included.
    std::size_t size() const { return size_; }
    /// @brief Waits for the queue's work (a kernel may still read the old contents), copies size()
    /// elements from host memory at src and waits for the copy.
    /// @param src size() readable elements
    void upload(const T* src) {
        if (!size_) return;
        q_.wait();
        q_.copy(src, p_, size_).wait();
    }
    /// @brief Copies src, exactly size() elements (a std::vector converts), and waits.
    /// @param src the host elements, in the layout `view().index(...)` addresses
    /// @throws batchlas::invalid_argument when `src.size() != size()`
    void upload(std::span<const T> src) {
        if (src.size() != size_)
            throw batchlas::invalid_argument("upload: " + std::to_string(src.size()) + " elements given, the batch holds " +
                                             std::to_string(size_));
        upload(src.data());
    }
    /// @brief Waits for the queue's work (a kernel may still write the batch), then copies the
    /// size() elements to the host and waits for the copy.
    /// @return the host copy, in the layout `view().index(...)` addresses
    std::vector<T> download() const {
        std::vector<T> h(size_);
        if (!size_) return h;
        q_.wait();
        q_.copy(p_, h.data(), size_).wait();
        return h;
    }

protected:
    /// @brief Allocates size elements on q's device.
    /// @param q the owning queue
    /// @param size the elements
    /// @param who the owner's name, for the message
    /// @throws batchlas::device_error when the allocation fails
    UsmBatchBase(const sycl::queue& q, std::size_t size, const char* who) : q_(q), size_(size) {
        if (size_ == 0) return;
        p_ = sycl::malloc_device<T>(size_, q_);
        if (!p_) throw batchlas::device_error(std::string(who) + ": sycl::malloc_device of " + std::to_string(size_) + " elements failed");
    }

private:
    void release() noexcept {
        if (p_) {
            try {
                q_.wait();
            } catch (...) {  // a failed wait must not leak the block from a destructor
            }
            sycl::free(p_, q_);
        }
        p_ = nullptr;
    }
    mutable sycl::queue q_;
    T* p_ = nullptr;
    std::size_t size_ = 0;
};

namespace detail {
inline std::size_t usm_elements(const char* who, int batch, int m, int n, int ld, bool square) {
    if (batch < 0 || m < 0 || n < 0 || ld < (m > 1 ? m : 1) || (square && m != n))
        throw batchlas::invalid_argument(std::string(who) + ": batch " + std::to_string(batch) + ", rows " + std::to_string(m) +
                                         ", cols " + std::to_string(n) + ", ld " + std::to_string(ld) +
                                         " (need batch, rows, cols >= 0, ld >= max(1, rows), and rows == cols when square)");
    return std::size_t(ld) * std::size_t(n) * std::size_t(batch);
}
inline std::size_t usm_elements(const char* who, int batch, int n) {
    if (batch < 0 || n < 0 || std::int64_t(batch) * n > std::numeric_limits<int>::max())
        throw batchlas::invalid_argument(std::string(who) + ": batch " + std::to_string(batch) + ", n " + std::to_string(n) +
                                         " (need batch, n >= 0 and batch * n <= INT_MAX: view()[b] forms b * n as an int)");
    return std::size_t(n) * std::size_t(batch);
}
}  // namespace detail

/// @brief Device USM for `batch` column-major m x n matrices, leading dimension ld, packed
/// `ld * n` apart; freed when the owner is destroyed.
/// @ingroup api_device_operands
///
/// Not copyable, movable. A kernel captures `view()`, never the owner. The memory is not
/// initialised: upload before a kernel reads it. Element (i, j) of item b is at
/// `view().index(i, j, b)` in what upload takes and download returns.
///
/// Square items: make the owner with `UsmBatchMat<T>::square(q, batch, n[, ld])`; its `view()`
/// is the square BatchMat (batch_square_mat), whose routine sees one n for rows and columns.
/// @tparam T the element type
/// @tparam Square true for an owner made by square(): `view()` is `BatchMat<T, true>`
template <class T, bool Square = false> class UsmBatchMat : public UsmBatchBase<T> {
public:
    /// @brief `batch` n x n matrices with ld = max(1, n), whose view() is square.
    /// @param q the queue whose device and context own the memory
    /// @param batch the number of matrices
    /// @param n the order
    /// @return the owner
    /// @throws batchlas::invalid_argument for a negative extent
    /// @throws batchlas::device_error when the allocation fails
    static UsmBatchMat<T, true> square(const sycl::queue& q, int batch, int n) { return {q, batch, n, n}; }
    /// @brief `batch` n x n matrices with leading dimension ld, whose view() is square.
    /// @param q the queue whose device and context own the memory
    /// @param batch the number of matrices
    /// @param n the order
    /// @param ld the leading dimension, at least max(1, n)
    /// @return the owner
    /// @throws batchlas::invalid_argument for a negative extent or ld < max(1, n)
    /// @throws batchlas::device_error when the allocation fails
    static UsmBatchMat<T, true> square(const sycl::queue& q, int batch, int n, int ld) { return {q, batch, n, n, ld}; }

    /// @brief Allocates `batch` m x n matrices with ld = max(1, m).
    ///
    /// m == n still gives a general view(); square routines want `UsmBatchMat<T>::square`.
    /// @param q the queue whose device and context own the memory
    /// @param batch the number of matrices
    /// @param m the rows
    /// @param n the columns
    /// @throws batchlas::invalid_argument for a negative extent
    /// @throws batchlas::device_error when the allocation fails
    UsmBatchMat(const sycl::queue& q, int batch, int m, int n) : UsmBatchMat(q, batch, m, n, m > 1 ? m : 1) {}
    /// @brief Allocates `batch` m x n matrices with leading dimension ld.
    ///
    /// m == n still gives a general view(); square routines want `UsmBatchMat<T>::square`.
    /// @param q the queue whose device and context own the memory
    /// @param batch the number of matrices
    /// @param m the rows
    /// @param n the columns
    /// @param ld the leading dimension, at least max(1, m)
    /// @throws batchlas::invalid_argument for a negative extent, ld < max(1, m), or m != n on a
    ///         square owner
    /// @throws batchlas::device_error when the allocation fails
    UsmBatchMat(const sycl::queue& q, int batch, int m, int n, int ld)
        : UsmBatchBase<T>(q, detail::usm_elements(Square ? "UsmBatchMat::square" : "UsmBatchMat", batch, m, n, ld, Square), "UsmBatchMat"),
          batch_(batch), view_{this->data(), n, ld, m, std::ptrdiff_t(ld) * n} {}

    /// @brief The descriptor a kernel captures; square (`BatchMat<T, true>`) for an owner made by
    /// square().
    BatchMat<T, Square> view() const { return view_; }
    /// @brief The number of matrices.
    int batch() const { return batch_; }

private:
    int batch_;
    BatchMat<T, Square> view_;
};

/// @brief Device USM for `batch` contiguous vectors of n elements, packed n apart (pivots, info
/// values, tau, eigenvalues); freed when the owner is destroyed.
/// @ingroup api_device_operands
///
/// Not copyable, movable. A kernel captures `view()`, never the owner. The memory is not
/// initialised. Element i of item b is at `view().index(i, b)`.
/// @tparam T the element type
template <class T> class UsmBatchVec : public UsmBatchBase<T> {
public:
    /// @brief Allocates `batch` vectors of n elements.
    /// @param q the queue whose device and context own the memory
    /// @param batch the number of vectors
    /// @param n the elements of a vector
    /// @throws batchlas::invalid_argument for a negative extent or batch * n > INT_MAX (the view's
    ///         item offsets are int products)
    /// @throws batchlas::device_error when the allocation fails
    UsmBatchVec(const sycl::queue& q, int batch, int n)
        : UsmBatchBase<T>(q, detail::usm_elements("UsmBatchVec", batch, n), "UsmBatchVec"), batch_(batch), view_(batch_vec(this->data(), n)) {}

    /// @brief The descriptor a kernel captures.
    BatchVec<T> view() const { return view_; }
    /// @brief The number of vectors.
    int batch() const { return batch_; }

private:
    int batch_;
    BatchVec<T> view_;
};

}  // namespace batchlas::device
