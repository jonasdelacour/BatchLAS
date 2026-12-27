// SPDX-License-Identifier: MIT
// pbtrf, pbtrs, gbtrf and gbtrs. Band storage sits in poisoned, padded items whose slots outside the
// matrix are poisoned too; solutions are judged on dense expansions by MatrixView's double-precision
// residual. The widest bands do not fit the local-memory window and take the in-place team.
// evidence: docs/algorithms/band.md#band-tests
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions/gbtrf.hh>
#include <batchlas/blas/functions/pbtrf.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/verify/tolerance.hh>

#include <src/kernels/common/band_window.hh>
#include <tests/test_support/inputs.hh>
#include <tests/test_support/storage.hh>
#include <tests/test_utils.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace batchlas;

namespace {

namespace ts = test_support;
using verify::Check;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

template <typename Scalar>
Scalar draw(int b, int i, int j, int salt) {
    return MV<Scalar>::make(ts::spread(b, i + 4096 * j, salt), ts::spread(b, i + 4096 * j, salt + 1));
}

/// Band rows [lo, lo + height) of AB hold A(j + i - shift, j); the rest of the storage is poison.
struct Shape {
    int kl, ku, shift, rows;
};
Shape general(int kl, int ku) { return {kl, ku, kl + ku, 2 * kl + ku + 1}; }
Shape definite(int kd, Uplo uplo) { return uplo == Uplo::Lower ? Shape{kd, 0, 0, kd + 1} : Shape{0, kd, kd, kd + 1}; }

template <typename Scalar>
Matrix<Scalar> band_of(const Matrix<Scalar>& A, Shape s) {
    const int n = A.rows();
    Matrix<Scalar> AB = ts::padded<Scalar>(s.rows, n, A.batch_size());
    for (int b = 0; b < A.batch_size(); ++b)
        for (int j = 0; j < n; ++j)
            for (int i = std::max(0, j - s.ku); i <= std::min(n - 1, j + s.kl); ++i) AB(s.shift + i - j, j, b) = A(i, j, b);
    return AB;
}

/// Slots of AB that are no matrix entry (counting gbtrf's fill as entries) and its pads keep the poison.
template <typename Scalar>
bool outside_intact(const Matrix<Scalar>& AB, Shape s) {
    if (!ts::unwritten_outside<Scalar>(AB, ts::Live::block())) return false;
    for (int b = 0; b < AB.batch_size(); ++b)
        for (int j = 0; j < AB.cols(); ++j)
            for (int i = 0; i < s.rows; ++i) {
                const int r = j + i - s.shift;
                if ((r < 0 || r >= AB.cols()) && !ts::same_bits(Scalar(AB(i, j, b)), ts::poison<Scalar>())) return false;
            }
    return true;
}

// Entries in [-1, 1], so most steps interchange; with `dominant` none does.
template <typename Scalar>
Matrix<Scalar> random_band(int n, int batch, int kl, int ku, bool dominant = false, int period = 1 << 30) {
    Matrix<Scalar> A = Matrix<Scalar>::Zeros(n, n, batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = std::max(0, j - ku); i <= std::min(n - 1, j + kl); ++i) {
                A(i, j, b) = draw<Scalar>(b % period, i, j, 1);
                if (i == j && dominant) A(i, j, b) += Scalar(2 * (kl + ku) + 2);
            }
    return A;
}
template <typename Scalar>
Matrix<Scalar> random_definite(int n, int batch, int kd, int period = 1 << 30) {
    Matrix<Scalar> A = Matrix<Scalar>::Zeros(n, n, batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j) {
            A(j, j, b) = Scalar(3 * kd + 1.5 + ts::spread(b % period, j, 9));
            for (int i = j + 1; i <= std::min(n - 1, j + kd); ++i) {
                const Scalar x = draw<Scalar>(b % period, i, j, 3);
                A(i, j, b) = x;
                A(j, i, b) = MV<Scalar>::conj(x);
            }
        }
    return A;
}
template <typename Scalar>
Matrix<Scalar> rhs(int n, int nrhs, int batch, int period = 1 << 30) {
    Matrix<Scalar> B = ts::padded<Scalar>(n, nrhs, batch);
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < nrhs; ++c)
            for (int i = 0; i < n; ++i) B(i, c, b) = draw<Scalar>(b % period, i, c, 7);
    return B;
}
template <typename Scalar>
Matrix<Scalar> op_of(const Matrix<Scalar>& A, Transpose t) {
    if (t == Transpose::NoTrans) return A;
    Matrix<Scalar> R = Matrix<Scalar>::Zeros(A.rows(), A.rows(), A.batch_size());
    for (int b = 0; b < A.batch_size(); ++b)
        for (int j = 0; j < A.rows(); ++j)
            for (int i = 0; i < A.rows(); ++i)
                R(j, i, b) = t == Transpose::Trans ? Scalar(A(i, j, b)) : MV<Scalar>::conj(A(i, j, b));
    return R;
}

/// The rows LAPACK's partial pivoting picks (first largest cabs1), in double on the dense matrix.
template <typename Scalar>
std::vector<int64_t> reference_pivots(const Matrix<Scalar>& A, int b) {
    using U = typename MV<Scalar>::promoted_type;
    const int n = A.rows();
    std::vector<U> a(std::size_t(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a[i + std::size_t(j) * n] = U(A(i, j, b));
    std::vector<int64_t> piv(n);
    for (int j = 0; j < n; ++j) {
        int p = j;
        auto size = [&](int i) {
            const auto v = a[i + std::size_t(j) * n];
            return std::abs(std::real(v)) + std::abs(std::imag(v));
        };
        for (int i = j + 1; i < n; ++i)
            if (size(i) > size(p)) p = i;
        piv[j] = p + 1;
        for (int c = j; c < n; ++c) std::swap(a[j + std::size_t(c) * n], a[p + std::size_t(c) * n]);
        for (int i = j + 1; i < n; ++i) {
            const U f = a[i + std::size_t(j) * n] / a[j + std::size_t(j) * n];
            if (f == U(0)) continue;
            for (int c = j + 1; c < n; ++c) a[i + std::size_t(c) * n] -= f * a[j + std::size_t(c) * n];
        }
    }
    return piv;
}

/// The batch `copies` times over: a GPU runs narrow bands on one lane per item only in a large batch.
template <typename Scalar>
Matrix<Scalar> tiled(const Matrix<Scalar>& M, int copies) {
    const std::size_t block = std::size_t(M.stride()) * M.batch_size();
    Matrix<Scalar> R(M.rows(), M.cols(), M.batch_size() * copies, M.ld(), M.stride());
    for (int c = 0; c < copies; ++c) std::copy_n(M.data_ptr(), block, R.data_ptr() + c * block);
    return R;
}
/// The last copy, and whether all copies hold the same bits.
template <typename Scalar>
Matrix<Scalar> last_copy(const Matrix<Scalar>& M, int batch) {
    const std::size_t block = std::size_t(M.stride()) * batch;
    Matrix<Scalar> R(M.rows(), M.cols(), batch, M.ld(), M.stride());
    std::copy_n(M.data_ptr() + (M.batch_size() / batch - 1) * block, block, R.data_ptr());
    return R;
}
template <typename Scalar>
bool copies_agree(const Matrix<Scalar>& M, int batch) {
    const std::size_t block = std::size_t(M.stride()) * batch;
    for (int c = 1; c < M.batch_size() / batch; ++c)
        if (std::memcmp(M.data_ptr(), M.data_ptr() + c * block, block * sizeof(Scalar)) != 0) return false;
    return true;
}
/// Copies to run a batch at: one, and as many as switch the team, for narrow bands of a few orders.
template <typename Scalar>
std::vector<int> tilings(const Queue& q, int n, int width, int batch) {
    const int need = (int(band_window::narrow_batch(q, width, sizeof(Scalar))) + batch - 1) / batch;
    if (need == 1 || width > 8 || (n != 3 && n != 16 && n != 33 && n != 61 && n != 70 && n != 97)) return {1};
    return {1, need};
}

template <typename Config>
class BandSolve : public test_utils::BatchLASTest<Config> {
protected:
    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->IsSkipped()) return;
        if (!this->ctx->device().supports_fp64()) ref_.emplace(Device::default_device_for<double>());
    }
    Queue& rq() { return ref_ ? *ref_ : *this->ctx; }  // the double-precision checks' queue
    std::optional<Queue> ref_;
};
using Types = typename test_utils::backend_types<ts::Config>::type;
TYPED_TEST_SUITE(BandSolve, Types);

// Orders below, at and above a block, a window and a work-group; batches that fill a group partly and
// just over, then enough copies to switch the team. The last bands always take the in-place team.
const std::vector<int> kOrders{1, 2, 3, 7, 16, 31, 33, 50, 97};
int batch_for(int n) { return n % 2 ? 35 : 5; }

TYPED_TEST(BandSolve, DefiniteBands) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    for (int kd : {0, 1, 2, 3, 5, 8, 60})
        for (int n : kOrders)
            for (Uplo uplo : {Uplo::Lower, Uplo::Upper}) {
                const int batch = batch_for(n), nrhs = 1 + n % 3;
                const Shape s = definite(kd, uplo);
                const Matrix<Scalar> A = random_definite<Scalar>(n, batch, kd), B0 = rhs<Scalar>(n, nrhs, batch);
                for (int copies : tilings<Scalar>(q, n, kd, batch)) {
                    const std::string at = "n " + std::to_string(n) + " kd " + std::to_string(kd) + " " +
                                           ts::uplo_name(uplo) + " copies " + std::to_string(copies);
                    Matrix<Scalar> ABs = tiled(band_of(A, s), copies), Bs = tiled(B0, copies);
                    UnifiedVector<int32_t> info(batch * copies, -7);
                    pbtrf(q, ABs.view(), kd, uplo, info.to_span());
                    pbtrs(q, ABs.view(), kd, Bs.view(), uplo);
                    q.wait();
                    for (int b = 0; b < batch * copies; ++b) ASSERT_EQ(info[b], 0) << at;
                    EXPECT_TRUE(copies_agree(ABs, batch) && copies_agree(Bs, batch)) << at;
                    const Matrix<Scalar> AB = last_copy(ABs, batch), B = last_copy(Bs, batch);
                    EXPECT_VERIFY(Scalar, Check::solve, n,
                                  MV<Scalar>::solve_residual(this->rq(), A, B, B0, B.all_items())) << at;
                    EXPECT_TRUE(outside_intact(AB, s)) << at;
                    EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, ts::Live::block())) << at;
                }
            }
}

TYPED_TEST(BandSolve, GeneralBands) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const std::vector<std::pair<int, int>> bands{{0, 0}, {1, 1}, {2, 1}, {0, 3}, {3, 0}, {2, 5}, {4, 4}, {40, 30}};
    for (auto [kl, ku] : bands)
        for (int n : kOrders)
            for (bool dominant : {false, true}) {
                const int batch = batch_for(n), nrhs = 1 + n % 3;
                const Shape s = general(kl, ku);
                const Matrix<Scalar> A = random_band<Scalar>(n, batch, kl, ku, dominant);
                const Matrix<Scalar> B0 = rhs<Scalar>(n, nrhs, batch);
                for (int copies : tilings<Scalar>(q, n, kl + ku, batch)) {
                    const std::string at = "n " + std::to_string(n) + " kl " + std::to_string(kl) + " ku " +
                                           std::to_string(ku) + " dominant " + std::to_string(dominant) + " copies " +
                                           std::to_string(copies);
                    Matrix<Scalar> ABs = tiled(band_of(A, s), copies);
                    UnifiedVector<int64_t> piv(std::size_t(n) * batch * copies, -7);
                    UnifiedVector<int32_t> info(batch * copies, -7);
                    gbtrf(q, ABs.view(), kl, ku, piv.to_span(), info.to_span());
                    q.wait();
                    for (int b = 0; b < batch * copies; ++b) ASSERT_EQ(info[b], 0) << at;
                    EXPECT_TRUE(copies_agree(ABs, batch)) << at;
                    EXPECT_TRUE(outside_intact(last_copy(ABs, batch), s)) << at;
                    for (int b : {0, batch - 1}) {
                        const std::vector<int64_t> want = reference_pivots(A, b);
                        const std::size_t first = std::size_t(b + batch * (copies - 1)) * n;
                        for (int j = 0; j < n; ++j) ASSERT_EQ(piv[first + j], want[j]) << at << " row " << j;
                    }
                    for (Transpose t : {Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans}) {
                        Matrix<Scalar> Bs = tiled(B0, copies);
                        gbtrs(q, ABs.view(), kl, ku, piv.to_span(), Bs.view(), t);
                        q.wait();
                        EXPECT_TRUE(copies_agree(Bs, batch)) << at << " trans " << int(t);
                        const Matrix<Scalar> B = last_copy(Bs, batch);
                        const double err = MV<Scalar>::solve_residual(this->rq(), op_of(A, t), B, B0, B.all_items());
                        EXPECT_VERIFY(Scalar, Check::solve, n, err) << at << " trans " << int(t);
                        EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, ts::Live::block())) << at;
                    }
                }
            }
}

// info names the first zero pivot (gbtrf) or minor (pbtrf), on both teams; the neighbours still solve.
TYPED_TEST(BandSolve, InfoNamesTheColumn) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 70, batch = 40;
    for (int k : {2, 60}) {
        Matrix<Scalar> A = random_band<Scalar>(n, batch, k, k, true), P = random_definite<Scalar>(n, batch, k);
        const std::vector<int> at{0, 5, 33, n - 1};
        std::vector<int32_t> want(batch, 0);
        std::vector<int> good;
        for (int b = 0; b < batch; ++b) {
            if (b % 9 != 4 || b / 9 >= int(at.size())) {
                good.push_back(b);
                continue;
            }
            const int c = at[b / 9];
            want[b] = c + 1;
            for (int i = 0; i < n; ++i) A(i, c, b) = Scalar(0);
            P(c, c, b) = Scalar(-1);
        }
        const Matrix<Scalar> B0 = rhs<Scalar>(n, 1, batch);
        for (int copies : tilings<Scalar>(q, n, 2 * k, batch)) {
            const int all = batch * copies;
            Matrix<Scalar> AB = tiled(band_of(A, general(k, k)), copies), Bs = tiled(B0, copies), Cs = Bs;
            Matrix<Scalar> PB = tiled(band_of(P, definite(k, Uplo::Lower)), copies);
            UnifiedVector<int64_t> piv(std::size_t(n) * all, -7);
            UnifiedVector<int32_t> ig(all, -7), ip(all, -7);
            gbtrf(q, AB.view(), k, k, piv.to_span(), ig.to_span());
            gbtrs(q, AB.view(), k, k, piv.to_span(), Bs.view());
            pbtrf(q, PB.view(), k, Uplo::Lower, ip.to_span());
            pbtrs(q, PB.view(), k, Cs.view());
            q.wait();
            for (int b = 0; b < all; ++b) {
                EXPECT_EQ(ig[b], want[b % batch]) << "gbtrf k " << k << " item " << b;
                EXPECT_EQ(ip[b], want[b % batch]) << "pbtrf k " << k << " item " << b;
            }
            const Matrix<Scalar> B = last_copy(Bs, batch), C = last_copy(Cs, batch);
            EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A, B, B0, good)) << "k " << k;
            EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), P, C, B0, good)) << "k " << k;
        }
    }
}

// An unselected item keeps every byte.
TYPED_TEST(BandSolve, MaskedItemsAreUntouched) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 61, batch = 45, nrhs = 2;
    std::vector<int> on, off;
    for (int b = 0; b < batch; ++b) (b % 4 != 1 ? on : off).push_back(b);
    for (int k : {2, 60}) {
        const Matrix<Scalar> A = random_band<Scalar>(n, batch, k, k), P = random_definite<Scalar>(n, batch, k);
        const Matrix<Scalar> B0 = rhs<Scalar>(n, nrhs, batch);
        const Matrix<Scalar> AB0 = band_of(A, general(k, k)), PB0 = band_of(P, definite(k, Uplo::Upper));
        for (int copies : tilings<Scalar>(q, n, 2 * k, batch)) {
            const int all = batch * copies;
            UnifiedVector<std::uint8_t> mask(all, 1);
            for (int b = 0; b < all; ++b) mask[b] = b % batch % 4 != 1;
            Matrix<Scalar> ABs = tiled(AB0, copies), PBs = tiled(PB0, copies), Bs = tiled(B0, copies), Cs = Bs;
            UnifiedVector<int64_t> piv(std::size_t(n) * all, -7);
            UnifiedVector<int32_t> ig(all, -7), ip(all, -7);
            gbtrf(q, ABs.view().with_batch_mask(mask.to_span()), k, k, piv.to_span(), ig.to_span());
            gbtrs(q, ABs.view(), k, k, piv.to_span(), Bs.view().with_batch_mask(mask.to_span()));
            pbtrf(q, PBs.view().with_batch_mask(mask.to_span()), k, Uplo::Upper, ip.to_span());
            pbtrs(q, PBs.view(), k, Cs.view().with_batch_mask(mask.to_span()), Uplo::Upper);
            q.wait();
            const Matrix<Scalar> AB = last_copy(ABs, batch), PB = last_copy(PBs, batch);
            const Matrix<Scalar> B = last_copy(Bs, batch), C = last_copy(Cs, batch);
            EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A, B, B0, on)) << "k " << k;
            EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), P, C, B0, on)) << "k " << k;
            const ts::Live none{ts::Live::Kind::nothing};
            EXPECT_TRUE(ts::unwritten_outside<Scalar>(AB, none, AB0, off)) << "k " << k;
            EXPECT_TRUE(ts::unwritten_outside<Scalar>(PB, none, PB0, off)) << "k " << k;
            EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, none, B0, off)) << "k " << k;
            EXPECT_TRUE(ts::unwritten_outside<Scalar>(C, none, B0, off)) << "k " << k;
            for (int b = 0; b < all; ++b) {
                ASSERT_EQ(ig[b], mask[b] ? 0 : -7) << b;
                ASSERT_EQ(ip[b], mask[b] ? 0 : -7) << b;
                for (int j = 0; j < n && !mask[b]; ++j) ASSERT_EQ(piv[std::size_t(b) * n + j], -7) << b;
            }
        }
    }
}

// 48 work-groups of one repeated system: every item must reproduce item 0's bits.
TYPED_TEST(BandSolve, SaturatingIdenticalBatch) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 41, batch = 1536;
    for (int k : {3, 60}) {
        Matrix<Scalar> AB = band_of(random_band<Scalar>(n, batch, k, k, false, 1), general(k, k));
        Matrix<Scalar> PB = band_of(random_definite<Scalar>(n, batch, k, 1), definite(k, Uplo::Lower));
        Matrix<Scalar> B = rhs<Scalar>(n, 1, batch, 1), C = B;
        UnifiedVector<int64_t> piv(std::size_t(n) * batch, -7);
        gbtrf(q, AB.view(), k, k, piv.to_span());
        gbtrs(q, AB.view(), k, k, piv.to_span(), B.view());
        pbtrf(q, PB.view(), k);
        pbtrs(q, PB.view(), k, C.view());
        q.wait();
        for (int b = 1; b < batch; ++b)
            for (int i = 0; i < n; ++i) {
                ASSERT_TRUE(ts::same_bits(Scalar(B(i, 0, b)), Scalar(B(i, 0, 0)))) << "gbtrs k " << k << " item " << b;
                ASSERT_TRUE(ts::same_bits(Scalar(C(i, 0, b)), Scalar(C(i, 0, 0)))) << "pbtrs k " << k << " item " << b;
            }
    }
}

TYPED_TEST(BandSolve, EmptyAndRejectedCalls) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    Matrix<Scalar> AB = ts::padded<Scalar>(4, 6, 2), B = ts::padded<Scalar>(6, 1, 2), E = ts::padded<Scalar>(5, 1, 2);
    UnifiedVector<int64_t> piv(12, -7);
    UnifiedVector<int32_t> info(2, -7);
    EXPECT_THROW(gbtrf(q, AB.view(), 1, 2, piv.to_span()), batchlas::invalid_argument);  // needs 5 rows
    EXPECT_THROW(gbtrf(q, AB.view(), -1, 1, piv.to_span()), batchlas::invalid_argument);
    EXPECT_THROW(gbtrf(q, AB.view(), 1, 1, piv.to_span().subspan(0, 11)), batchlas::invalid_argument);
    EXPECT_THROW(gbtrf(q, AB.view(), 1, 1, piv.to_span(), info.to_span().subspan(0, 1)), batchlas::invalid_argument);
    EXPECT_THROW(gbtrs(q, AB.view(), 1, 1, piv.to_span(), E.view()), batchlas::invalid_argument);
    EXPECT_THROW(pbtrf(q, AB.view(), 4), batchlas::invalid_argument);
    EXPECT_THROW(pbtrf(q, AB.view(), 1, static_cast<Uplo>(9)), batchlas::invalid_argument);
    EXPECT_THROW(pbtrs(q, AB.view(), 3, E.view()), batchlas::invalid_argument);
    const MV<Scalar> none(AB.data_ptr(), 4, 0, 7, 47, 2), empty(B.data_ptr(), 0, 1, 9, 14, 2);
    gbtrf(q, none, 1, 1, Span<int64_t>(), info.to_span());
    gbtrs(q, none, 1, 1, Span<int64_t>(), empty);
    q.wait();
    EXPECT_EQ(info[0], 0);
    EXPECT_EQ(info[1], 0);
    info[0] = info[1] = -7;
    pbtrf(q, none, 1, Uplo::Lower, info.to_span());
    pbtrs(q, none, 1, empty);
    q.wait();
    EXPECT_EQ(info[0], 0);
    EXPECT_TRUE(ts::unwritten_outside<Scalar>(AB, ts::Live{ts::Live::Kind::nothing}));
    EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, ts::Live{ts::Live::Kind::nothing}));
}

}  // namespace
