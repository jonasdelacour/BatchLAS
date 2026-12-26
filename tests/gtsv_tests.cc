// SPDX-License-Identifier: MIT
// gtsv, pttrf and pttrs. Every operand is stored packed with gaps or interleaved, in poisoned
// storage, and judged on dense expansions of the diagonals by MatrixView's double-precision checks.
// evidence: docs/algorithms/gtsv.md#gtsv-tests
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions/gtsv.hh>
#include <batchlas/blas/functions/pttrf.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/verify/tolerance.hh>

#include <tests/test_support/inputs.hh>
#include <tests/test_support/storage.hh>
#include <tests/test_utils.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace batchlas;

namespace {

namespace ts = test_support;
using verify::Check;
using batchlas::float_t;  // not math.h's

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

enum class Layout { packed, interleaved };

// n entries per item in poisoned storage: packed at stride n + 3, or interleaved at stride 1 with two
// spare slots per row.
template <typename T>
struct Band {
    int n, batch, inc, stride;
    UnifiedVector<T> store;

    Band(int n_, int batch_, Layout l)
        : n(n_), batch(batch_), inc(l == Layout::packed ? 1 : batch_ + 2), stride(l == Layout::packed ? n_ + 3 : 1),
          store(l == Layout::packed ? std::size_t(n_ + 3) * batch_ : std::size_t(batch_ + 2) * (n_ + 1), ts::poison<T>()) {}
    T& operator()(int i, int b) { return store[std::size_t(b) * stride + std::size_t(i) * inc]; }
    VectorView<T> view() { return VectorView<T>(store.data(), n, batch, inc, stride); }
    std::vector<T> copy() { return std::vector<T>(store.begin(), store.end()); }

    // Slots of no entry still hold the poison.
    bool gaps_intact() {
        std::vector<char> own(store.size(), 0);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i) own[std::size_t(b) * stride + std::size_t(i) * inc] = 1;
        for (std::size_t k = 0; k < store.size(); ++k)
            if (!own[k] && !ts::same_bits(store[k], ts::poison<T>())) return false;
        return true;
    }
};

template <typename Scalar>
Scalar draw(int b, int i, int salt) {
    return MV<Scalar>::make(ts::spread(b, i, salt), ts::spread(b, i, salt + 1));
}

template <typename Scalar>
struct General {
    Band<Scalar> dl, d, du;
    General(int n, int batch, Layout l) : dl(n - 1, batch, l), d(n, batch, l), du(n - 1, batch, l) {}
    int n() const { return d.n; }
    int batch() const { return d.batch; }

    // Uniform entries, so about half the steps interchange; every third diagonal entry is zero in odd items.
    void fill_random(int period = 1 << 30) {
        for (int b = 0; b < batch(); ++b)
            for (int i = 0; i < n(); ++i) {
                d(i, b) = (b % period) % 2 == 1 && i % 3 == 1 ? Scalar(0) : draw<Scalar>(b % period, i, 1);
                if (i + 1 < n()) dl(i, b) = draw<Scalar>(b % period, i, 3), du(i, b) = draw<Scalar>(b % period, i, 5);
            }
    }
    Matrix<Scalar> dense() {
        Matrix<Scalar> A = Matrix<Scalar>::Zeros(n(), n(), batch());
        for (int b = 0; b < batch(); ++b)
            for (int i = 0; i < n(); ++i) {
                A(i, i, b) = d(i, b);
                if (i + 1 < n()) A(i + 1, i, b) = dl(i, b), A(i, i + 1, b) = du(i, b);
            }
        return A;
    }
};

template <typename Scalar>
Matrix<Scalar> rhs(int n, int nrhs, int batch, int period = 1 << 30) {
    Matrix<Scalar> B = ts::padded<Scalar>(n, nrhs, batch);
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < nrhs; ++c)
            for (int i = 0; i < n; ++i) B(i, c, b) = draw<Scalar>(b % period, i + 1000 * c, 7);
    return B;
}

template <typename Scalar>
struct Definite {
    Band<float_t<Scalar>> d;
    Band<Scalar> e;
    Definite(int n, int batch, Layout l) : d(n, batch, l), e(n - 1, batch, l) {}

    // T dominant, or S T S with S graded over 10^{+-3}: badly scaled, so a normwise residual sees
    // little of it (single precision misses a dropped coupling); only the factor check uses it.
    void fill(int period = 1 << 30, bool graded = false) {
        const int n = d.n;
        auto s = [&](int i) { return graded ? std::pow(10.0, 3.0 * std::cos(double(i))) : 1.0; };
        for (int b = 0; b < d.batch; ++b)
            for (int i = 0; i < n; ++i) {
                d(i, b) = float_t<Scalar>((3.0 + ts::spread(b % period, i, 1)) * s(i) * s(i));
                if (i + 1 < n) e(i, b) = draw<Scalar>(b % period, i, 3) * float_t<Scalar>(s(i) * s(i + 1));
            }
    }
    Matrix<Scalar> dense(Uplo uplo) {
        Matrix<Scalar> A = Matrix<Scalar>::Zeros(d.n, d.n, d.batch);
        for (int b = 0; b < d.batch; ++b)
            for (int i = 0; i < d.n; ++i) {
                A(i, i, b) = Scalar(d(i, b));
                if (i + 1 == d.n) continue;
                const Scalar x = e(i, b), xh = MV<Scalar>::conj(x);
                A(i + 1, i, b) = uplo == Uplo::Lower ? x : xh;
                A(i, i + 1, b) = uplo == Uplo::Lower ? xh : x;
            }
        return A;
    }
};

template <typename Config>
class TridiagSolve : public test_utils::BatchLASTest<Config> {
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
TYPED_TEST_SUITE(TridiagSolve, Types);

// Every n through two of the largest tiles, then longer: all tile sizes meet their first, last and
// one-past rows. Batches fill a work-group partly, exactly and just over.
std::vector<int> orders() {
    std::vector<int> v;
    for (int n = 1; n <= 70; ++n) v.push_back(n);
    v.push_back(130);
    v.push_back(257);
    return v;
}
int batch_for(int n) { return n % 3 == 0 ? 32 : n % 3 == 1 ? 5 : 33; }


TYPED_TEST(TridiagSolve, GtsvEveryOrder) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    for (int n : orders()) {
        const int batch = batch_for(n), nrhs = 1 + n % 3;
        General<Scalar> A(n, batch, n % 2 ? Layout::packed : Layout::interleaved);
        A.fill_random();
        const Matrix<Scalar> A0 = A.dense();
        Matrix<Scalar> B = rhs<Scalar>(n, nrhs, batch);
        const Matrix<Scalar> B0 = B;
        UnifiedVector<int32_t> info(batch, -7);
        gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view(), info.to_span());
        q.wait();
        for (int b = 0; b < batch; ++b) ASSERT_EQ(info[b], 0) << "n " << n << " item " << b;
        const auto items = B.all_items();
        EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A0, B, B0, items)) << "n " << n;
        EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, ts::Live::block())) << "n " << n;
        EXPECT_TRUE(A.dl.gaps_intact() && A.d.gaps_intact() && A.du.gaps_intact()) << "n " << n;
    }
}

// The diagonals gtsv leaves are U's: against LAPACK's recurrence in double, on matrices that never
// interchange (dominant diagonal) and that always do (dominant subdiagonal). A complex item 1 is
// dominant through its imaginary part only.
TYPED_TEST(TridiagSolve, GtsvLeavesU) {
    using Scalar = typename TypeParam::ScalarType;
    using U = typename MV<Scalar>::promoted_type;
    Queue& q = *this->ctx;
    const int n = 67, batch = 3;
    for (bool interchange : {false, true}) {
        General<Scalar> A(n, batch, Layout::packed);
        A.fill_random();
        for (int b = 0; b < batch; ++b) {
            const Scalar shift = is_std_complex_v<Scalar> && b == 1 ? MV<Scalar>::make(0.0, 6.0) : Scalar(6);
            for (int i = 0; i < n; ++i) {
                if (!interchange) A.d(i, b) += shift;
                else if (i + 1 < n) A.dl(i, b) += shift;
            }
        }
        General<U> R(n, batch, Layout::packed);
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < n; ++i) {
                R.d(i, b) = U(A.d(i, b));
                if (i + 1 < n) R.dl(i, b) = U(A.dl(i, b)), R.du(i, b) = U(A.du(i, b));
            }
            for (int i = 0; i + 1 < n; ++i) {
                const U below = i + 2 < n ? R.du(i + 1, b) : U(0);
                if (!interchange) {
                    R.d(i + 1, b) -= R.dl(i, b) / R.d(i, b) * R.du(i, b);
                    R.dl(i, b) = U(0);
                } else {
                    const U f = R.d(i, b) / R.dl(i, b), next = R.d(i + 1, b);
                    R.d(i, b) = R.dl(i, b);
                    R.d(i + 1, b) = R.du(i, b) - f * next;
                    R.du(i, b) = next;
                    R.dl(i, b) = below;
                    if (i + 2 < n) R.du(i + 1, b) = -f * below;
                }
            }
        }
        Matrix<Scalar> B = rhs<Scalar>(n, 1, batch);
        gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view());
        q.wait();
        double err = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i) {
                err = verify::nanmax(err, std::abs(U(A.d(i, b)) - R.d(i, b)) / 7.0);
                if (i + 1 == n) continue;
                err = verify::nanmax(err, std::abs(U(A.du(i, b)) - R.du(i, b)) / 7.0);
                err = verify::nanmax(err, std::abs(U(A.dl(i, b)) - R.dl(i, b)) / 7.0);
            }
        EXPECT_VERIFY(Scalar, Check::factorization, n, err) << "interchange " << interchange;
    }
}

// One exact zero pivot per bad item, at the first, a middle, a tile-edge and the last row; the
// neighbours in the same work-group still solve.
TYPED_TEST(TridiagSolve, GtsvInfoNamesTheZeroPivot) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 40, batch = 9;
    General<Scalar> A(n, batch, Layout::packed);
    A.fill_random();
    std::vector<int> want(batch, 0);
    const int rows[] = {0, 15, 16, 31, 32, n - 1};
    for (int k = 0; k < 6; ++k) {
        const int b = k + 1, r = rows[k];
        A.d(r, b) = Scalar(0);
        if (r > 0) A.du(r - 1, b) = Scalar(0);
        if (r < n - 1) A.dl(r, b) = Scalar(0);
        want[b] = r + 1;
    }
    const Matrix<Scalar> A0 = A.dense();
    Matrix<Scalar> B = rhs<Scalar>(n, 2, batch);
    const Matrix<Scalar> B0 = B;
    UnifiedVector<int32_t> info(batch, -7);
    gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view(), info.to_span());
    q.wait();
    for (int b = 0; b < batch; ++b) EXPECT_EQ(info[b], want[b]) << "item " << b;
    const std::vector<int> good{0, 7, 8};
    EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A0, B, B0, good));

    General<Scalar> one(1, 2, Layout::packed);
    one.d(0, 0) = Scalar(0), one.d(0, 1) = Scalar(2);
    Matrix<Scalar> b1 = rhs<Scalar>(1, 1, 2);
    const Scalar want1 = b1(0, 0, 1) / Scalar(2);
    gtsv(q, one.dl.view(), one.d.view(), one.du.view(), b1.view(), info.to_span());
    q.wait();
    EXPECT_EQ(info[0], 1);
    EXPECT_EQ(info[1], 0);
    EXPECT_EQ(Scalar(b1(0, 0, 1)), want1);
}

// Interleaved and packed operands run on different kernels of one recurrence: solutions, factors and
// status agree bit for bit, also with a singular item and a mask. Orders cover a register window's
// first, last and one-past rows.
TYPED_TEST(TridiagSolve, LayoutsAgreeBitForBit) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int batch = 37;
    UnifiedVector<std::uint8_t> mask(batch, 1);
    for (int b = 0; b < batch; ++b) mask[b] = b % 5 != 2;
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 33, 34, 50}) {
        const Matrix<Scalar> B0 = rhs<Scalar>(n, 1, batch);
        std::vector<Band<Scalar>> x, y;
        std::vector<General<Scalar>> lu;
        std::vector<Definite<Scalar>> ldl;
        std::vector<UnifiedVector<int32_t>> info;
        for (Layout l : {Layout::packed, Layout::interleaved}) {
            General<Scalar> A(n, batch, l);
            A.fill_random();
            Definite<Scalar> P(n, batch, l);
            P.fill();
            A.d(n - 1, 4) = Scalar(0), P.d(n / 2, 4) = -1;
            if (n > 1) A.dl(n - 2, 4) = Scalar(0);
            Band<Scalar> b(n, batch, l), c(n, batch, l);
            for (int k = 0; k < batch; ++k)
                for (int i = 0; i < n; ++i) b(i, k) = c(i, k) = B0(i, 0, k);
            UnifiedVector<int32_t> ig(batch, -7), ip(batch, -7);
            gtsv(q, A.dl.view(), A.d.view().with_batch_mask(mask.to_span()), A.du.view(), b.view(), ig.to_span());
            pttrf(q, P.d.view().with_batch_mask(mask.to_span()), P.e.view(), ip.to_span());
            pttrs(q, P.d.view(), P.e.view(), c.view().with_batch_mask(mask.to_span()), Uplo::Upper);
            q.wait();
            EXPECT_TRUE(b.gaps_intact() && c.gaps_intact() && P.d.gaps_intact() && P.e.gaps_intact());
            EXPECT_TRUE(A.dl.gaps_intact() && A.d.gaps_intact() && A.du.gaps_intact());
            EXPECT_EQ(ig[4], n);
            EXPECT_EQ(ip[4], n / 2 + 1);
            x.push_back(std::move(b)), y.push_back(std::move(c));
            lu.push_back(std::move(A)), ldl.push_back(std::move(P));
            info.push_back(std::move(ig)), info.push_back(std::move(ip));
        }
        for (int k = 0; k < batch; ++k) {
            ASSERT_EQ(info[0][k], info[2][k]) << "gtsv n " << n << " item " << k;
            ASSERT_EQ(info[1][k], info[3][k]) << "pttrf n " << n << " item " << k;
            if (k == 4) continue;  // the singular item divides by zero: its NaN bits are free
            for (int i = 0; i < n; ++i) {
                ASSERT_TRUE(ts::same_bits(x[0](i, k), x[1](i, k))) << "gtsv n " << n << " item " << k << " row " << i;
                ASSERT_TRUE(ts::same_bits(y[0](i, k), y[1](i, k))) << "pttrs n " << n << " item " << k << " row " << i;
                ASSERT_TRUE(ts::same_bits(lu[0].d(i, k), lu[1].d(i, k)) && ts::same_bits(ldl[0].d(i, k), ldl[1].d(i, k)))
                    << "diagonals n " << n << " item " << k << " row " << i;
                if (!mask[k]) {
                    ASSERT_TRUE(ts::same_bits(x[1](i, k), Scalar(B0(i, 0, k))) &&
                                ts::same_bits(y[1](i, k), Scalar(B0(i, 0, k))))
                        << "unselected n " << n << " item " << k << " row " << i;
                }
                if (i + 1 == n) continue;
                ASSERT_TRUE(ts::same_bits(lu[0].dl(i, k), lu[1].dl(i, k)) &&
                            ts::same_bits(lu[0].du(i, k), lu[1].du(i, k)) && ts::same_bits(ldl[0].e(i, k), ldl[1].e(i, k)))
                    << "off-diagonals n " << n << " item " << k << " row " << i;
            }
        }
        // The overloads agree: a vector and a one-column matrix right-hand side.
        General<Scalar> A(n, batch, Layout::interleaved);
        A.fill_random();
        Matrix<Scalar> B = B0;
        gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view());
        q.wait();
        for (int k = 0; k < batch; ++k)
            for (int i = 0; i < n && k != 4 && mask[k]; ++i)
                ASSERT_TRUE(ts::same_bits(x[0](i, k), Scalar(B(i, 0, k)))) << "overload n " << n << " item " << k;
    }
}

TYPED_TEST(TridiagSolve, PttrfEveryOrder) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    for (int n : orders()) {
        const int batch = batch_for(n), nrhs = 1 + n % 3;
        const Uplo uplo = n % 4 < 2 ? Uplo::Lower : Uplo::Upper;
        Definite<Scalar> A(n, batch, n % 2 ? Layout::packed : Layout::interleaved);
        A.fill(1 << 30, n % 3 == 0);
        const Matrix<Scalar> A0 = A.dense(uplo);
        UnifiedVector<int32_t> info(batch, -7);
        pttrf(q, A.d.view(), A.e.view(), info.to_span());
        q.wait();
        for (int b = 0; b < batch; ++b) ASSERT_EQ(info[b], 0) << "n " << n << " item " << b;

        // L D L^H entry by entry, relative to sqrt(a_ii a_jj): the grading must not hide a small row.
        using P = typename MV<Scalar>::promoted_type;
        double err = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i) {
                const double below = i == 0 ? 0.0 : std::norm(P(A.e(i - 1, b))) * double(A.d(i - 1, b));
                const double want = std::real(P(A0(i, i, b)));
                err = verify::nanmax(err, std::abs(double(A.d(i, b)) + below - want) / want);
                if (i + 1 == n) continue;
                const P off = P(uplo == Uplo::Lower ? A0(i + 1, i, b) : A0(i, i + 1, b));
                err = verify::nanmax(err, std::abs(P(A.e(i, b)) * double(A.d(i, b)) - off) /
                                              std::sqrt(want * std::real(P(A0(i + 1, i + 1, b)))));
            }
        EXPECT_VERIFY(Scalar, Check::factorization, 1, err) << "n " << n;

        Matrix<Scalar> B = rhs<Scalar>(n, nrhs, batch);
        const Matrix<Scalar> B0 = B;
        const auto d1 = A.d.copy();
        const auto e1 = A.e.copy();
        pttrs(q, A.d.view(), A.e.view(), B.view(), uplo);
        q.wait();
        const auto items = B.all_items();
        EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A0, B, B0, items)) << "n " << n;
        EXPECT_TRUE(ts::unwritten_outside<Scalar>(B, ts::Live::block())) << "n " << n;
        EXPECT_TRUE(d1 == A.d.copy() && e1 == A.e.copy()) << "pttrs wrote the factor, n " << n;
        EXPECT_TRUE(A.d.gaps_intact() && A.e.gaps_intact()) << "n " << n;
    }
}

TYPED_TEST(TridiagSolve, PttrfInfoNamesTheMinor) {
    using Scalar = typename TypeParam::ScalarType;
    using Real = float_t<Scalar>;
    Queue& q = *this->ctx;
    const int n = 40, batch = 8;
    Definite<Scalar> A(n, batch, Layout::packed);
    A.fill();
    std::vector<int> want(batch, 0);
    const int rows[] = {0, 15, 16, 32, n - 1};
    for (int k = 0; k < 5; ++k) A.d(rows[k], k + 1) = Real(-1), want[k + 1] = rows[k] + 1;
    A.d(20, 6) = std::numeric_limits<Real>::quiet_NaN(), want[6] = 21;
    UnifiedVector<int32_t> info(batch, -7);
    pttrf(q, A.d.view(), A.e.view(), info.to_span());
    q.wait();
    for (int b = 0; b < batch; ++b) EXPECT_EQ(info[b], want[b]) << "item " << b;
}

// An unselected item keeps every byte: diagonals, right-hand side and status.
TYPED_TEST(TridiagSolve, MaskedItemsAreUntouched) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 37, batch = 45, nrhs = 2;
    UnifiedVector<std::uint8_t> mask(batch, 1);
    std::vector<int> on;
    for (int b = 0; b < batch; ++b)
        if ((mask[b] = b % 4 != 1)) on.push_back(b);
    for (Layout l : {Layout::packed, Layout::interleaved}) {
        General<Scalar> A(n, batch, l), A1(n, batch, l);
        Definite<Scalar> P(n, batch, l), P1(n, batch, l);
        A.fill_random(), A1.fill_random(), P.fill(), P1.fill();
        const Matrix<Scalar> A0 = A.dense(), P0 = P.dense(Uplo::Lower), B0 = rhs<Scalar>(n, nrhs, batch);
        Matrix<Scalar> B = B0, C = B0;
        UnifiedVector<int32_t> info(batch, -7), pinfo(batch, -7);
        gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view().with_batch_mask(mask.to_span()), info.to_span());
        pttrf(q, P.d.view().with_batch_mask(mask.to_span()), P.e.view(), pinfo.to_span());
        pttrs(q, P.d.view(), P.e.view(), C.view().with_batch_mask(mask.to_span()));
        q.wait();
        EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A0, B, B0, on));
        EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), P0, C, B0, on));
        for (int b = 0; b < batch; ++b) {
            ASSERT_EQ(info[b], mask[b] ? 0 : -7) << b;
            ASSERT_EQ(pinfo[b], mask[b] ? 0 : -7) << b;
            if (mask[b]) continue;
            for (int i = 0; i < n; ++i) {
                bool same = ts::same_bits(A.d(i, b), A1.d(i, b)) && ts::same_bits(P.d(i, b), P1.d(i, b));
                if (i + 1 < n)
                    same = same && ts::same_bits(A.dl(i, b), A1.dl(i, b)) && ts::same_bits(A.du(i, b), A1.du(i, b)) &&
                           ts::same_bits(P.e(i, b), P1.e(i, b));
                for (int c = 0; c < nrhs; ++c)
                    same = same && ts::same_bits(Scalar(B(i, c, b)), Scalar(B0(i, c, b))) &&
                           ts::same_bits(Scalar(C(i, c, b)), Scalar(B0(i, c, b)));
                ASSERT_TRUE(same) << "item " << b << " row " << i;
            }
        }
    }
}

// 64 work-groups of one repeated system: every item must reproduce item 0's bits.
TYPED_TEST(TridiagSolve, SaturatingIdenticalBatch) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    const int n = 53, batch = 2048;
    General<Scalar> A(n, batch, Layout::packed);
    A.fill_random(1);
    Definite<Scalar> P(n, batch, Layout::packed);
    P.fill(1);
    const Matrix<Scalar> A0 = A.dense(), P0 = P.dense(Uplo::Lower);
    Matrix<Scalar> B = rhs<Scalar>(n, 1, batch, 1), C = B;
    const Matrix<Scalar> B0 = B;
    gtsv(q, A.dl.view(), A.d.view(), A.du.view(), B.view());
    pttrf(q, P.d.view(), P.e.view());
    pttrs(q, P.d.view(), P.e.view(), C.view());
    q.wait();
    const std::vector<int> first{0};
    EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), A0, B, B0, first));
    EXPECT_VERIFY(Scalar, Check::solve, n, MV<Scalar>::solve_residual(this->rq(), P0, C, B0, first));
    for (int b = 1; b < batch; ++b)
        for (int i = 0; i < n; ++i) {
            ASSERT_TRUE(ts::same_bits(Scalar(B(i, 0, b)), Scalar(B(i, 0, 0)))) << "gtsv item " << b << " row " << i;
            ASSERT_TRUE(ts::same_bits(Scalar(C(i, 0, b)), Scalar(C(i, 0, 0)))) << "pttrs item " << b << " row " << i;
        }
}

TYPED_TEST(TridiagSolve, EmptyAndRejectedCalls) {
    using Scalar = typename TypeParam::ScalarType;
    Queue& q = *this->ctx;
    UnifiedVector<int32_t> info(2, -7);
    VectorView<Scalar> none(static_cast<Scalar*>(nullptr), 0, 2);
    VectorView<float_t<Scalar>> rnone(static_cast<float_t<Scalar>*>(nullptr), 0, 2);
    gtsv(q, none, none, none, none, info.to_span());
    q.wait();
    EXPECT_EQ(info[0] | info[1], 0);
    info[0] = info[1] = -7;
    pttrf(q, rnone, none, info.to_span());
    pttrs(q, rnone, none, none);
    q.wait();
    EXPECT_EQ(info[0] | info[1], 0);

    General<Scalar> A(6, 2, Layout::packed);
    A.fill_random();
    Definite<Scalar> P(6, 2, Layout::packed);
    P.fill();
    Matrix<Scalar> B = rhs<Scalar>(6, 1, 2), short_B = rhs<Scalar>(5, 1, 2), one_B = rhs<Scalar>(6, 1, 1);
    const auto dl = A.dl.view(), d = A.d.view(), du = A.du.view(), e = P.e.view();
    const auto pd = P.d.view();
    const VectorView<Scalar> cut(A.dl.store.data(), 4, 2, 1, A.dl.stride);
    using batchlas::invalid_argument;
    EXPECT_THROW(gtsv(q, cut, d, du, B.view()), invalid_argument);
    EXPECT_THROW(gtsv(q, dl, d, cut, B.view()), invalid_argument);
    EXPECT_THROW(gtsv(q, dl, d, du, short_B.view()), invalid_argument);
    EXPECT_THROW(gtsv(q, dl, d, du, one_B.view()), invalid_argument);
    EXPECT_THROW(gtsv(q, dl, d, du, B.view(), info.to_span().subspan(0, 1)), invalid_argument);
    EXPECT_THROW(pttrf(q, pd, cut), invalid_argument);
    EXPECT_THROW(pttrf(q, pd, e, info.to_span().subspan(0, 1)), invalid_argument);
    EXPECT_THROW(pttrs(q, pd, e, short_B.view()), invalid_argument);
    EXPECT_THROW(pttrs(q, pd, e, B.view(), static_cast<Uplo>(9)), invalid_argument);
}

}  // namespace
