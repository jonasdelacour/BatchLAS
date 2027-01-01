// SPDX-License-Identifier: MIT
// geev, every kernel pinned and reached. Most inputs are built from their eigenvalues, in double
// precision on the host, so no other eigensolver is the judge. A is padded and poisoned.
// evidence: docs/algorithms/geev.md#geev-tests
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions/geev.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/error.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/verify/tolerance.hh>

#include <src/ops/geev/choice.hh>
#include <src/select/vendor.hh>
#include <src/sycl/local_mem.hh>
#include <tests/masked_contract.hh>
#include <tests/test_support/inputs.hh>
#include <tests/test_support/storage.hh>
#include <tests/test_utils.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

using namespace batchlas;

namespace {

namespace ts = test_support;
namespace mc = masked_contract;
using batchlas::float_t;  // not math.h's
using verify::Check;
using Z = std::complex<double>;

template <typename Scalar>
constexpr bool kComplex = is_std_complex_v<Scalar>;

// One matrix in double precision with the eigenvalues it was built from.
struct Known {
    int n;
    std::vector<Z> a, w;
    explicit Known(int n_) : n(n_), a(std::size_t(n_) * n_), w(n_) {}
    Z& operator()(int i, int j) { return a[i + std::size_t(j) * n]; }
    double norm() const {
        double m = 0;
        for (int i = 0; i < n; ++i) {
            double row = 0;
            for (int j = 0; j < n; ++j) row += std::abs(a[i + std::size_t(j) * n]);
            m = std::max(m, row);
        }
        return m;
    }
    void permute(int step) {  // i goes to i * step mod n: rows and columns alike, no rounding
        const std::vector<Z> old = a;
        const auto to = [&](int i) { return int(std::int64_t(i) * step % n); };
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) (*this)(to(i), to(j)) = old[i + std::size_t(j) * n];
    }
    void reflect(const std::vector<Z>& v) {  // A := H A H, H = I - 2 v v^H / v^H v
        double vv = 0;
        for (const Z& x : v) vv += std::norm(x);
        for (int j = 0; j < n; ++j) {
            Z s = 0;
            for (int i = 0; i < n; ++i) s += std::conj(v[i]) * (*this)(i, j);
            for (int i = 0; i < n; ++i) (*this)(i, j) -= 2.0 / vv * s * v[i];
        }
        for (int i = 0; i < n; ++i) {
            Z s = 0;
            for (int j = 0; j < n; ++j) s += (*this)(i, j) * v[j];
            for (int j = 0; j < n; ++j) (*this)(i, j) -= 2.0 / vv * s * std::conj(v[j]);
        }
    }
};

// Quasi-triangular and not normal, eigenvalues 1/n apart; real data has a complex pair in every third
// place (two real rows between). `dense` hides it behind three reflections.
Known spectrum(int n, int item, bool cplx, bool dense = true) {
    Known K(n);
    const auto r = [&](int e, int salt) { return ts::spread(item, e, salt); };
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) K(i, j) = Z(r(i + n * j, 1), cplx ? r(i + n * j, 2) : 0.0) * (0.5 / n);
    for (int i = 0; i < n; ++i) {
        const double re = (2.0 * i + 0.4 * r(i, 3)) / n - 0.7;
        if (cplx) {
            K(i, i) = K.w[i] = Z(re, r(i, 4));
        } else if (i % 4 == 2 && i + 1 < n) {
            const double up = 0.5 + 0.4 * r(i, 4), down = -0.3 - 0.2 * r(i, 5);
            K(i, i) = K(i + 1, i + 1) = re;
            K(i, i + 1) = up, K(i + 1, i) = down;
            K.w[i] = Z(re, std::sqrt(-up * down)), K.w[i + 1] = std::conj(K.w[i]);
            ++i;
        } else {
            K(i, i) = K.w[i] = re;
        }
    }
    for (int k = 0; dense && n > 1 && k < 3; ++k) {
        std::vector<Z> v(n);
        for (int i = 0; i < n; ++i) v[i] = Z(r(i, 10 + k) + 0.01, cplx ? r(i, 20 + k) : 0.0);
        K.reflect(v);
    }
    return K;
}

// Largest distance of an eigenvalue from the one it is paired with, nearest first come first served.
template <typename R>
double mismatch(const std::vector<Z>& want, const std::complex<R>* got) {
    std::vector<char> used(want.size(), 0);
    double worst = 0;
    for (const Z& w : want) {
        std::size_t at = 0;
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < want.size(); ++k)
            if (const double d = std::abs(Z(got[k]) - w); !used[k] && d < best) best = d, at = k;
        used[at] = 1;
        worst = std::max(worst, best);  // a NaN is never paired: infinity
    }
    return worst;
}

template <typename Scalar>
Scalar cast(Z x) {
    return ts::MV<Scalar>::make(x.real(), x.imag());
}

template <typename Scalar, Backend B>
struct Problem {
    using R = typename base_type<Scalar>::type;
    int n, batch;
    Matrix<Scalar> A;
    UnifiedVector<std::complex<R>> w;
    UnifiedVector<std::int32_t> info;

    Problem(int n_, int batch_)
        : n(n_), batch(batch_), A(ts::padded<Scalar>(n_, n_, batch_)),
          w(std::size_t(n_) * batch_, std::complex<R>(R(9e3), R(-7e3))), info(batch_, -7) {}

    void set(int b, const Known& K, double scale = 1) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) A(i, j, b) = cast<Scalar>(K.a[i + std::size_t(j) * n] * scale);
    }
    const std::complex<R>* values(int b) const { return w.data() + std::size_t(b) * n; }

    void run(Queue& q, const std::string& kernel) {
        const select::ScopedPin<ops::geev::GeevChoice> pin("geev", kernel, select::StrictPin{});
        UnifiedVector<std::byte> ws(std::max<std::size_t>(geev_buffer_size<B, Scalar>(q, A.view()), 1));
        const auto rows = ts::reached_rows([&] {
            (void)geev<B, Scalar>(q, A.view(), w.to_span(), ws.to_span(), info.to_span());
            q.wait();
        });
        EXPECT_TRUE(std::any_of(rows.begin(), rows.end(),
                                [&](const auto& r) { return r.op == "geev" && r.spelling == kernel; }))
            << "never reached " << kernel;
        EXPECT_TRUE(ts::unwritten_outside<Scalar>(A, ts::Live::block()));
    }
    // A real matrix's complex eigenvalues are neighbours, positive imaginary part first.
    void expect_pairs(int b) const {
        if (kComplex<Scalar>) return;
        for (int i = 0; i < n; ++i) {
            const auto x = values(b)[i];
            if (x.imag() == 0) continue;
            ASSERT_GT(x.imag(), 0) << "item " << b << " value " << i;
            ASSERT_LT(i + 1, n) << "item " << b;
            ASSERT_EQ(values(b)[i + 1], std::conj(x)) << "item " << b << " value " << i;
            ++i;
        }
    }
};

using Types = typename test_utils::backend_types<ts::Config>::type;

template <typename Config>
class Geev : public test_utils::BatchLASTest<Config> {
protected:
    using T = typename Config::ScalarType;
    static constexpr Backend B = Config::BackendVal;
    static std::vector<std::string> kernels() {
        if (B == Backend::NETLIB && select::kHasNetlib) return {"vendor", "wg"};
        return {"wg"};
    }
    // Solves `make(item)` for each item, scaled, and judges it against the eigenvalues it carries.
    void solve(int n, int batch, const std::function<Known(int)>& make, double scale = 1, double* worst_of = nullptr) {
        std::vector<Known> K;
        for (int b = 0; b < batch; ++b) K.push_back(make(b));
        for (const auto& kernel : kernels()) {
            SCOPED_TRACE(kernel + " n " + std::to_string(n));
            Problem<T, B> p(n, batch);
            for (int b = 0; b < batch; ++b) p.set(b, K[b], scale);
            p.run(*this->ctx, kernel);
            double worst = 0;
            for (int b = 0; b < batch; ++b) {
                EXPECT_EQ(p.info[b], 0) << "item " << b;
                std::vector<Z> want = K[b].w;
                for (Z& x : want) x *= scale;
                worst = std::max(worst, mismatch(want, p.values(b)) / (scale * std::max(K[b].norm(), 1e-300)));
                p.expect_pairs(b);
            }
            if (worst_of) *worst_of = std::max(*worst_of, worst);
            else EXPECT_VERIFY(T, Check::values, n, worst);
        }
    }
    // The largest n whose working copy the wg kernel keeps in local memory, by launching limits.
    int local_ceiling(int wg) const {
        const std::size_t have = impl::local_mem_bytes((*this->ctx)->get_device(), wg);
        int n = 1;
        while ((std::size_t(n + 1) | 1) * (n + 1) * sizeof(T) + 2048 <= have) ++n;
        return n;
    }
};
TYPED_TEST_SUITE(Geev, Types);

TYPED_TEST(Geev, FindsKnownEigenvaluesAtEveryOrder) {
    using T = typename TestFixture::T;
    for (int n = 1; n <= 36; ++n) this->solve(n, 3, [&](int b) { return spectrum(n, b, kComplex<T>); });
    for (int n : {63, 64, 65, 66}) this->solve(n, 2, [&](int b) { return spectrum(n, b, kComplex<T>); });
}

// Work-group widths and both homes of the working copy: at the largest n in local memory, and past it.
TYPED_TEST(Geev, LocalMemoryCeilingAndBeyond) {
    using T = typename TestFixture::T;
    if (this->ctx->device().type != DeviceType::GPU) {
        for (int n : {129, 150}) this->solve(n, 1, [&](int b) { return spectrum(n, b, kComplex<T>); });
        return;
    }
    const int top = this->local_ceiling(64);
    for (int n : {top - 1, top, top + 1, 129, 200}) this->solve(n, 40, [&](int b) { return spectrum(n, b % 3, kComplex<T>); });
}

// A permuted triangle needs no iteration at all: balancing isolates every eigenvalue, exactly.
TYPED_TEST(Geev, PermutedTriangleIsExact) {
    using T = typename TestFixture::T;
    const int n = 31;
    for (const auto& kernel : this->kernels()) {
        Problem<T, TestFixture::B> p(n, 3);
        for (int b = 0; b < 3; ++b) {
            Known K(n);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i <= j; ++i) K(i, j) = Z(ts::spread(b, i + n * j, 1), kComplex<T> ? ts::spread(b, i + n * j, 2) : 0.0);
            K.permute(7);
            p.set(b, K);
        }
        const Matrix<T> A0 = p.A;
        p.run(*this->ctx, kernel);
        for (int b = 0; b < 3; ++b) {
            std::vector<Z> want;
            for (int i = 0; i < n; ++i) want.push_back(Z(A0(i, i, b)));
            EXPECT_EQ(mismatch(want, p.values(b)), 0.0) << kernel << " item " << b;
            EXPECT_EQ(p.info[b], 0);
        }
    }
}

// D^-1 A D with D over many powers of two has a huge norm and the same eigenvalues; without the
// scaling step the error would follow that norm. Judged on the norm of A before D.
TYPED_TEST(Geev, BadlyScaledMatricesAreBalanced) {
    using T = typename TestFixture::T;
    const int n = 24;
    std::vector<Known> plain;
    for (int b = 0; b < 3; ++b) plain.push_back(spectrum(n, b, kComplex<T>));
    for (const auto& kernel : this->kernels()) {
        Problem<T, TestFixture::B> p(n, 3);
        for (int b = 0; b < 3; ++b) {
            Known K = plain[b];
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) K(i, j) *= std::ldexp(1.0, (j * 5) % 21 - (i * 5) % 21);
            p.set(b, K);
        }
        p.run(*this->ctx, kernel);
        double worst = 0;
        for (int b = 0; b < 3; ++b) worst = std::max(worst, mismatch(plain[b].w, p.values(b)) / plain[b].norm());
        EXPECT_VERIFY(T, Check::values, n, worst) << kernel;
    }
}

// Norms near both ends of the range: the matrix is scaled, and the eigenvalues scaled back. The small one
// leaves room above the subnormal numbers, which Apple GPUs read as zero.
TYPED_TEST(Geev, ExtremeNorms) {
    using T = typename TestFixture::T;
    using R = typename base_type<T>::type;
    const int n = 19;
    for (double s : {double(std::numeric_limits<R>::max()) / 1e3, double(std::numeric_limits<R>::min()) * 1e6})
        this->solve(n, 2, [&](int b) { return spectrum(n, b, kComplex<T>); }, s);
}

// The cyclic shift is a fixed point of the double-shift QR step: only the exceptional shifts make it
// converge. Its eigenvalues are the roots of unity.
TYPED_TEST(Geev, CyclicShiftNeedsExceptionalShifts) {
    for (int n : {2, 3, 4, 8, 17, 32, 40})
        this->solve(n, 2, [&](int) {
            Known K(n);
            for (int i = 0; i < n; ++i) {
                K((i + 1) % n, i) = 1;
                K.w[i] = std::polar(1.0, 2 * std::numbers::pi * i / n);
            }
            return K;
        });
}

// Rank one, zero and identity: columns that vanish while the matrix is being reduced.
TYPED_TEST(Geev, DegenerateMatrices) {
    for (int n : {1, 2, 5, 17, 33, 50})
        this->solve(n, 3, [&](int b) {
            Known K(n);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) K(i, j) = b == 0 ? 1.0 : b == 1 ? 0.0 : double(i == j);
            for (int i = 0; i < n; ++i) K.w[i] = b == 0 ? (i == 0 ? n : 0) : b == 1 ? 0 : 1;
            return K;
        });
}

// A NaN or an infinity spoils its own item only.
TYPED_TEST(Geev, NonFiniteItemsAreReported) {
    using T = typename TestFixture::T;
    using R = typename base_type<T>::type;
    const int n = 13, batch = 5;
    for (const auto& kernel : this->kernels()) {
        SCOPED_TRACE(kernel);
        Problem<T, TestFixture::B> p(n, batch);
        for (int b = 0; b < batch; ++b) p.set(b, spectrum(n, b, kComplex<T>));
        p.A(n - 1, 0, 1) = T(std::numeric_limits<R>::quiet_NaN());
        p.A(2, n - 1, 3) = T(-std::numeric_limits<R>::infinity());
        for (int j = 0; j < n; ++j)  // a triangle whose NaN no eigenvalue would ever meet
            for (int i = 0; i < n; ++i) p.A(i, j, 4) = i > j ? T(0) : T(R(1 + i));
        p.A(0, n - 1, 4) = T(std::numeric_limits<R>::quiet_NaN());
        p.run(*this->ctx, kernel);
        for (int b = 0; b < batch; ++b) {
            const bool bad = b == 1 || b >= 3;
            EXPECT_EQ(p.info[b], bad ? n : 0) << "item " << b;
            for (int i = 0; bad && i < n; ++i)
                EXPECT_TRUE(std::isnan(p.values(b)[i].real()) && std::isnan(p.values(b)[i].imag())) << "item " << b;
            if (bad) continue;
            const Known K = spectrum(n, b, kComplex<T>);
            EXPECT_VERIFY(T, Check::values, n, mismatch(K.w, p.values(b)) / K.norm()) << "item " << b;
        }
    }
}

TYPED_TEST(Geev, EmptyBatchesAndBadArguments) {
    using T = typename TestFixture::T;
    using R = typename base_type<T>::type;
    constexpr Backend B = TestFixture::B;
    Queue& q = *this->ctx;
    UnifiedVector<std::complex<R>> w(12);
    UnifiedVector<std::int32_t> info(3, -7);
    const auto call = [&](const MatrixView<T>& a, std::size_t values, std::size_t infos) {
        geev<B, T>(q, a, Span(w.data(), values), {}, Span(info.data(), infos)).wait();
    };
    Matrix<T> A = ts::padded<T>(4, 4, 3), tall = ts::padded<T>(4, 3, 3);
    call(MatrixView<T>(A.data_ptr(), 0, 0, 1, 0, 3), 0, 3);  // order 0: nothing to find
    q.wait();
    for (int b = 0; b < 3; ++b) EXPECT_EQ(info[b], 0);
    EXPECT_THROW(call(tall.view(), 12, 3), batchlas::invalid_argument);
    EXPECT_THROW(call(A.view(), 11, 3), batchlas::invalid_argument);
    EXPECT_THROW(call(A.view(), 12, 2), batchlas::invalid_argument);
    for (int b = 0; b < 3; ++b) A(0, 0, b) = T(1);
    EXPECT_NO_THROW(call(A.view(), 12, 0));  // info is optional
}

template <typename T, Backend B>
void check_mask(Queue& q, const std::string& kernel, int n, int batch, bool identical) {
    Problem<T, B> p(n, batch);
    std::vector<Known> K;
    for (int b = 0; b < (identical ? 1 : batch); ++b) K.push_back(spectrum(n, b, kComplex<T>));
    mc::Case c;
    c.batch = batch;
    c.identical_items = identical;
    c.prepare = [&] {
        for (int b = 0; b < batch; ++b) p.set(b, K[identical ? 0 : b]);
        std::fill(p.w.begin(), p.w.end(), std::complex<typename base_type<T>::type>(9e3f, -7e3f));
        std::fill(p.info.begin(), p.info.end(), -7);
    };
    c.call = [&](Span<const std::uint8_t> m, Span<std::byte> ws) {
        (void)geev<B, T>(q, p.A.view().with_batch_mask(m), p.w.to_span(), ws, p.info.to_span());
    };
    c.buffer_size = [&](Span<const std::uint8_t> m) { return geev_buffer_size<B, T>(q, p.A.view().with_batch_mask(m)); };
    c.outputs = [&] {
        using V = std::complex<typename base_type<T>::type>;
        return std::vector<mc::Output>{mc::Output::matrix("A", p.A.view()),
                                       mc::Output::span<V>("eigenvalues", std::span<const V>(p.w.data(), p.w.size()), n),
                                       mc::Output::span<int32_t>("info", std::span<const int32_t>(p.info.data(), p.info.size()), 1)};
    };
    mc::check<ops::geev::GeevChoice>(q, "geev", kernel, c);
}

TYPED_TEST(Geev, HonoursABatchMask) {
    for (const auto& kernel : this->kernels())
        check_mask<typename TestFixture::T, TestFixture::B>(*this->ctx, kernel, 14, 7, false);
}

// 1024 identical items, every active one bit-identical to the first.
TYPED_TEST(Geev, SaturatingIdenticalBatch) {
    for (const auto& kernel : this->kernels())
        for (int n : {9, 32}) check_mask<typename TestFixture::T, TestFixture::B>(*this->ctx, kernel, n, 1024, true);
}

}  // namespace
