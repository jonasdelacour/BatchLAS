// SPDX-License-Identifier: MIT
// device_lapack_small-solve_tests: posv, potrs, gesv and getrs in tier::Reg<8 | 16 | 32> (lapack/solve_reg.hh), many
// matrices per work-group, through launch<Routine, Tier, T>.
// Guards (agent-guide section 8): the residual is against the host's input in long double, never
// against another route; n straddles each tier (1, N / 2 + 1, N - 1, N) with nrhs 1 and 5; both
// triangles, all three op(A), complex data, int and int64 pivots; ld = n + 2 and n + 1 with every pad,
// the unread triangle (1e6) and 64 elements past each array compared bit for bit; a batch that
// leaves dead slots, run with `live` and without it (a kernel from before the argument); one
// indefinite matrix, whose info and untouched B are checked; with_tier must pick these tiers.
// Red set (2027-01-02, the same checks as a plain program on a CPU, each break made once and caught):
// launch::slot without the clamp (elements past A and B); getrs undoing the interchanges forwards.
#include <tests/device_core_common.hh>

#include <batchlas/device/lapack.hh>
#include <batchlas/verify/tolerance.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

using namespace device_core_test;
using batchlas::verify::Check;

namespace {

namespace dv = batchlas::device;
namespace rt = batchlas::device::routine;
using batchlas::Transpose;
using batchlas::Uplo;

constexpr std::size_t kGuard = 64;
using Wide = std::complex<long double>;
template <class T> Wide w(T v) {
    if constexpr (is_cplx<T>) return {v.real(), v.imag()};
    else return {v, 0};
}

// rows x cols items at a padded ld, kGuard elements behind the last one, all 1e6 until set.
template <class T> struct Items {
    int rows, cols, ld, batch;
    std::vector<T> h;
    Items(int r, int c, int pad, int b) : rows(r), cols(c), ld(r + pad), batch(b), h(std::size_t(ld) * c * b + kGuard, T(1e6)) {}
    std::size_t at(int b, int i, int j) const { return (std::size_t(b) * cols + j) * ld + i; }
    T& operator()(int b, int i, int j) { return h[at(b, i, j)]; }
    const T& operator()(int b, int i, int j) const { return h[at(b, i, j)]; }
};
// Elements of x that differ from y where keep(b, i, j) says so, the pads and the guard always.
template <class T, class Keep> int changed(const Items<T>& x, const Items<T>& y, Keep keep) {
    int bad = 0;
    for (std::size_t e = 0; e < x.h.size(); ++e) {
        const int i = int(e % x.ld), j = int(e / x.ld % x.cols), b = int(e / x.ld / x.cols);
        if (b >= x.batch || i >= x.rows || keep(b, i, j)) bad += !same_bits(x.h[e], y.h[e]);
    }
    return bad;
}

template <class T> Items<T> general(int n, int batch) {
    Items<T> a(n, n, 2, batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) a(b, i, j) = val<T>(a.at(b, i, j) + 7919u * n);
    return a;
}
template <class T> Items<T> definite(int n, int batch) {
    const auto g = general<T>(n, batch);
    Items<T> a(n, n, 2, batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                Wide s = i == j ? 1 : 0;
                for (int k = 0; k < n; ++k) s += w(g(b, i, k)) * std::conj(w(g(b, j, k))) / static_cast<long double>(n);
                if constexpr (is_cplx<T>) a(b, i, j) = T(real_of<T>(s.real()), real_of<T>(s.imag()));
                else a(b, i, j) = T(s.real());
            }
    return a;
}
template <class T> Items<T> right_sides(int n, int nrhs, int batch) {
    Items<T> b(n, nrhs, 1, batch);
    for (int q = 0; q < batch; ++q)
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) b(q, i, j) = val<T>(b.at(q, i, j) + 104729u * n);
    return b;
}

// The largest |op(A) x - b| / (|A|_F |x|) over the columns of the items skip leaves in.
template <class T> double residual(const Items<T>& a, Transpose tr, const Items<T>& x, const Items<T>& b, int skip = -1) {
    double worst = 0;
    const int n = a.rows;
    for (int q = 0; q < a.batch; ++q) {
        if (q == skip) continue;
        long double na = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) na += std::norm(w(a(q, i, j)));
        for (int k = 0; k < b.cols; ++k) {
            long double r = 0, nx = 0;
            for (int i = 0; i < n; ++i) {
                Wide s = -w(b(q, i, k));
                for (int j = 0; j < n; ++j) {
                    const Wide v = tr == Transpose::NoTrans ? w(a(q, i, j)) : tr == Transpose::Trans ? w(a(q, j, i)) : std::conj(w(a(q, j, i)));
                    s += v * w(x(q, j, k));
                }
                r += std::norm(s), nx += std::norm(w(x(q, i, k)));
            }
            worst = batchlas::verify::nanmax(worst, static_cast<double>(std::sqrt(r / (na * nx))));
        }
    }
    return worst;
}

// Runs the routine on every item, in place; body(launch, ex, A, pivots, B, ws, live) -> info.
template <class Routine, class Tier, class T, class P, class Body>
std::vector<int> solve(Dev& d, Items<T>& a, std::vector<P>& piv, Items<T>& b, Body body) {
    using La = dv::launch<Routine, Tier, T>;
    static_assert(La::wg_size == 32 && La::per_group == 32 / Tier::n_max);
    const int n = a.rows, nrhs = b.cols, lda = a.ld, ldb = b.ld, batch = a.batch;
    T *const pa = d.up(a.h), *const pb = d.up(b.h);
    P* const pp = d.up(piv);
    int* const info = d.alloc<int>(batch, -99);
    const auto sz = La::buffer_size(n);
    d.q().submit([&](sycl::handler& h) {
         auto slm = dv::local_workspace<La>(h, sz);
         h.parallel_for(La::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(La::sg_size) {
             const auto ex = La::exec(it);
             const auto s = La::slot(it, batch);
             const int got = body(La{}, ex, dv::mat(pa + std::ptrdiff_t(s.b) * lda * n, n, n, lda), dv::vec(pp + std::ptrdiff_t(s.b) * n, n),
                                  dv::mat(pb + std::ptrdiff_t(s.b) * ldb * nrhs, n, nrhs, ldb), La::workspace(it, slm, nullptr, sz), s.live);
             if (s.live && ex.leader()) info[s.b] = got;
         });
     }).wait_and_throw();
    a.h = d.down(pa, a.h.size());
    b.h = d.down(pb, b.h.size());
    piv = d.down(pp, piv.size());
    return d.down(info, batch);
}
template <bool PassLive> constexpr auto chol_body = [](auto la, const auto& ex, const auto& A, const auto&, const auto& B, const dv::Workspace& ws,
                                                       [[maybe_unused]] bool live) BATCHLAS_DEVICE_BODY -> int {
    if constexpr (PassLive) return la.run(ex, A, B, ws, live);
    else return la.run(ex, A, B, ws);
};
template <bool PassLive> constexpr auto lu_body = [](auto la, const auto& ex, const auto& A, const auto& P, const auto& B, const dv::Workspace& ws,
                                                     [[maybe_unused]] bool live) BATCHLAS_DEVICE_BODY -> int {
    if constexpr (PassLive) return la.run(ex, A, P, B, ws, live);
    else return la.run(ex, A, P, B, ws);
};

template <class T, int N> constexpr bool kOffered = N <= 16 || !std::is_same_v<T, std::complex<double>>;
constexpr auto kNothing = [](int, int, int) { return false; };
constexpr auto kAll = [](int, int, int) { return true; };

template <class T, int N, Uplo UL, bool PassLive> void cholesky(Dev& d, int n, int nrhs) {
    using Tier = dv::tier::Reg<N>;
    SCOPED_TRACE("N=" + std::to_string(N) + " n=" + std::to_string(n) + " nrhs=" + std::to_string(nrhs) + (UL == Uplo::Lower ? " lower" : " upper") +
                 (PassLive ? "" : " without live"));
    const int batch = 2 * (32 / N) + 1, failing = 1;
    const auto unread = [](int, int i, int j) { return UL == Uplo::Lower ? i < j : i > j; };
    const auto full = definite<T>(n, batch);
    auto a0 = full;
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                if (unread(b, i, j)) a0(b, i, j) = T(1e6);
    a0(failing, n / 2, n / 2) = T(-1000);
    const auto b0 = right_sides<T>(n, nrhs, batch);
    std::vector<int> piv(std::size_t(n) * batch);
    auto a = a0;
    auto x = b0;
    const auto info = solve<rt::posv<UL>, Tier>(d, a, piv, x, chol_body<PassLive>);
    for (int b = 0; b < batch; ++b) EXPECT_EQ(info[b], b == failing ? n / 2 + 1 : 0) << "matrix " << b;
    EXPECT_EQ(changed(a, a0, unread), 0) << "posv wrote outside the triangle";
    EXPECT_EQ(changed(x, b0, [&](int b, int, int) { return b == failing; }), 0) << "posv wrote a pad or the failing matrix's B";
    EXPECT_VERIFY(T, Check::solve, n, residual(full, Transpose::NoTrans, x, b0, failing));

    for (int j = 0; j < n; ++j)  // potrs: give the failing matrix a good factor
        for (int i = 0; i < n; ++i) a(failing, i, j) = unread(0, i, j) ? T(1e6) : i == j ? T(2) : T(0);
    auto known = full;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) known(failing, i, j) = i == j ? T(4) : T(0);
    const auto factor = a;
    x = b0;
    for (int i : solve<rt::potrs<UL>, Tier>(d, a, piv, x, chol_body<PassLive>)) EXPECT_EQ(i, 0);
    EXPECT_EQ(changed(a, factor, kAll), 0) << "potrs wrote to the factor";
    EXPECT_EQ(changed(x, b0, kNothing), 0) << "potrs wrote a pad";
    EXPECT_VERIFY(T, Check::solve, n, residual(known, Transpose::NoTrans, x, b0));
}

template <class T, int N, Transpose TR, bool PassLive, class P>
void from_factor(Dev& d, const Items<T>& a0, Items<T> lu, std::vector<P> piv, const Items<T>& b0) {
    SCOPED_TRACE("getrs op " + std::to_string(int(TR)));
    const auto factor = lu;
    auto x = b0;
    for (int i : solve<rt::getrs<TR>, dv::tier::Reg<N>>(d, lu, piv, x, lu_body<PassLive>)) EXPECT_EQ(i, 0);
    EXPECT_EQ(changed(lu, factor, kAll), 0) << "getrs wrote to the factor";
    EXPECT_EQ(changed(x, b0, kNothing), 0) << "getrs wrote a pad";
    EXPECT_VERIFY(T, Check::solve, a0.rows, residual(a0, TR, x, b0));
}

template <class T, int N, class P, bool PassLive> void lu(Dev& d, int n, int nrhs) {
    SCOPED_TRACE("N=" + std::to_string(N) + " n=" + std::to_string(n) + " nrhs=" + std::to_string(nrhs) + (PassLive ? "" : " without live"));
    const int batch = 2 * (32 / N) + 1;
    const auto a0 = general<T>(n, batch);
    const auto b0 = right_sides<T>(n, nrhs, batch);
    std::vector<P> piv(std::size_t(n) * batch + kGuard, P(-7));
    auto a = a0;
    auto x = b0;
    for (int i : solve<rt::gesv, dv::tier::Reg<N>>(d, a, piv, x, lu_body<PassLive>)) EXPECT_EQ(i, 0);
    EXPECT_EQ(changed(a, a0, kNothing), 0) << "gesv wrote a pad of A";
    EXPECT_EQ(changed(x, b0, kNothing), 0) << "gesv wrote a pad of B";
    EXPECT_EQ(std::count(piv.end() - kGuard, piv.end(), P(-7)), std::ptrdiff_t(kGuard)) << "gesv wrote past the pivots";
    EXPECT_VERIFY(T, Check::solve, n, residual(a0, Transpose::NoTrans, x, b0));
    from_factor<T, N, Transpose::NoTrans, PassLive>(d, a0, a, piv, b0);
    from_factor<T, N, Transpose::Trans, PassLive>(d, a0, a, piv, b0);
    from_factor<T, N, Transpose::ConjTrans, PassLive>(d, a0, a, piv, b0);
}

template <class F> void each_size(F f) {
    f.template operator()<8>();
    f.template operator()<16>();
    f.template operator()<32>();
}

template <class Scalar> class DeviceSmallSolve : public DeviceCoreTest<Scalar> {};
TYPED_TEST_SUITE(DeviceSmallSolve, AllTypes);

TYPED_TEST(DeviceSmallSolve, Cholesky) {
    using T = TypeParam;
    each_size([&]<int N>() {
        if constexpr (kOffered<T, N>) {
            for (int n : {1, N / 2 + 1, N - 1, N}) cholesky<T, N, Uplo::Lower, true>(this->dev, n, 5);
            cholesky<T, N, Uplo::Lower, false>(this->dev, N, 1);
            cholesky<T, N, Uplo::Upper, false>(this->dev, N - 1, 5);
        }
    });
}

TYPED_TEST(DeviceSmallSolve, Lu) {
    using T = TypeParam;
    each_size([&]<int N>() {
        if constexpr (kOffered<T, N>) {
            for (int n : {1, N / 2 + 1, N - 1, N}) lu<T, N, int, true>(this->dev, n, 5);
            lu<T, N, std::int64_t, false>(this->dev, N, 1);
        }
    });
}

TYPED_TEST(DeviceSmallSolve, WithTierPicksThem) {
    using T = TypeParam;
    const auto dev = this->dev.q().get_device();
    const int top = kOffered<T, 32> ? 32 : 16;
    const auto picked = [&]<class Routine>(Routine, int n) {
        int reg = 0;
        dv::with_tier<Routine, T>(dev, n, [&]<class Tier>(Tier) {
            if constexpr (dv::tier::is_reg_v<Tier>) reg = Tier::n_max;
        });
        return reg;
    };
    for (int n : {1, 8, 9, 16, 17, 32, 33}) {
        const int want = n > top ? 0 : n <= 8 ? 8 : n <= 16 ? 16 : 32;
        EXPECT_EQ(picked(rt::posv<Uplo::Lower>{}, n), want) << n;
        EXPECT_EQ(picked(rt::potrs<Uplo::Upper>{}, n), want) << n;
        EXPECT_EQ(picked(rt::gesv{}, n), want) << n;
        EXPECT_EQ(picked(rt::getrs<Transpose::Trans>{}, n), want) << n;
    }
}

}  // namespace
