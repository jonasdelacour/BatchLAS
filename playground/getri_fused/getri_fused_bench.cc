// Prototype: A^-1 from getrf's factors in one kernel, one item per column of the inverse.
#include <batchlas/device.hh>
#include <batchlas/device/lapack_aux.hh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace dv = batchlas::device;
template <class D, bool Stage, int R> class K;

template <class T, bool Stage, int R>
void launch(sycl::queue& q, const T* A0, T* C0, const std::int64_t* piv, int n, int batch) {
    using D = dv::dev_scalar_t<T>;
    using Ar = dv::arith_t<dv::arith::Fma, D>;
    const D* const A = reinterpret_cast<const D*>(A0);
    D* const C = reinterpret_cast<D*>(C0);
    const int W = (n + 31) / 32 * 32, nr = (n + R - 1) / R * R;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> tile(sycl::range<1>(std::size_t(nr) * W + (Stage ? std::size_t(nr) * n : 0) + nr), h);
        sycl::local_accessor<int, 1> inv(sycl::range<1>(n), h);
        h.parallel_for<K<D, Stage, R>>(sycl::nd_range<1>(std::size_t(batch) * W, W), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int b = it.get_group_linear_id(), t = it.get_local_linear_id();
            const D* const a = A + std::ptrdiff_t(b) * n * n;
            D* const c = C + std::ptrdiff_t(b) * n * n;
            const auto X = tile.template get_multi_ptr<sycl::access::decorated::yes>().get();
            const auto rd = X + std::ptrdiff_t(nr) * W, LU = rd + nr;
            const auto barrier = [&] { it.barrier(sycl::access::fence_space::local_space); };
            const int sr = W % n, sc = W / n;
            if constexpr (Stage)
                for (int r = t % n, j = t / n; j < n;) {
                    LU[r + j * nr] = a[r + j * n];
                    r += sr, j += sc;
                    if (r >= n) r -= n, ++j;
                }
            if (t < n) {
                rd[t] = Ar::recip(a[t + t * n]);
                inv[dv::laswp_index<dv::Direct::Backward>(dv::vec(piv + std::ptrdiff_t(b) * n, n), 0, n, t)] = t;
            }
            barrier();
            const auto lu = [&](int r, int k) -> D {
                if constexpr (Stage) return LU[r + k * nr];
                else return a[sycl::min(r, n - 1) + k * n];
            };
            if (t < n) {
                const int w0 = t / 32 * 32;
                for (int i0 = w0; i0 < n; i0 += R) {
                    D acc[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = i0 + r == t ? Ar::one() : Ar::zero();
                    for (int k = w0; k < i0; ++k) {
                        const D xk = Ar::neg(D(X[k * W + t]));
#pragma unroll
                        for (int r = 0; r < R; ++r) Ar::mac(acc[r], lu(i0 + r, k), xk);
                    }
#pragma unroll
                    for (int s = 0; s < R; ++s) {
                        if (i0 + s >= n) acc[s] = Ar::zero();
                        const D xs = Ar::neg(acc[s]);
#pragma unroll
                        for (int r = s + 1; r < R; ++r) Ar::mac(acc[r], lu(i0 + r, sycl::min(i0 + s, n - 1)), xs);
                        X[(i0 + s) * W + t] = acc[s];
                    }
                }
                for (int i0 = nr - R; i0 >= 0; i0 -= R) {
                    D acc[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = i0 >= w0 ? D(X[(i0 + r) * W + t]) : Ar::zero();
                    for (int k = i0 + R; k < n; ++k) {
                        const D xk = Ar::neg(D(X[k * W + t]));
#pragma unroll
                        for (int r = 0; r < R; ++r) Ar::mac(acc[r], lu(i0 + r, k), xk);
                    }
#pragma unroll
                    for (int s = R - 1; s >= 0; --s) {
                        acc[s] = i0 + s < n ? Ar::mul(acc[s], D(rd[i0 + s])) : Ar::zero();
                        const D xs = Ar::neg(acc[s]);
#pragma unroll
                        for (int r = 0; r < s; ++r) Ar::mac(acc[r], lu(i0 + r, sycl::min(i0 + s, n - 1)), xs);
                        X[(i0 + s) * W + t] = acc[s];
                    }
                }
            }
            barrier();
            for (int r = t % n, j = t / n; j < n;) {
                c[r + j * n] = X[r * W + inv[j]];
                r += sr, j += sc;
                if (r >= n) r -= n, ++j;
            }
        });
    });
}

template <class T> void run(sycl::queue& q, const char* name, int n, int batch) {
    using R = dv::real_t<T>;
    using Z = std::complex<double>;
    constexpr bool cplx = !std::is_same_v<R, T>;
    const std::size_t nn = std::size_t(n) * n;
    if (batch * nn * sizeof(T) > (std::size_t(2) << 30)) return;
    const int distinct = 4;
    std::mt19937 g(n);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<Z> A(nn * distinct);
    std::vector<T> lu(nn * distinct);
    std::vector<std::int64_t> ip(std::size_t(n) * distinct);
    for (int b = 0; b < distinct; ++b) {
        Z* a = &A[b * nn];
        for (std::size_t i = 0; i < nn; ++i) a[i] = Z(u(g), cplx ? u(g) : 0);
        std::vector<Z> f(a, a + nn);
        for (int k = 0; k < n; ++k) {
            int p = k;
            for (int i = k; i < n; ++i) if (std::abs(f[i + k * n]) > std::abs(f[p + k * n])) p = i;
            ip[b * n + k] = p + 1;
            for (int j = 0; j < n; ++j) std::swap(f[k + j * n], f[p + j * n]);
            for (int i = k + 1; i < n; ++i) {
                f[i + k * n] /= f[k + k * n];
                for (int j = k + 1; j < n; ++j) f[i + j * n] -= f[i + k * n] * f[k + j * n];
            }
        }
        for (std::size_t i = 0; i < nn; ++i)
            if constexpr (cplx) lu[b * nn + i] = T(f[i]); else lu[b * nn + i] = T(f[i].real());
    }
    T* dA = sycl::malloc_device<T>(nn * batch, q);
    T* dC = sycl::malloc_device<T>(nn * batch, q);
    auto* dp = sycl::malloc_device<std::int64_t>(std::size_t(n) * batch, q);
    {
        std::vector<T> hA(nn * batch);
        std::vector<std::int64_t> hp(std::size_t(n) * batch);
        for (int b = 0; b < batch; ++b) {
            std::copy_n(&lu[(b % distinct) * nn], nn, &hA[b * nn]);
            std::copy_n(&ip[(b % distinct) * n], n, &hp[std::size_t(b) * n]);
        }
        q.copy(hA.data(), dA, hA.size()).wait();
        q.copy(hp.data(), dp, hp.size()).wait();
    }
    const auto one = [&](const char* v, auto f) {
        q.fill(dC, T(R(7)), nn * batch).wait();
        for (int i = 0; i < 3; ++i) f();
        q.wait_and_throw();
        std::vector<double> ms;
        for (int i = 0; i < 15; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            q.wait();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double err = 0;
        std::vector<T> c(nn);
        for (int b : {0, 1, batch - 1}) {  // ||A C - I|| / (n eps ||A|| ||C||), max norms
            q.copy(dC + b * nn, c.data(), nn).wait();
            double e = 0, na = 0, nc = 0;
            const Z* a = &A[(b % distinct) * nn];
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    Z s = i == j ? -1.0 : 0.0;
                    for (int k = 0; k < n; ++k) s += a[i + k * n] * Z(c[k + j * n]);
                    e = std::max(e, std::isnan(std::abs(s)) ? 1e300 : std::abs(s)), na = std::max(na, std::abs(a[i + j * n])), nc = std::max(nc, std::abs(Z(c[i + j * n])));
                }
            err = std::max(err, e / (n * na * nc * std::numeric_limits<R>::epsilon()));
        }
        std::printf("%s,%d,%d,%s,%.4f,%.3g\n", name, n, batch, v, ms[ms.size() / 2], err);
        std::fflush(stdout);
    };
    const std::size_t cap = 46 * 1024, W = (n + 31) / 32 * 32, one_tile = ((n + 7) / 8 * 8 * (W + 1)) * sizeof(T) + 4 * n;
    if (one_tile <= cap) {
        one("global_r4", [&] { launch<T, false, 4>(q, dA, dC, dp, n, batch); });
        one("global_r8", [&] { launch<T, false, 8>(q, dA, dC, dp, n, batch); });
    }
    if (one_tile + (n + 7) / 8 * 8 * n * sizeof(T) <= cap) {
        one("stage_r4", [&] { launch<T, true, 4>(q, dA, dC, dp, n, batch); });
        one("stage_r8", [&] { launch<T, true, 8>(q, dA, dC, dp, n, batch); });
    }
    sycl::free(dA, q), sycl::free(dC, q), sycl::free(dp, q);
}
int main(int argc, char** argv) {
    const bool cpu = argc > 1;
    sycl::queue q{cpu ? sycl::device{sycl::cpu_selector_v} : sycl::device{sycl::gpu_selector_v}, sycl::property::queue::in_order{}};
    std::printf("type,n,batch,variant,ms,residual\n");
    for (int b : cpu ? std::vector<int>{5} : std::vector<int>{128, 1024, 4096}) {
        for (int n : {3, 8, 16, 24, 32, 48, 64, 74, 94, 106}) run<float>(q, "float", n, b);
        for (int n : {3, 8, 16, 24, 32, 48, 64, 74}) run<std::complex<float>>(q, "cfloat", n, b);
    }
}
