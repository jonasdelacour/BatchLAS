// Prototype: Cholesky of a few large matrices with two launches per block column.
// usage: chol_proto   -> T,dtype,NB,n,batch,ms,residual,F us,S us,U us (kernel time from events)
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
struct C32 { float re, im; };
template <class T> struct Ops;
template <> struct Ops<float> {
    static float msub(float a, float x, float y) { return sycl::fma(-x, y, a); }  // a - x conj(y)
    static float scale(float a, float s) { return a * s; }
    static float real(float a) { return a; }
    static float make(float r) { return r; }
};
template <> struct Ops<C32> {
    static C32 msub(C32 a, C32 x, C32 y) {
        float r = sycl::fma(-x.re, y.re, a.re), i = sycl::fma(-x.im, y.re, a.im);
        return {sycl::fma(-x.im, y.im, r), sycl::fma(x.re, y.im, i)};
    }
    static C32 scale(C32 a, float s) { return {a.re * s, a.im * s}; }
    static float real(C32 a) { return a.re; }
    static C32 make(float r) { return {r, 0}; }
};
constexpr int IB = 8, P = 4;
template <class T, int NB> class KF; template <class T, int NB> class KS; template <class T, int NB> class KU;

// The IB x IB lower block at p: factor it (Factor) or read its factor; inv holds 1 / diagonal.
template <bool Factor, class T, class Ptr> inline void corner(Ptr p, std::ptrdiff_t ld, T (&L)[IB][IB], float (&inv)[IB]) {
    using O = Ops<T>;
#pragma unroll
    for (int c = 0; c < IB; ++c)
#pragma unroll
        for (int r = c; r < IB; ++r) L[r][c] = p[r + c * ld];
#pragma unroll
    for (int c = 0; c < IB; ++c) {
        if constexpr (Factor) {
#pragma unroll
            for (int k = 0; k < c; ++k)
#pragma unroll
                for (int r = c; r < IB; ++r) L[r][c] = O::msub(L[r][c], L[r][k], L[c][k]);
            inv[c] = sycl::rsqrt(O::real(L[c][c]));
#pragma unroll
            for (int r = c + 1; r < IB; ++r) L[r][c] = O::scale(L[r][c], inv[c]);
        } else inv[c] = 1.0f / O::real(L[c][c]);
    }
}
template <class T> inline void solve_row(T (&x)[IB], const T (&L)[IB][IB], const float (&inv)[IB]) {
    using O = Ops<T>;
#pragma unroll
    for (int i = 0; i < IB; ++i) {
#pragma unroll
        for (int k = 0; k < i; ++k) x[i] = O::msub(x[i], x[k], L[i][k]);
        x[i] = O::scale(x[i], inv[i]);
    }
}
// s: NB x NB in local memory, items (row r, part): factor in place. Ends without a barrier.
template <int NB, class T> inline void factor(sycl::nd_item<1> it, T* s, int r, int part) {
    using O = Ops<T>;
    for (int j = 0; j < NB; j += IB) {
        it.barrier(sycl::access::fence_space::local_space);
        T L[IB][IB], x[IB];
        float inv[IB];
        corner<true>(s + j + j * NB, NB, L, inv);
        const bool below = r >= j;
#pragma unroll
        for (int i = 0; i < IB; ++i) x[i] = s[r + (j + i) * NB];
        solve_row(x, L, inv);
        it.barrier(sycl::access::fence_space::local_space);
        if (part == 0 && below)
#pragma unroll
            for (int i = 0; i < IB; ++i) if (r >= j + i) s[r + (j + i) * NB] = x[i];
        it.barrier(sycl::access::fence_space::local_space);
        for (int c = j + IB + part; c < NB; c += P) {
            if (c > r) continue;
            T v = s[r + c * NB];
#pragma unroll
            for (int i = 0; i < IB; ++i) v = O::msub(v, x[i], s[c + (j + i) * NB]);
            s[r + c * NB] = v;
        }
    }
}

template <int NB, class T> sycl::event launch_f(sycl::queue& q, T* A, int ld, int stride, int batch, int n) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> slm(NB * NB, h);
        h.parallel_for<KF<T, NB>>(sycl::nd_range<1>(std::size_t(batch) * NB * P, NB * P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            T* a = A + std::ptrdiff_t(it.get_group(0)) * stride;
            T* s = &slm[0];
            const int lid = it.get_local_id(0), r = lid % NB, part = lid / NB, m = sycl::min(NB, n);
            for (int c = part; c < NB; c += P) s[r + c * NB] = r < m && c <= r ? a[r + std::ptrdiff_t(c) * ld] : Ops<T>::make(r == c);
            factor<NB>(it, s, r, part);
            it.barrier(sycl::access::fence_space::local_space);
            for (int c = part; c < m; c += P) if (r < m && c <= r) a[r + std::ptrdiff_t(c) * ld] = s[r + c * NB];
        });
    });
}
// A21 := A21 L11^-H, 32 rows to a group.
template <int NB, class T> sycl::event launch_s(sycl::queue& q, T* A, int ld, int stride, int batch, int j0, int n) {
    const int m = n - j0 - NB, tiles = (m + 31) / 32;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> slm(32 * NB, h);
        h.parallel_for<KS<T, NB>>(sycl::nd_range<1>(std::size_t(batch) * tiles * 32 * P, 32 * P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            using O = Ops<T>;
            const int g = it.get_group(0), b = g / tiles, t = g % tiles;
            const T* l = A + std::ptrdiff_t(b) * stride + j0 + std::ptrdiff_t(j0) * ld;
            T* a = A + std::ptrdiff_t(b) * stride + j0 + NB + t * 32 + std::ptrdiff_t(j0) * ld;
            T* s = &slm[0];
            const int lid = it.get_local_id(0), r = lid % 32, part = lid / 32;
            const bool live = t * 32 + r < m;
            for (int c = part; c < NB; c += P) s[r + c * 32] = live ? a[r + std::ptrdiff_t(c) * ld] : O::make(0);
            for (int j = 0; j < NB; j += IB) {
                it.barrier(sycl::access::fence_space::local_space);
                T L[IB][IB], x[IB];
                float inv[IB];
                corner<false>(l + j + std::ptrdiff_t(j) * ld, ld, L, inv);
#pragma unroll
                for (int i = 0; i < IB; ++i) x[i] = s[r + (j + i) * 32];
                solve_row(x, L, inv);
                it.barrier(sycl::access::fence_space::local_space);
                if (part == 0)
#pragma unroll
                    for (int i = 0; i < IB; ++i) s[r + (j + i) * 32] = x[i];
                for (int c = j + IB + part; c < NB; c += P) {
                    T v = s[r + c * 32];
#pragma unroll
                    for (int i = 0; i < IB; ++i) v = O::msub(v, x[i], l[c + std::ptrdiff_t(j + i) * ld]);
                    s[r + c * 32] = v;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (live) for (int c = part; c < NB; c += P) a[r + std::ptrdiff_t(c) * ld] = s[r + c * 32];
        });
    });
}
// A22 -= L21 L21^H on NB x NB tiles of the lower triangle; the first tile's group then factors it.
template <int NB, class T> sycl::event launch_u(sycl::queue& q, T* A, int ld, int stride, int batch, int j0, int n) {
    const int m = n - j0 - NB, q1 = (m + NB - 1) / NB, tiles = q1 * (q1 + 1) / 2;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> slm(NB * NB, h);
        h.parallel_for<KU<T, NB>>(sycl::nd_range<1>(std::size_t(batch) * tiles * NB * P, NB * P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            using O = Ops<T>;
            const int g = it.get_group(0), b = g / tiles, t = g % tiles;
            int I = int((sycl::sqrt(8.0f * t + 1.0f) - 1.0f) * 0.5f);
            while (I * (I + 1) / 2 > t) --I;
            while ((I + 1) * (I + 2) / 2 <= t) ++I;
            const int J = t - I * (I + 1) / 2;
            T* base = A + std::ptrdiff_t(b) * stride + j0 + NB + std::ptrdiff_t(j0) * ld;  // L21
            const T *li = base + I * NB, *lj = base + J * NB;
            T* a = base + I * NB + std::ptrdiff_t(NB + J * NB) * ld;
            const int lid = it.get_local_id(0), r = lid % NB, part = lid / NB;
            const int rows = sycl::min(NB, m - I * NB), cols = sycl::min(NB, m - J * NB);
            const bool live = r < rows, next = t == 0;
            T* s = &slm[0];
            constexpr int W = NB / P;  // columns of one part, U at a time
            constexpr int U = sizeof(T) == 4 ? 8 : 4;
            for (int c0 = part * W; c0 < (part + 1) * W; c0 += U) {
                T v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = O::make(0);
                const int last = cols - 1;
                if (live)
                    for (int k = 0; k < NB; ++k) {
                        const T x = li[r + std::ptrdiff_t(k) * ld];
#pragma unroll
                        for (int u = 0; u < U; ++u) v[u] = O::msub(v[u], x, lj[sycl::min(c0 + u, last) + std::ptrdiff_t(k) * ld]);
                    }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int c = c0 + u;
                    const bool in = live && c < cols && (I != J || c <= r);
                    T w = O::make(r == c);
                    if (in) {
                        const T old = a[r + std::ptrdiff_t(c) * ld];
                        w = O::msub(old, O::scale(v[u], -1.0f), O::make(1));
                        if (!next) a[r + std::ptrdiff_t(c) * ld] = w;
                    }
                    if (next) s[r + c * NB] = w;
                }
            }
            if (!next) return;
            factor<NB>(it, s, r, part);
            it.barrier(sycl::access::fence_space::local_space);
            for (int c = part; c < cols; c += P) if (live && c <= r) a[r + std::ptrdiff_t(c) * ld] = s[r + c * NB];
        });
    });
}
template <int NB, class T, class F> void potrf(sycl::queue& q, T* A, int ld, int stride, int batch, int n, F&& note) {
    note(0, launch_f<NB>(q, A, ld, stride, batch, n));
    for (int j = 0; j + NB < n; j += NB) {
        note(1, launch_s<NB>(q, A, ld, stride, batch, j, n));
        note(2, launch_u<NB>(q, A, ld, stride, batch, j, n));
    }
}
template <class T> std::complex<double> wide(T v) { if constexpr (sizeof(T) == 4) return v; else return {v.re, v.im}; }

template <int NB, class T> void run(sycl::queue& q, sycl::queue& prof, const char* dt, int n, int batch) {
    const int ld = n, stride = n * n;
    std::vector<T> h(std::size_t(stride) * batch);
    std::mt19937 g(n);
    std::uniform_real_distribution<float> u(-1, 1);
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < n; ++c)
            for (int r = c; r < n; ++r) {
                T v;
                if constexpr (sizeof(T) == 4) v = r == c ? 2.0f * std::sqrt(float(n)) : u(g);
                else v = r == c ? T{3.0f * std::sqrt(float(n)), 0} : T{u(g), u(g)};
                h[std::size_t(b) * stride + r + std::size_t(c) * ld] = v;
            }
    T* A0 = sycl::malloc_device<T>(h.size(), q); T* A = sycl::malloc_device<T>(h.size(), q);
    q.copy(h.data(), A0, h.size()).wait();
    std::vector<double> t;
    for (int i = 0; i < 25; ++i) {
        q.copy(A0, A, h.size()).wait();
        const auto t0 = std::chrono::steady_clock::now();
        potrf<NB>(q, A, ld, stride, batch, n, [](int, sycl::event) {});
        q.wait();
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::vector<T> x(h.size());
    q.copy(A, x.data(), h.size()).wait();
    double err = 0, nrm = 0;
    const int b = batch - 1, step = std::max(1, n / 97);
    for (int c = 0; c < n; c += step)
        for (int r = c; r < n; r += step) {
            std::complex<double> s = 0;
            const T* L = x.data() + std::size_t(b) * stride;
            for (int k = 0; k <= c; ++k) s += wide(L[r + std::size_t(k) * ld]) * std::conj(wide(L[c + std::size_t(k) * ld]));
            const auto a = wide(h[std::size_t(b) * stride + r + std::size_t(c) * ld]);
            err = std::max(err, std::abs(s - a)); nrm = std::max(nrm, std::abs(a));
        }
    double us[3] = {0, 0, 0};
    std::vector<std::pair<int, sycl::event>> ev;
    prof.copy(A0, A, h.size()).wait();
    potrf<NB>(prof, A, ld, stride, batch, n, [&](int k, sycl::event e) { ev.emplace_back(k, e); });
    prof.wait();
    for (auto& [k, e] : ev) us[k] += 1e-3 * double(e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                    e.template get_profiling_info<sycl::info::event_profiling::command_start>());
    std::printf("T,%s,%d,%d,%d,%.4f,%.1e,%.1f,%.1f,%.1f\n", dt, NB, n, batch, t[t.size() / 2] * 1e3, err / nrm, us[0], us[1], us[2]);
    std::fflush(stdout);
    sycl::free(A, q); sycl::free(A0, q);
}
int main(int argc, char** argv) {
    const int top = argc > 1 ? std::atoi(argv[1]) : 2048;
    sycl::queue q{sycl::property::queue::in_order{}};
    sycl::queue prof{q.get_context(), q.get_device(), {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    std::printf("# %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    for (int n : {32, 64, 100, 128, 256, 512, 1024, 2048})
        for (int batch : {1, 4}) {
            if (n > top) continue;
            run<32, float>(q, prof, "float", n, batch);
            run<64, float>(q, prof, "float", n, batch);
            run<32, C32>(q, prof, "cfloat", n, batch);
            run<64, C32>(q, prof, "cfloat", n, batch);
        }
}
