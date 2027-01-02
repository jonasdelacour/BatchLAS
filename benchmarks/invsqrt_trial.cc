// SPDX-License-Identifier: MIT
// TRIAL: S^{-1/2} in float from one fixed Chebyshev polynomial of degree 29 (nine gemms) against syfn.
// The polynomial is good to about 1e-6 for condition numbers up to 20; an O(n^2) random-vector test of
// Z S Z = I flags the other items, which would take syfn under a batch mask.
// Args: n batch cond reps. -DINVSQRT_TRIAL_STANDALONE: SYCL and a LAPACK only, accuracy without timings.
#include <sycl/sycl.hpp>

#ifndef INVSQRT_TRIAL_STANDALONE
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/sycl_interop.hh>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

namespace {

constexpr int kDeg = 29, kS = 5, kM = 6, kLanczos = 12, W = 128;
constexpr double kCond = 20;

// b[i][j]: p(t) = sum_i T_5(t)^i sum_j b[i][j] T_j(t), p(t) = x^{-1/2}, t in [-1, 1] -> x in [1/kCond, 1]
struct Coeffs { float b[kM][kS]; };
Coeffs coefficients() {
    const int N = 400;
    const double pi = std::acos(-1.0), lo = 1 / kCond;
    double c[kDeg + 1] = {};
    for (int k = 0; k <= kDeg; ++k) {
        for (int i = 0; i < N; ++i) {
            const double th = pi * (i + 0.5) / N;
            c[k] += 2.0 / N * std::cos(k * th) / std::sqrt((1 - lo) / 2 * std::cos(th) + (1 + lo) / 2);
        }
    }
    c[0] /= 2;
    Coeffs r;
    double d[kM][kS];
    for (int i = 0; i < kM; ++i) for (int j = 0; j < kS; ++j) d[i][j] = c[i * kS + j];
    // T_{5i+j} = 2 T_{5i} T_j - T_{5(i-1)+(5-j)}, from the top block down
    for (int i = kM - 1; i > 0; --i)
        for (int j = 1; j < kS; ++j) { d[i - 1][kS - j] -= d[i][j]; d[i][j] *= 2; }
    const double mono[kM][kM] = {{1}, {0, 1}, {-1, 0, 2}, {0, -3, 0, 4}, {1, 0, -8, 0, 8}, {0, 5, 0, -20, 0, 16}};  // T_i in powers
    for (int i = 0; i < kM; ++i)
        for (int j = 0; j < kS; ++j) {
            double v = 0;
            for (int k = 0; k < kM; ++k) v += mono[k][i] * d[k][j];
            r.b[i][j] = float(v);
        }
    return r;
}

// gemm(A, B, C, alpha, beta), n x n, all items
using Gemm = std::function<void(const float*, const float*, float*, float, float)>;

// Z = S^{-1/2}, err[b] = Frobenius estimate of Z S Z - I over sqrt(n). mem: 7 n^2 batch floats.
void invsqrt(sycl::queue& q, int n, int batch, const float* S, float* Z, float* err, float* mem, float* top, const Gemm& gemm) {
    const std::size_t one = std::size_t(n) * n, all = one * batch;
    float *T1 = mem, *T2 = T1 + all, *T3 = T2 + all, *T4 = T3 + all, *T5 = T4 + all;
    float* C[kM];  // the inner sums; those of T1 .. T4 and three more share the memory
    for (int k = 0; k < kM; ++k) C[k] = k < 4 ? mem + k * all : T5 + (k - 3) * all;
    static const Coeffs co = coefficients();
    const Coeffs cf = co;
    const float lo = float(1 / kCond);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v(n, h), u(n, h), w(n, h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(batch) * W, W), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group(); const int t = int(it.get_local_id(0)); const float* s = S + it.get_group(0) * one;
            float al[kLanczos], be[kLanczos]; int m = 0;
            const float start = 1 / sycl::sqrt(float(n));
            for (int i = t; i < n; i += W) { v[i] = (i * 2654435761u >> 16 & 1) ? start : -start; u[i] = 0; }
            sycl::group_barrier(g);
            float b = 0;
            while (m < kLanczos && m < n) {
                float a = 0, nn = 0;
                for (int i = t; i < n; i += W) {
                    float y = 0;
                    for (int j = 0; j < n; ++j) y += s[i + std::size_t(n) * j] * v[j];  // symmetric: lanes read neighbours
                    w[i] = y - b * u[i]; a += w[i] * v[i];
                }
                a = sycl::reduce_over_group(g, a, sycl::plus<float>());
                for (int i = t; i < n; i += W) { w[i] -= a * v[i]; nn += w[i] * w[i]; }
                b = sycl::sqrt(sycl::reduce_over_group(g, nn, sycl::plus<float>()));
                al[m] = a; be[m++] = b;
                if (!(b > 1e-6f * sycl::fabs(al[0]))) break;
                for (int i = t; i < n; i += W) { u[i] = v[i]; v[i] = w[i] / b; }
                sycl::group_barrier(g);
            }
            if (t != 0) return;
            // largest eigenvalue of the tridiagonal from above by bisection, plus its residual
            float a = al[0], c = al[0];
            for (int i = 0; i < m; ++i) {
                c = sycl::fmax(c, al[i] + (i ? be[i - 1] : 0.f) + (i + 1 < m ? be[i] : 0.f));
                a = sycl::fmax(a, al[i]);
            }
            c += 1e-6f * sycl::fabs(c);
            for (int step = 0; step < 30; ++step) {
                const float mid = 0.5f * (a + c); float d = 1; bool above = true;
                for (int i = 0; i < m && above; ++i) { d = mid - al[i] - (i ? be[i - 1] * be[i - 1] / d : 0.f); above = d > 0; }
                if (above) c = mid; else a = mid;
            }
            float d[kLanczos], y = 1, sum = 1;
            for (int i = 0; i < m; ++i) d[i] = c - al[i] - (i ? be[i - 1] * be[i - 1] / d[i - 1] : 0.f);
            for (int i = m - 2; i >= 0; --i) { y *= be[i] / d[i]; sum += y * y; }
            top[it.get_group(0)] = (c + be[m - 1] / sycl::sqrt(sum)) * 1.01f;
        });
    }).wait();
    q.parallel_for(sycl::range<1>(all), [=](sycl::id<1> id) {
        const std::size_t i = id[0]; const bool diag = i % one % (n + 1) == 0;
        T1[i] = S[i] * (2 / top[i / one] / (1 - lo)) - (diag ? (1 + lo) / (1 - lo) : 0.f);
        T2[i] = T4[i] = diag ? 1.f : 0.f;
        T3[i] = T5[i] = T1[i];
    }).wait();
    gemm(T1, T1, T2, 2.f, -1.f);
    gemm(T2, T1, T3, 2.f, -1.f);
    gemm(T2, T2, T4, 2.f, -1.f);
    gemm(T3, T2, T5, 2.f, -1.f);
    {
        float *c0 = C[0], *c1 = C[1], *c2 = C[2], *c3 = C[3], *c4 = C[4], *c5 = C[5];
        q.parallel_for(sycl::range<1>(all), [=](sycl::id<1> id) {
            const std::size_t i = id[0];
            const float t[kS] = {i % one % (n + 1) == 0 ? 1.f : 0.f, T1[i], T2[i], T3[i], T4[i]};
            float* const out[kM] = {c0, c1, c2, c3, c4, c5};
            for (int k = 0; k < kM; ++k) {
                float r = 0;
                for (int j = 0; j < kS; ++j) r += cf.b[k][j] * t[j];
                out[k][i] = r;
            }
        }).wait();
    }
    for (int k = kM - 2; k >= 0; --k) gemm(T5, C[k + 1], C[k], 1.f, 1.f);  // Horner in T_5
    const float* R = C[0];
    q.parallel_for(sycl::range<1>(all), [=](sycl::id<1> id) {
        const std::size_t i = id[0], b = i / one, r = i % one % n, c = i % one / n;
        Z[i] = 0.5f * (R[i] + R[b * one + c + n * r]) / sycl::sqrt(top[b]);
    }).wait();
    q.submit([&](sycl::handler& h) {
        using F4 = sycl::float4;  // four random vectors at once
        sycl::local_accessor<F4, 1> x(n, h), y(n, h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(batch) * W, W), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group(); const int t = int(it.get_local_id(0)); const std::size_t off = it.get_group(0) * one;
            auto start = [](int i) {  // uniform in [-sqrt 3, sqrt 3], variance 1
                F4 v;
                for (int p = 0; p < 4; ++p) {
                    unsigned k = (i + 1) * 2654435761u + p * 40503u * 65537u; k ^= k >> 15; k *= 2246822519u; k ^= k >> 13; k *= 3266489917u; k ^= k >> 16;
                    v[p] = (float(k >> 8) / 8388608.f - 1.f) * 1.7320508f;
                }
                return v;
            };
            auto mul = [&](const float* A, auto& in, auto& out) {
                sycl::group_barrier(g);
                for (int i = t; i < n; i += W) { F4 s(0.f); for (int j = 0; j < n; ++j) s += A[off + i + std::size_t(n) * j] * in[j]; out[i] = s; }
                sycl::group_barrier(g);
            };
            for (int i = t; i < n; i += W) y[i] = start(i);
            mul(Z, y, x); mul(S, x, y); mul(Z, y, x);
            F4 e(0.f);
            for (int i = t; i < n; i += W) { const F4 d = x[i] - start(i); e += d * d; }
            e = sycl::reduce_over_group(g, e, sycl::plus<F4>());
            float worst = 0;
            for (int p = 0; p < 4; ++p) { const float v = sycl::sqrt(e[p] / n); worst = v <= worst ? worst : v; }  // keeps a NaN
            if (t == 0) err[it.get_group(0)] = worst;
        });
    }).wait();
}

std::vector<float> input(int n, double cond, unsigned seed) {
    std::mt19937_64 rng(seed); std::normal_distribution<double> nor;
    std::vector<double> a(std::size_t(n) * n), u(n), y(n);
    for (int i = 0; i < n; ++i) a[i + std::size_t(n) * i] = 3 * std::pow(cond, -double(i) / std::max(1, n - 1));
    for (int h = 0; h < 6; ++h) {
        double s = 0, uy = 0;
        for (double& v : u) { v = nor(rng); s += v * v; }
        for (double& v : u) v /= std::sqrt(s);
        for (int i = 0; i < n; ++i) { y[i] = 0; for (int j = 0; j < n; ++j) y[i] += a[j + std::size_t(n) * i] * u[j]; uy += u[i] * y[i]; }
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) a[i + std::size_t(n) * j] += 4 * uy * u[i] * u[j] - 2 * (u[i] * y[j] + y[i] * u[j]);
    }
    std::vector<float> f(a.size());
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) f[i + std::size_t(n) * j] = float(0.5 * (a[i + std::size_t(n) * j] + a[j + std::size_t(n) * i]));
    return f;
}

// Largest column norm of Z S Z - I, in double.
double residual(int n, const float* S, const float* Z) {
    std::vector<double> x(n), y(n); double worst = 0;
    for (int c = 0; c < n; ++c) {
        std::fill(x.begin(), x.end(), 0.0); std::fill(y.begin(), y.end(), 0.0);
        for (int k = 0; k < n; ++k) for (int i = 0; i < n; ++i) x[i] += double(S[i + std::size_t(n) * k]) * Z[k + std::size_t(n) * c];
        for (int k = 0; k < n; ++k) for (int i = 0; i < n; ++i) y[i] += double(Z[i + std::size_t(n) * k]) * x[k];
        y[c] -= 1;
        double s = 0; for (double v : y) s += v * v;
        worst = std::max(worst, std::sqrt(s));
    }
    return worst;
}

template <class F> double ms(F&& f) {
    const auto a = std::chrono::steady_clock::now(); f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}
template <class F> double median(int reps, F&& f) {
    for (int i = 0; i < (reps > 1 ? 4 : 0); ++i) f();  // warm-ups, for the library's race
    std::vector<double> v;
    for (int i = 0; i < reps; ++i) v.push_back(ms(f));
    std::sort(v.begin(), v.end()); return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 64, batch = argc > 2 ? std::atoi(argv[2]) : 4, reps = argc > 4 ? std::atoi(argv[4]) : 1;
    const double cond = argc > 3 ? std::atof(argv[3]) : 10;
    const std::size_t one = std::size_t(n) * n, all = one * batch; const int distinct = std::min(batch, 4);
#ifdef INVSQRT_TRIAL_STANDALONE
    sycl::queue q;
    Gemm gemm_all = [&](const float* A, const float* B, float* C, float alpha, float beta) {
        q.parallel_for(sycl::range<2>(batch * std::size_t(n), n), [=](sycl::id<2> id) {
            const std::size_t j = id[0] % n, off = id[0] / n * one, i = id[1]; float s = 0;
            for (int k = 0; k < n; ++k) s += A[off + i + std::size_t(n) * k] * B[off + k + std::size_t(n) * j];
            C[off + i + std::size_t(n) * j] = alpha * s + beta * C[off + i + std::size_t(n) * j];
        }).wait();
    };
#else
    using namespace batchlas;
    Queue ctx(Device("gpu")); sycl::queue& q = sycl_queue(ctx);
    auto view = [&](const float* p) { return MatrixView<float, MatrixFormat::Dense>(const_cast<float*>(p), n, n, n, n * n, batch); };
    Gemm gemm_all = [&](const float* A, const float* B, float* C, float alpha, float beta) {
        gemm(ctx, view(A), view(B), view(C), alpha, beta, Transpose::NoTrans, Transpose::NoTrans); ctx.wait();
    };
#endif
    float *S = sycl::malloc_device<float>(all, q), *Z = sycl::malloc_device<float>(all, q), *mem = sycl::malloc_device<float>(all * 7, q);
    float *top = sycl::malloc_device<float>(batch, q), *err = sycl::malloc_shared<float>(batch, q);
    std::vector<std::vector<float>> in;
    for (int b = 0; b < distinct; ++b) in.push_back(input(n, cond, 3 + b));
    for (int b = 0; b < batch; ++b) q.copy(in[b % distinct].data(), S + b * one, one);
    q.wait();
    std::vector<float> z(one);
    auto worst = [&] { double r = 0; for (int b : {0, batch - 1}) { q.copy(Z + b * one, z.data(), one).wait(); r = std::max(r, residual(n, in[b % distinct].data(), z.data())); } return r; };
    const double t_poly = median(reps, [&] { invsqrt(q, n, batch, S, Z, err, mem, top, gemm_all); });
    double t_gemm = 0;
    Gemm timed = [&](const float* A, const float* B, float* C, float al, float be) { t_gemm += ms([&] { gemm_all(A, B, C, al, be); }); };
    invsqrt(q, n, batch, S, Z, err, mem, top, timed);
    const double r_poly = worst(), est = *std::max_element(err, err + batch), least = *std::min_element(err, err + batch);
    double t_eig = 0, t_masked = 0, r_eig = 0;
#ifndef INVSQRT_TRIAL_STANDALONE
    {
        const auto fn = SyfnFunction<float>::inv_sqrt();
        // half as much again: at n = 120, batch 4096 the call wanted more than this said before it
        const std::size_t bytes = syfn_buffer_size(ctx, view(S), view(Z), fn, Uplo::Lower) / 2 * 3;
        auto* ws = sycl::malloc_device<std::byte>(bytes, q); auto* info = sycl::malloc_shared<int32_t>(batch, q);
        t_eig = median(reps, [&] { syfn(ctx, view(S), view(Z), fn, Uplo::Lower, Span<std::byte>(ws, bytes), Span<int32_t>(info, batch)); ctx.wait(); });
        r_eig = worst();
        auto* mask = sycl::malloc_shared<std::uint8_t>(batch, q); std::fill(mask, mask + batch, std::uint8_t(0));
        const auto Sm = view(S).with_batch_mask(Span<const std::uint8_t>(mask, batch));
        t_masked = median(reps, [&] { syfn(ctx, Sm, view(Z), fn, Uplo::Lower, Span<std::byte>(ws, bytes), Span<int32_t>(info, batch)); ctx.wait(); });
    }
#endif
    printf("n %4d batch %5d cond %6.1f | polynomial %8.2f ms (its gemms %.2f), syfn %8.2f ms, syfn with every item masked %7.2f ms | residual %.1e (syfn %.1e), estimate %.1e .. %.1e\n",
           n, batch, cond, t_poly, t_gemm, t_eig, t_masked, r_poly, r_eig, least, est);
    return 0;
}
