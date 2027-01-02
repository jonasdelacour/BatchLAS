// SPDX-License-Identifier: MIT
// TRIAL: float syev plus two corrections in pairs of floats (syev_refine_trial.hh) against double syev.
// Args: n batch kind reps. Kinds: 0 random symmetric, 1 every eigenvalue 8 times, 2 pairs 1e-9 apart,
// 3 a quarter of the spectrum 1e-4 apart, 4 graded 1 .. 1e-8, 5 a quarter 1e-6 apart, 6 multiplicity 64.
// -DREFINE_TRIAL_STANDALONE needs only SYCL and a LAPACK: float solves on the host, no double timing.
#include "syev_refine_trial.hh"

#ifndef REFINE_TRIAL_STANDALONE
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/sycl_interop.hh>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef REFINE_TRIAL_STANDALONE
extern "C" {
void ssyevd_(const char*, const char*, const int*, float*, const int*, float*, float*, const int*, int*, const int*, int*);
void dsyevd_(const char*, const char*, const int*, double*, const int*, double*, double*, const int*, int*, const int*, int*);
}
#endif

namespace {

std::vector<double> input(int n, int kind, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(-1, 1);
    std::vector<double> a(std::size_t(n) * n), u(n), y(n);
    if (kind == 0) {
        for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) a[i + std::size_t(n) * j] = a[j + std::size_t(n) * i] = uni(rng);
        return a;
    }
    for (int i = 0; i < n; ++i) {
        const int q = n / 4;
        double d = 2.0 * i / n - 1;
        if (kind == 1) d = 2.0 * (i / 8) * 8 / n - 1;
        if (kind == 2) d = 2.0 * (i / 2) * 2 / n - 1 + (i % 2) * 1e-9;
        if (kind == 3 || kind == 5) d = i < q ? i * (kind == 3 ? 1e-4 : 1e-6) * (1 + 0.2 * (uni(rng) + 1)) : 0.3 + 0.7 * (i - q) / (n - q);
        if (kind == 4) d = std::pow(10.0, -8.0 * i / n);
        if (kind == 6) d = 2.0 * (i / 64) * 64 / n - 1;
        a[i + std::size_t(n) * i] = d;
    }
    std::normal_distribution<double> nor;
    for (int h = 0; h < 8; ++h) {  // A <- H A H, H = I - 2 u u^T, which keeps the spectrum
        double s = 0, uy = 0;
        for (double& v : u) { v = nor(rng); s += v * v; }
        for (double& v : u) v /= std::sqrt(s);
        for (int i = 0; i < n; ++i) { y[i] = 0; for (int j = 0; j < n; ++j) y[i] += a[j + std::size_t(n) * i] * u[j]; uy += u[i] * y[i]; }
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) a[i + std::size_t(n) * j] += 4 * uy * u[i] * u[j] - 2 * (u[i] * y[j] + y[i] * u[j]);
    }
    for (int j = 0; j < n; ++j) for (int i = 0; i < j; ++i) a[i + std::size_t(n) * j] = a[j + std::size_t(n) * i];
    return a;
}

struct Quality { double residual, orth, value; };

// Largest column residual and largest entry of I - X^T X, both against the largest |w|.
Quality quality(int n, const double* A, const double* X, const double* W, const double* ref) {
    Quality r{0, 0, 0};
    double top = 0;
    for (int i = 0; i < n; ++i) top = std::max(top, std::fabs(W[i]));
    std::vector<double> y(n);
    for (int j = 0; j < n; ++j) {
        const double* x = X + std::size_t(n) * j;
        std::fill(y.begin(), y.end(), 0.0);
        for (int k = 0; k < n; ++k) { const double f = x[k]; const double* a = A + std::size_t(n) * k; for (int i = 0; i < n; ++i) y[i] += a[i] * f; }
        double s = 0;
        for (int i = 0; i < n; ++i) s += (y[i] - W[j] * x[i]) * (y[i] - W[j] * x[i]);
        r.residual = std::max(r.residual, std::sqrt(s) / top);
        for (int k = 0; k <= j; ++k) {
            const double* z = X + std::size_t(n) * k;
            double d = k == j ? -1 : 0;
            for (int i = 0; i < n; ++i) d += x[i] * z[i];
            r.orth = std::max(r.orth, std::fabs(d));
        }
    }
    if (ref) {
        std::vector<double> w(W, W + n);
        std::sort(w.begin(), w.end());
        for (int i = 0; i < n; ++i) r.value = std::max(r.value, std::fabs(w[i] - ref[i]) / top);
    }
    return r;
}

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class F> double ms(F&& f) {
    const auto a = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 64, batch = argc > 2 ? std::atoi(argv[2]) : 4;
    const int kind = argc > 3 ? std::atoi(argv[3]) : 0, reps = argc > 4 ? std::atoi(argv[4]) : 1;
    const std::size_t one = std::size_t(n) * n, all = one * batch;
    const int distinct = kind == 0 ? batch : std::min(batch, 4), checked = std::min(batch, 4);
    const auto item_of = [&](int c) { return c == checked - 1 ? batch - 1 : c; };  // checked items: the first ones and the last
    std::vector<std::vector<double>> in;
    for (int b = 0; b < distinct; ++b) in.push_back(input(n, kind, 7 + b));

#ifdef REFINE_TRIAL_STANDALONE
    sycl::queue q;
    auto float_gemm = [&](const float* A, const float* B, float* C) {
        q.parallel_for(sycl::range<2>(batch * std::size_t(n), n), [=](sycl::id<2> id) {
            const std::size_t j = id[0] % n, off = id[0] / n * one, i = id[1];
            float s = 0;
            for (int k = 0; k < n; ++k) s += A[off + i + std::size_t(n) * k] * B[off + k + std::size_t(n) * j];
            C[off + i + std::size_t(n) * j] = s;
        }).wait();
    };
#else
    using namespace batchlas;
    Queue ctx(Device("gpu"));
    sycl::queue& q = sycl_queue(ctx);
    auto float_gemm = [&](const float* A, const float* B, float* C) {
        auto view = [&](const float* p) { return MatrixView<float, MatrixFormat::Dense>(const_cast<float*>(p), n, n, n, n * n, batch); };
        gemm(ctx, view(A), view(B), view(C), 1.f, 0.f, Transpose::NoTrans, Transpose::NoTrans);
        ctx.wait();
    };
    auto make_syev = [&](auto* a, auto* w) {
        using T = std::remove_reference_t<decltype(*a)>;
        MatrixView<T, MatrixFormat::Dense> view(a, n, n, n, n * n, batch);
        Span<T> ws(w, std::size_t(n) * batch);
        const std::size_t bytes = syev_buffer_size(ctx, view, ws, JobType::EigenVectors, Uplo::Lower) / 2 * 3;
        auto* mem = sycl::malloc_device<std::byte>(bytes, q);
        return [&ctx, view, ws, mem, bytes] {
            syev(ctx, view, ws, JobType::EigenVectors, Uplo::Lower, Span<std::byte>(mem, bytes));
            ctx.wait();
        };
    };
#endif
    double *A = sycl::malloc_device<double>(all, q), *X = sycl::malloc_device<double>(all, q), *W = sycl::malloc_device<double>(std::size_t(n) * batch, q);
    float *V = sycl::malloc_device<float>(all, q), *Wf = sycl::malloc_device<float>(std::size_t(n) * batch, q);
    for (int b = 0; b < batch; ++b) q.copy(in[b % distinct].data(), A + b * one, one);
    q.wait();

    std::vector<double> t_split, t_float, t_refine, t_double, ref(std::size_t(n) * checked), vec(one), val(n);
    refine_trial::Solver solver(q, n, batch, float_gemm);
#ifndef REFINE_TRIAL_STANDALONE
    auto solve_float = make_syev(V, Wf);
#endif
    for (int r = 0; r < reps + (reps > 1 ? 4 : 0); ++r) {  // four warm-ups, for the library's race
        const double a = ms([&] { solver.split(A, V); });
        const double b = ms([&] {
#ifdef REFINE_TRIAL_STANDALONE
            std::vector<float> v(all), w(n); std::vector<float> work(1 + 6 * n + 2 * one); std::vector<int> iw(3 + 5 * n);
            q.copy(V, v.data(), all).wait();
            const int lw = int(work.size()), li = int(iw.size()); int info;
            for (int k = 0; k < batch; ++k) ssyevd_("V", "L", &n, v.data() + k * one, &n, w.data(), work.data(), &lw, iw.data(), &li, &info);
            q.copy(v.data(), V, all).wait();
#else
            solve_float();
#endif
        });
        const double c = ms([&] { solver.refine(V, X, W); });
        if (reps > 1 && r < 4) continue;
        t_split.push_back(a); t_float.push_back(b); t_refine.push_back(c);
    }

    std::vector<double> dref;
#ifdef REFINE_TRIAL_STANDALONE
    for (int b = 0; b < checked; ++b) {
        std::vector<double> a = in[item_of(b) % distinct], work(1 + 6 * n + 2 * one); std::vector<int> iw(3 + 5 * n);
        const int lw = int(work.size()), li = int(iw.size()); int info;
        dsyevd_("V", "L", &n, a.data(), &n, ref.data() + std::size_t(n) * b, work.data(), &lw, iw.data(), &li, &info);
        dref.insert(dref.end(), a.begin(), a.end());
    }
#else
    {
        double *D = sycl::malloc_device<double>(all, q), *Wd = sycl::malloc_device<double>(std::size_t(n) * batch, q);
        auto solve = make_syev(D, Wd);
        for (int r = 0; r < reps + (reps > 1 ? 4 : 0); ++r) {
            q.copy(A, D, all).wait();
            const double d = ms(solve);
            if (reps == 1 || r >= 4) t_double.push_back(d);
        }
        dref.resize(one * checked);
        for (int b = 0; b < checked; ++b) {
            q.copy(D + item_of(b) * one, dref.data() + b * one, one).wait();
            q.copy(Wd + std::size_t(n) * item_of(b), ref.data() + std::size_t(n) * b, n).wait();
        }
    }
#endif

    Quality worst{0, 0, 0}, native{0, 0, 0};
    for (int b = 0; b < checked; ++b) {
        const int item = item_of(b);
        const double* a_in = in[item % distinct].data();
        q.copy(X + item * one, vec.data(), one).wait();
        q.copy(W + std::size_t(n) * item, val.data(), n).wait();
        const Quality a = quality(n, a_in, vec.data(), val.data(), ref.data() + std::size_t(n) * b);
        const Quality d = quality(n, a_in, dref.data() + b * one, ref.data() + std::size_t(n) * b, nullptr);
        worst = {std::max(worst.residual, a.residual), std::max(worst.orth, a.orth), std::max(worst.value, a.value)};
        native = {std::max(native.residual, d.residual), std::max(native.orth, d.orth), 0};
    }
    int flagged = 0, big = 0; float corr = 0, off = 0;
    for (int b = 0; b < batch; ++b) {
        const auto& r = solver.result()[b];
        flagged += r.info != 0; big = std::max(big, r.max_group); corr = std::max(corr, r.correction); off = std::max(off, r.off);
    }
    printf("n %4d batch %5d kind %d | split %7.2f float syev %8.2f corrections %8.2f total %8.2f ms | double syev %8.2f ms | "
           "residual %.1e orth %.1e values %.1e (double %.1e %.1e) | passes %d flagged %d largest group %d last correction %.1e removed %.1e\n",
           n, batch, kind, median(t_split), median(t_float), median(t_refine), median(t_split) + median(t_float) + median(t_refine),
           t_double.empty() ? 0.0 : median(t_double), worst.residual, worst.orth, worst.value, native.residual, native.orth, solver.passes(), flagged, big, corr, off);
    return 0;
}
