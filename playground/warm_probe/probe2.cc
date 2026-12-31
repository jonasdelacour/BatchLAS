// TEMPORARY, not for merging: the library's syev_warm against syev on the matrices of one SCF run.
//   probe2 FILE.bin BATCH    FILE: int32 n, int32 k, then k symmetric float n x n matrices
#include <batchlas.hh>
#include <batchlas/blas/functions/syev_warm.hh>
#include <batchlas/sycl_interop.hh>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace batchlas;
using MV = MatrixView<float, MatrixFormat::Dense>;
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    FILE* fp = std::fopen(argv[1], "rb");
    int hd[2];
    if (!fp || std::fread(hd, 4, 2, fp) != 2) return 2;
    const int n = hd[0], k = hd[1], b = std::atoi(argv[2]);
    const size_t nn = size_t(n) * n, N = nn * b;
    std::vector<float> host(nn * k);
    if (std::fread(host.data(), 4, host.size(), fp) != host.size()) return 2;
    Queue ctx(Device(argc > 3 ? argv[3] : "gpu"));
    sycl::queue& q = sycl_queue(ctx);
    float *A = sycl::malloc_device<float>(N, q), *V = sycl::malloc_device<float>(N, q), *K = sycl::malloc_device<float>(N, q),
          *U = sycl::malloc_device<float>(N, q), *w = sycl::malloc_device<float>(size_t(n) * b, q);
    int32_t* passes = sycl::malloc_shared<int32_t>(b, q);
    if (!A || !V || !K || !U || !w) { std::puts("no memory"); return 1; }
    const auto view = [&](float* p) { return MV(p, n, n, n, int(nn), b); };
    const Span<float> W(w, size_t(n) * b);
    const size_t cb = syev_buffer_size(ctx, view(U), W, JobType::EigenVectors, Uplo::Lower);
    const size_t wb = syev_warm_buffer_size(ctx, view(A), view(V), W, Uplo::Lower, 7);
    std::byte* ws = sycl::malloc_device<std::byte>(std::max(cb, wb), q);
    if (!ws) { std::puts("no memory"); return 1; }
    const auto load = [&](int s) {
        q.memcpy(A, &host[s * nn], nn * 4).wait();
        for (int i = 1; i < b; i++) q.memcpy(A + i * nn, A, nn * 4);
        q.wait();
    };
    const auto cold = [&](float* out) {
        q.memcpy(out, A, N * 4).wait();
        auto t = Clock::now();
        (void)syev(ctx, view(out), W, JobType::EigenVectors, Uplo::Lower, Span<std::byte>(ws, cb));
        q.wait();
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    const auto warm = [&](int most) {
        auto t = Clock::now();
        (void)syev_warm(ctx, view(A), view(V), W, Uplo::Lower, most, Span<std::byte>(ws, wb), Span<int32_t>{}, Span<int32_t>(passes, b));
        q.wait();
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    const auto check = [&](const float* dev, int s, double& res, double& orth) {
        std::vector<float> v(nn);
        q.memcpy(v.data(), dev + (b - 1) * nn, nn * 4).wait();
        const float* a = &host[s * nn];
        double an = 0, r2 = 0, o2 = 0;
        for (size_t e = 0; e < nn; e++) an += double(a[e]) * a[e];
        for (int j = 0; j < n; j += n > 300 ? 7 : 1) {
            std::vector<double> y(n, 0.);
            for (int c = 0; c < n; c++) for (int i = 0; i < n; i++) y[i] += double(a[size_t(c) * n + i]) * v[size_t(j) * n + c];
            double num = 0, den = 0;
            for (int i = 0; i < n; i++) { num += y[i] * v[size_t(j) * n + i]; den += double(v[size_t(j) * n + i]) * v[size_t(j) * n + i]; }
            for (int i = 0; i < n; i++) { const double d = y[i] - num / den * v[size_t(j) * n + i]; r2 += d * d; }
            for (int c = 0; c < n; c++) { double d = c == j ? -1 : 0; for (int i = 0; i < n; i++) d += double(v[size_t(j) * n + i]) * v[size_t(c) * n + i]; o2 += d * d; }
        }
        res = std::sqrt(r2 / an) * (n > 300 ? std::sqrt(7.) : 1);
        orth = std::sqrt(o2) * (n > 300 ? std::sqrt(7.) : 1);
    };
    // Settle syev's race: until 15 calls in a row bring no better time (at least 40, at most 25 s).
    load(k - 1);
    double best = 1e30;
    auto t0 = Clock::now();
    for (int r = 0, stale = 0; (r < 40 || stale < 15) && std::chrono::duration<double>(Clock::now() - t0).count() < 25; r++) {
        const double t = cold(U);
        stale = t < 0.98 * best ? 0 : stale + 1;
        best = std::min(best, t);
    }
    const int reps = n > 300 ? 3 : 7;
    load(0);
    cold(V);
    warm(7), warm(7);
    double tw = 0, tc = 0;
    printf("n %d batch %d\n", n, b);
    for (int s = 1; s < k; s++) {
        load(s);
        std::vector<double> a, c;
        q.memcpy(K, V, N * 4).wait();
        for (int r = 0; r < reps; r++) {
            q.memcpy(V, K, N * 4).wait();
            a.push_back(warm(7));
            c.push_back(cold(U));
        }
        std::sort(a.begin(), a.end());
        std::sort(c.begin(), c.end());
        double r1, o1, r2, o2;
        check(V, s, r1, o1);
        check(U, s, r2, o2);
        tw += a[reps / 2];
        tc += c[reps / 2];
        printf("  step %2d passes %d warm %.3f cold %.3f ratio %.2f | residual %.1e %.1e orth %.1e %.1e\n", s, passes[0], a[reps / 2], c[reps / 2], a[reps / 2] / c[reps / 2], r1, r2, o1, o2);
    }
    printf("TOTAL %s n %d batch %d: warm %.2f cold %.2f ratio %.2f\n", argv[1], n, b, tw, tc, tw / tc);
}
