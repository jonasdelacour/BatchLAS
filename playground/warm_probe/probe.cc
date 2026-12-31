// TEMPORARY kill test, not for merging: is one warm-started float eigensolve cheaper than a cold syev?
//   probe FILE.bin BATCH [reps]   FILE: int32 n, int32 k, then k symmetric float n x n matrices of one SCF run
#include <batchlas.hh>
#include <batchlas/sycl_interop.hh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace batchlas;
using MV = MatrixView<float, MatrixFormat::Dense>;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    FILE* fp = std::fopen(argv[1], "rb");
    int hd[2];
    if (!fp || std::fread(hd, 4, 2, fp) != 2) return 2;
    const int n = hd[0], k = hd[1], b = std::atoi(argv[2]), reps = argc > 3 ? std::atoi(argv[3]) : 5;
    const size_t nn = size_t(n) * n, N = nn * b;
    std::vector<float> host(nn * k);
    if (std::fread(host.data(), 4, host.size(), fp) != host.size()) return 2;
    Queue ctx(Device("gpu"));
    sycl::queue& q = sycl_queue(ctx);
    auto dev = [&](size_t c) { return sycl::malloc_device<float>(c, q); };
    float *A = dev(N * k), *V = dev(N), *V0 = dev(N), *U = dev(N), *W = dev(N), *G = dev(N), *M = dev(N), *T = dev(N), *w = dev(size_t(n) * b);
    float* st = sycl::malloc_shared<float>(4 * size_t(b), q);
    if (!A || !V || !V0 || !U || !W || !G || !M || !T || !w || !st) { std::puts("no memory"); return 1; }
    for (int s = 0; s < k; s++) {
        q.memcpy(A + s * N, &host[s * nn], nn * 4).wait();
        for (int i = 1; i < b; i++) q.memcpy(A + s * N + i * nn, A + s * N, nn * 4);
        q.wait();
    }
    auto view = [&](float* p) { return MV(p, n, n, n, int(nn), b); };
    const Transpose no = Transpose::NoTrans, tr = Transpose::Trans;
    const size_t bytes = syev_buffer_size(ctx, view(U), Span<float>(w, size_t(n) * b), JobType::EigenVectors, Uplo::Lower);
    std::byte* ws = sycl::malloc_device<std::byte>(bytes, q);
    auto cold = [&](int s, float* out) {
        q.memcpy(out, A + s * N, N * 4);
        syev(ctx, view(out), Span<float>(w, size_t(n) * b), JobType::EigenVectors, Uplo::Lower, Span<std::byte>(ws, bytes));
    };
    // The all-pairs angles, the off-diagonal and orthogonality norms and the Frobenius norm of the angles.
    auto angles = [&] {
        q.parallel_for(sycl::nd_range<1>(size_t(b) * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t m = it.get_group(0), l = it.get_local_id(0);
            const float *g = G + m * nn, *r = M + m * nn;
            float *t = T + m * nn, off = 0, all = 0, ort = 0, ang = 0, dm = 0;
            for (size_t j = l; j < size_t(n); j += 256) dm = sycl::fmax(dm, sycl::fabs(g[j * n + j]));
            dm = sycl::reduce_over_group(it.get_group(), dm, sycl::maximum<float>());
            const float fl = 3e-7f * dm;
            for (size_t e = l; e < nn; e += 256) {
                const size_t j = e / n, i = e % n, f = i * n + j;
                const float h = 0.5f * (g[e] + g[f]), R = (i == j ? 1.f : 0.f) - 0.5f * (r[e] + r[f]);
                const float di = g[i * n + i] / r[i * n + i], dj = g[j * n + j] / r[j * n + j];
                all += h * h;
                ort += R * R;
                if (i == j) { t[e] = 0; continue; }
                const float K = h + R * 0.5f * (di + dj), D = dj - di, a = sycl::fabs(D);
                off += K * K;
                const float sg = D > 0 ? 1.f : D < 0 ? -1.f : i < j ? 1.f : -1.f;
                const float x = (sycl::fabs(K) < fl && a < 4 * fl) ? 0.f : 0.5f * sycl::atan2(2 * K * sg, a);
                t[e] = x;
                ang += x * x;
            }
            auto gr = it.get_group();
            off = sycl::reduce_over_group(gr, off, sycl::plus<float>());
            all = sycl::reduce_over_group(gr, all, sycl::plus<float>());
            ort = sycl::reduce_over_group(gr, ort, sycl::plus<float>());
            ang = sycl::reduce_over_group(gr, ang, sycl::plus<float>());
            if (l == 0) { st[4 * m] = sycl::sqrt(off / all); st[4 * m + 1] = sycl::sqrt(ang); st[4 * m + 2] = sycl::sqrt(ort); }
        });
    };
    auto pass_a = [&](int s) {
        gemm(ctx, view(A + s * N), view(V), view(W), 1.f, 0.f, no, no);
        gemm(ctx, view(V), view(W), view(G), 1.f, 0.f, tr, no);
        gemm(ctx, view(V), view(V), view(M), 1.f, 0.f, tr, no);
        angles();
    };
    auto pass_b = [&](float scale) {
        gemm(ctx, view(T), view(T), view(W), 0.5f * scale * scale, 0.f, no, no);
        q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
            const size_t e = id[0], m = e / nn, c = e % nn, j = c / n, i = c % n;
            const float R = (i == j ? 1.f : 0.f) - 0.5f * (M[e] + M[m * nn + i * n + j]);
            W[e] += scale * T[e] + 0.5f * R;
        });
        q.memcpy(U, V, N * 4);
        gemm(ctx, view(V), view(W), view(U), 1.f, 1.f, no, no);
        std::swap(U, V);
    };
    // 2-norm of item 0's angles on the host: the test only needs the right number of passes, not a kernel for it.
    std::vector<float> th(nn);
    auto norm2 = [&] {
        q.memcpy(th.data(), T, nn * 4).wait();
        std::vector<double> x(n), y(n);
        for (int i = 0; i < n; i++) x[i] = 1 + (i % 7) / 7.;
        double s = 0;
        for (int it = 0; it < 12; it++) {
            double a = 0;
            for (double v : x) a += v * v;
            a = std::sqrt(a);
            if (a == 0) return 0.;
            std::fill(y.begin(), y.end(), 0.);
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) y[i] += th[size_t(j) * n + i] * x[j] / a;
            s = 0;
            for (double v : y) s += v * v;
            s = std::sqrt(s);
            x = y;
        }
        return s;
    };
    auto check = [&](int s, double& res, double& orth) {
        std::vector<float> v(nn), lam(n);
        q.memcpy(v.data(), V + (b - 1) * nn, nn * 4).wait();
        const float* a = &host[s * nn];
        double an = 0, r2 = 0, o2 = 0;
        for (size_t e = 0; e < nn; e++) an += double(a[e]) * a[e];
        for (int j = 0; j < n; j++) {
            std::vector<double> y(n, 0.);
            for (int c = 0; c < n; c++) for (int i = 0; i < n; i++) y[i] += double(a[size_t(c) * n + i]) * v[size_t(j) * n + c];
            double num = 0, den = 0;
            for (int i = 0; i < n; i++) { num += y[i] * v[size_t(j) * n + i]; den += double(v[size_t(j) * n + i]) * v[size_t(j) * n + i]; }
            for (int i = 0; i < n; i++) { const double d = y[i] - num / den * v[size_t(j) * n + i]; r2 += d * d; }
            for (int c = 0; c < n; c++) { double d = c == j ? -1 : 0; for (int i = 0; i < n; i++) d += double(v[size_t(j) * n + i]) * v[size_t(c) * n + i]; o2 += d * d; }
        }
        res = std::sqrt(r2 / an);
        orth = std::sqrt(o2);
    };
    auto median = [&](auto f) {
        std::vector<double> t;
        for (int r = 0; r < reps + 3; r++) { q.wait(); auto a = Clock::now(); f(); q.wait(); if (r > 2) t.push_back(ms(a)); }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    for (int r = 0; r < 12; r++) { cold(r % k, V); q.wait(); }  // settles syev's race
    cold(0, V0); q.wait();
    q.memcpy(V, V0, N * 4).wait();
    for (int r = 0; r < 12; r++) { pass_a(0); pass_b(1.f); q.wait(); }
    printf("n %d batch %d  median ms:\n", n, b);
    printf("  cold syev, first / last matrix  %.3f / %.3f\n", median([&] { cold(0, U); }), median([&] { cold(k - 1, U); }));
    q.memcpy(V, V0, N * 4).wait();
    printf("  gemm %.3f  angles kernel %.3f  first half (3 gemm + angles) %.3f  whole pass %.3f\n",
           median([&] { gemm(ctx, view(A), view(V0), view(W), 1.f, 0.f, no, no); }), median(angles),
           median([&] { pass_a(0); }), median([&] { pass_a(0); pass_b(1.f); }));
    double tw = 0, tc = 0;
    q.memcpy(V, V0, N * 4).wait();
    for (int s = 1; s < k; s++) {
        double best = 1e30, res = 0, orth = 0;
        int p = 0;
        bool bad = false;
        float* keep = V0;
        q.memcpy(keep, V, N * 4).wait();
        for (int r = 0; r < 3; r++) {
            q.memcpy(V, keep, N * 4).wait();
            double t = 0;
            bad = false;
            for (p = 1; p <= 6; p++) {
                auto a = Clock::now();
                pass_a(s);
                q.wait();
                t += ms(a);
                const double nx = norm2() * 1.05;  // not timed, see the README
                if (!(st[0] < 0.03f)) { bad = true; break; }
                a = Clock::now();
                pass_b(float(std::min(1., 0.8 / std::max(nx, 1e-30))));
                q.wait();
                t += ms(a);
                if (st[0] * nx < 1e-7 && st[2] * std::max(nx, double(st[2])) < 3e-7 && nx < 0.9) break;
                if (p == 6) { bad = true; break; }
            }
            best = std::min(best, t);
        }
        const double c = median([&] { cold(s, U); });
        tc += c;
        if (bad) { tw += best + c; cold(s, V); q.wait(); }
        else tw += best;
        check(s, res, orth);
        printf("  step %2d: %s passes %d warm %.3f cold %.3f  residual %.1e orth %.1e\n", s, bad ? "fell back" : "ok", p, best, c, res, orth);
    }
    printf("TOTAL %s batch %d: warm %.2f ms, cold %.2f ms, ratio %.2f\n", argv[1], b, tw, tc, tw / tc);
}
