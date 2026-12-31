// Kill test: complex<double> gemm with three real products against four, same 64x64x8 tile.
#include <src/ops/gemm/kernels/gemm_launch.hh>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
using namespace batchlas;
namespace G = batchlas::ops::gemm;
using C = std::complex<double>;
using MV = MatrixView<C, MatrixFormat::Dense>;
constexpr auto N = Transpose::NoTrans, H = Transpose::ConjTrans;

template <Transpose OA, Transpose OB, int K, int Sums>
double once(Queue& q, const MV& a, const MV& b, const MV& c, int reps) {
    const auto t = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
        G::launch_wide64_v2_leg<C, OA, OB, K, true, 64, 64, 2, Sums>(q, a, b, c, C(1, 0), C(0, 0), "three_bench");
    q.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / reps;
}

template <Transpose OA, Transpose OB>
void form(Queue& q, const char* name, const MV& a, const MV& b, const MV& c, int n, int bs, C* cp, std::vector<C>& ref) {
    double best[4] = {1e9, 1e9, 1e9, 1e9}, err[4] = {0, 0, 0, 0};
    const size_t len = size_t(n) * n * std::min(bs, 2);
    const int reps = n <= 128 ? 8 : 3;
    for (int pass = 0; pass < 6; ++pass)
        for (int v0 = 0; v0 < 4; ++v0) {
            const int v = pass % 2 ? 3 - v0 : v0;
            const double t = v == 0   ? once<OA, OB, 8, 0>(q, a, b, c, reps)
                             : v == 1 ? once<OA, OB, 16, 0>(q, a, b, c, reps)
                             : v == 2 ? once<OA, OB, 8, 1>(q, a, b, c, reps)
                                      : once<OA, OB, 8, 2>(q, a, b, c, reps);
            if (pass) best[v] = std::min(best[v], t);
            if (pass == 0) {
                std::vector<C> got(len);
                q->memcpy(got.data(), cp, len * sizeof(C)).wait();
                if (v == 0) ref = got;
                for (size_t i = 0; i < len; ++i) err[v] = std::max(err[v], std::abs(got[i] - ref[i]));
            }
        }
    const double flop = 8.0 * n * n * n * bs;
    std::printf("%s n=%4d batch=%5d  TFLOP/s four:k8 %.3f four:k16 %.3f three:sumA %.3f three:sumAB %.3f | "
                "difference from four:k8 / (n eps): %.2f %.2f %.2f\n",
                name, n, bs, flop / best[0] / 1e12, flop / best[1] / 1e12, flop / best[2] / 1e12, flop / best[3] / 1e12,
                err[1] / (n * 2.2e-16), err[2] / (n * 2.2e-16), err[3] / (n * 2.2e-16));
    std::fflush(stdout);
}

int main() {
    Queue q("gpu");
    std::vector<C> ref;
    for (auto [n, bs] : {std::pair{64, 4096}, {100, 1024}, {128, 1024}, {256, 256}, {500, 128}, {512, 128}}) {
        const size_t total = size_t(n) * n * bs;
        std::vector<C> h(total);
        std::mt19937_64 g(n);
        std::normal_distribution<double> d;
        for (auto& x : h) x = C(d(g), d(g));
        C* a = sycl::malloc_device<C>(total, *q);
        C* b = sycl::malloc_device<C>(total, *q);
        C* c = sycl::malloc_device<C>(total, *q);
        q->memcpy(a, h.data(), total * sizeof(C)).wait();
        std::reverse(h.begin(), h.end());
        q->memcpy(b, h.data(), total * sizeof(C)).wait();
        MV A(a, n, n, n, n * n, bs), B(b, n, n, n, n * n, bs), D(c, n, n, n, n * n, bs);
        form<N, N>(q, "NN", A, B, D, n, bs, c, ref);
        form<N, H>(q, "NC", A, B, D, n, bs, c, ref);
        form<H, N>(q, "CN", A, B, D, n, bs, c, ref);
        sycl::free(a, *q); sycl::free(b, *q); sycl::free(c, *q);
    }
}
