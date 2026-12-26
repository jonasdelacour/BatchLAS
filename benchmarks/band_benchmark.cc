// SPDX-License-Identifier: MIT
// gbtrf + gbtrs and pbtrf + pbtrs at saturating batch: Args (n, k, nrhs, batch), kl = ku = kd = k.
// evidence: docs/algorithms/band.md
#include <batchlas/util/minibench.hh>
#include <batchlas/blas/functions/gbtrf.hh>
#include <batchlas/blas/functions/pbtrf.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/backend_config.h>
#include <benchmarks/bench_utils.hh>

#include <memory>

using namespace batchlas;

namespace {

void metrics(minibench::State& state, int n, int nrhs, int batch) {
    state.SetMetric("Rows/s (1e9)", 1e-9 * double(batch) * n * nrhs, minibench::Rate);
    state.SetMetric("Time (us) / matrix", (1.0 / batch) * 1e6, minibench::Reciprocal);
}

template <typename Scalar, Backend B>
void BM_GBSV(minibench::State& state) {
    const int n = int(state.range(0)), k = int(state.range(1)), nrhs = int(state.range(2)), batch = int(state.range(3));
    auto q = std::make_shared<Queue>(Device(B == Backend::NETLIB ? "cpu" : "gpu"), B);
    auto pivots = std::make_shared<UnifiedVector<int64_t>>(std::size_t(n) * batch);
    metrics(state, n, nrhs, batch);
    state.SetKernel(q, bench::pristine(Matrix<Scalar>::Random(3 * k + 1, n, false, batch, 7)),
                    bench::pristine(Matrix<Scalar>::Random(n, nrhs, false, batch, 777)),
                    [k, pivots](Queue& qq, const auto& AB, const auto& X) {
                        (void)gbtrf(qq, AB, k, k, pivots->to_span());
                        (void)gbtrs(qq, AB, k, k, pivots->to_span(), X);
                    });
}

template <typename Scalar, Backend B>
void BM_PBSV(minibench::State& state) {
    const int n = int(state.range(0)), k = int(state.range(1)), nrhs = int(state.range(2)), batch = int(state.range(3));
    auto q = std::make_shared<Queue>(Device(B == Backend::NETLIB ? "cpu" : "gpu"), B);
    auto AB = Matrix<Scalar>::Random(k + 1, n, false, batch, 7);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j) AB(0, j, b) = Scalar(3 * k + 2);
    metrics(state, n, nrhs, batch);
    state.SetKernel(q, bench::pristine(AB), bench::pristine(Matrix<Scalar>::Random(n, nrhs, false, batch, 777)),
                    [k](Queue& qq, const auto& A, const auto& X) {
                        (void)pbtrf(qq, A, k);
                        (void)pbtrs(qq, A, k, X);
                    });
}

}  // namespace

template <typename Benchmark>
inline void BandSizes(Benchmark* b) {
    for (int n : {32, 128, 512})
        for (int k : {1, 2, 4, 8, 16, 32})
            for (int bs : {128, 1024, 8192})
                if (k < n) b->Args({n, k, 1, bs});
    for (int k : {2, 8}) b->Args({128, k, 16, 1024});
}

template <typename Benchmark>
inline void BandSizesNetlib(Benchmark* b) {
    for (int k : {2, 16}) b->Args({128, k, 1, 1024});
}

BATCHLAS_REGISTER_BENCHMARK_ALL_TYPES(BM_GBSV, BandSizes);
BATCHLAS_REGISTER_BENCHMARK_ALL_TYPES(BM_PBSV, BandSizes);

MINI_BENCHMARK_MAIN();
