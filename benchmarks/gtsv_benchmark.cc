// SPDX-License-Identifier: MIT
// gtsv and pttrf + pttrs at saturating batch: Args (n, nrhs, batch, interleaved). Interleaved applies
// to the diagonals and, at nrhs 1, to the right-hand side. evidence: docs/algorithms/gtsv.md
#include <batchlas/util/minibench.hh>
#include <batchlas/blas/functions/gtsv.hh>
#include <batchlas/blas/functions/pttrf.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/backend_config.h>
#include <benchmarks/bench_utils.hh>

#include <algorithm>
#include <memory>

using namespace batchlas;

namespace {

template <typename T>
Vector<T> diagonal(int n, int batch, bool interleaved, T shift) {
    auto v = interleaved ? Vector<T>::random(n, batch, Stride{1}, Inc{batch}) : Vector<T>::random(n, batch);
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < n; ++i) v(i, b) += shift;
    return v;
}

void metrics(minibench::State& state, int n, int nrhs, int batch) {
    state.SetMetric("Rows/s (1e9)", 1e-9 * double(batch) * n * nrhs, minibench::Rate);
    state.SetMetric("Time (us) / matrix", (1.0 / batch) * 1e6, minibench::Reciprocal);
}

template <typename Scalar, Backend B>
void BM_GTSV(minibench::State& state) {
    const int n = int(state.range(0)), nrhs = int(state.range(1)), batch = int(state.range(2));
    const bool il = state.range(3) != 0;
    auto q = std::make_shared<Queue>(Device(B == Backend::NETLIB ? "cpu" : "gpu"), B);
    auto dl = diagonal<Scalar>(n, batch, il, Scalar(0)), d = diagonal<Scalar>(n, batch, il, Scalar(0));
    auto du = diagonal<Scalar>(n, batch, il, Scalar(0));
    metrics(state, n, nrhs, batch);
    if (il) {
        auto b = diagonal<Scalar>(n, batch, il, Scalar(0));
        state.SetKernel(q, bench::pristine(dl), bench::pristine(d), bench::pristine(du), bench::pristine(b),
                        [](Queue& qq, auto&&... xs) { (void)gtsv(qq, std::forward<decltype(xs)>(xs)...); });
    } else {
        auto X = Matrix<Scalar>::Random(n, nrhs, false, batch, 777);
        state.SetKernel(q, bench::pristine(dl), bench::pristine(d), bench::pristine(du), bench::pristine(X),
                        [](Queue& qq, auto&&... xs) { (void)gtsv(qq, std::forward<decltype(xs)>(xs)...); });
    }
}

template <typename Scalar, Backend B>
void BM_PTSV(minibench::State& state) {
    const int n = int(state.range(0)), nrhs = int(state.range(1)), batch = int(state.range(2));
    const bool il = state.range(3) != 0;
    auto q = std::make_shared<Queue>(Device(B == Backend::NETLIB ? "cpu" : "gpu"), B);
    using Real = typename base_type<Scalar>::type;
    auto d = diagonal<Real>(n, batch, il, Real(5));
    auto e = diagonal<Scalar>(n, batch, il, Scalar(0));
    metrics(state, n, nrhs, batch);
    auto solve = [](Queue& qq, const auto& dv, const auto& ev, const auto& bv) {
        (void)pttrf(qq, dv, ev);
        (void)pttrs(qq, dv, ev, bv);
    };
    if (il) state.SetKernel(q, bench::pristine(d), bench::pristine(e), bench::pristine(diagonal<Scalar>(n, batch, il, Scalar(0))), solve);
    else state.SetKernel(q, bench::pristine(d), bench::pristine(e), bench::pristine(Matrix<Scalar>::Random(n, nrhs, false, batch, 777)), solve);
}

}  // namespace

template <typename Benchmark>
inline void GtsvSizes(Benchmark* b) {
    for (int n : {8, 32, 64, 128, 512, 2048})
        for (int bs : {128, 1024, 8192, 65536}) {
            if (std::int64_t(n) * bs > (std::int64_t(1) << 25)) continue;
            b->Args({n, 1, bs, 0});
            b->Args({n, 1, bs, 1});
            if (n <= 128 && bs <= 8192) b->Args({n, 16, bs, 0});
        }
}

template <typename Benchmark>
inline void GtsvSizesNetlib(Benchmark* b) {
    for (int n : {32, 512})
        for (int il : {0, 1}) b->Args({n, 1, 1024, il});
}

BATCHLAS_REGISTER_BENCHMARK_ALL_TYPES(BM_GTSV, GtsvSizes);
BATCHLAS_REGISTER_BENCHMARK_ALL_TYPES(BM_PTSV, GtsvSizes);

MINI_BENCHMARK_MAIN();
