// SPDX-License-Identifier: MIT
#include <batchlas/util/minibench.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/backend_config.h>
#include <benchmarks/bench_utils.hh>

// lanczos is deprecated until 3.0; it stays measured until then.
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
using namespace batchlas;

namespace {

// Symmetric eigenvalue decomposition benchmark
template <typename T, Backend B>
void BM_LANCZOS(minibench::State& state) {
    const size_t m = state.range(0);
    const size_t n = state.range(1);
    const size_t batch = state.range(2);

    auto q = std::make_shared<Queue>(Device(B == Backend::NETLIB ? "cpu" : "gpu"), B);
    auto A = Matrix<T>::TriDiagToeplitz(m, 1.0, 0.5, 0.5, batch);
    auto Acsr = A.template convert_to<MatrixFormat::CSR>();
    UnifiedVector<typename base_type<T>::type> W(n * batch);

    auto V = Matrix<T>::Zeros(n, batch);
    LanczosParams<T> params;
    params.ortho_algorithm = OrthoAlgorithm::CGS2;

    size_t ws_size = lanczos_buffer_size(*q, Acsr, W.to_span(),
                                           JobType::NoEigenVectors, V, params);
    UnifiedVector<std::byte> workspace(ws_size);

    state.SetKernel(q,
                    std::move(Acsr),
                    std::move(W),
                    std::move(workspace),
                    JobType::NoEigenVectors,
                    bench::pristine(V),
                    params,
                        [](Queue& q, auto&&... xs) {
                            return lanczos<B, T, MatrixFormat::CSR>(q, std::forward<decltype(xs)>(xs)...);
                        });
    double flops = 4.0 / 3.0 * static_cast<double>(n) * n * n;
    state.SetMetric("GFLOPS", static_cast<double>(batch) * (1e-9 * flops), minibench::Rate);
    state.SetMetric("Time (µs) / matrix", (1.0 / batch) * 1e6, minibench::Reciprocal);
}

}  // namespace

BATCHLAS_REGISTER_BENCHMARK(BM_LANCZOS, SquareBatchSizes);
MINI_BENCHMARK_MAIN();
