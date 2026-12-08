// SPDX-License-Identifier: MIT
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/extra.hh>
#include <batchlas/blas/linalg.hh>
#include <batchlas/util/miniacc.hh>

#include <benchmarks/acc_utils.hh>
#include <benchmarks/miniacc_accuracy_common.hh>

#include <utility>

using namespace batchlas;

namespace {

template <typename Benchmark>
void EigensolverSizes(Benchmark* b) {
    for (double n : {16.0, 32.0, 64.0}) b->Args({n});
}

template <typename Real, Backend B>
void run_steqr(miniacc::State& state) {
    miniacc_acc::run_steqr_acc<Real, B>(
        state,
        "steqr",
        [](auto&&... args) { return steqr_buffer_size<Real>(std::forward<decltype(args)>(args)...); },
        [](auto&&... args) { return steqr<B, Real>(std::forward<decltype(args)>(args)...); });
}

template <typename Real, Backend B>
void ACC_STEQR(miniacc::State& state) {
    run_steqr<Real, B>(state);
}

}  // namespace

template <typename Benchmark>
void EigensolverSizesNetlib(Benchmark* b) {
    EigensolverSizes(b);
}

BATCHLAS_REGISTER_ACCURACY(ACC_STEQR, EigensolverSizes)

MINI_ACC_MAIN();
