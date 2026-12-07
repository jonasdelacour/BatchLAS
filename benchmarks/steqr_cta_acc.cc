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
void run_steqr_cta(miniacc::State& state, const char* impl_name) {
    miniacc_acc::run_steqr_acc<Real, B>(
        state,
        impl_name,
        [](auto&&... args) { return steqr_cta_buffer_size<Real>(std::forward<decltype(args)>(args)...); },
        [](auto&&... args) { return steqr_cta<B, Real>(std::forward<decltype(args)>(args)...); });
}

template <typename Real, Backend B>
void ACC_STEQR_CTA(miniacc::State& state) {
    run_steqr_cta<Real, B>(state, "steqr_cta");
}

}  // namespace

template <typename Benchmark>
void EigensolverSizesNetlib(Benchmark* b) {
    EigensolverSizes(b);
}

BATCHLAS_REGISTER_ACCURACY(ACC_STEQR_CTA, EigensolverSizes)

MINI_ACC_MAIN();
