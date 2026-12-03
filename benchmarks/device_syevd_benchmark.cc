// SPDX-License-Identifier: MIT
// The stages of device::syev<EigenVectors, Lower, Blocked<32>> as separate kernels on the same
// matrices, and device::stedc against device::steqr on the same tridiagonals (sytrd's d, e of
// those matrices). Args: n, batch, arm:
//   0 syev Blocked, whole       1 sytrd only
//   2 syev Blocked without steqr (Z = I into ormqr, then the sort and copy-out)
//   3 stedc<EigenVectors, Blocked<1>> alone   4 steqr<EigenVectors, Blocked<1>> alone (Z = I)
//   5 syevd Blocked, whole   6, 7 stedc alone with 8- and 16-wide secular partitions (32 is arm 3)
// "Time (ms) / matrix" is the per-problem time Avery's d&c reports.
#include <batchlas/util/minibench.hh>

#include <batchlas/device/lapack.hh>
#include <batchlas/sycl_interop.hh>

#include <benchmarks/bench_utils.hh>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>

using namespace batchlas;

namespace {

namespace dv = batchlas::device;

template <typename Benchmark> inline void DeviceSyevdBenchSizes(Benchmark* b) {
    for (int n : {160, 240, 280, 320})
        for (int arm = 0; arm < 8; ++arm) b->Args({n, 512, arm});
}

using SyevR = dv::routine::syev<JobType::EigenVectors, Uplo::Lower>;
template <class T> using SyevL = dv::launch<SyevR, dv::tier::Blocked<32>, T>;
template <class T> using StedcL = dv::launch<dv::routine::stedc<JobType::EigenVectors>, dv::tier::Blocked<1>, T>;
template <class T> using SyevdL = dv::launch<dv::routine::syevd<JobType::EigenVectors, Uplo::Lower>, dv::tier::Blocked<32>, T>;
template <class T> using SteqrL = dv::launch<dv::routine::steqr<JobType::EigenVectors>, dv::tier::Blocked<1>, T>;

// syev_blocked_run's body (real, Lower) up to arm: 1 stops after sytrd, 2 runs all but steqr.
// With dout/eout set, sytrd's tridiagonal is copied out (the tridiagonals of arms 3 and 4).
template <int Arm, class T>
BATCHLAS_DEVICE_INLINE void stages(const dv::WorkGroup<256, 32>& ex, const dv::l3::Global<T>& a, T* W, const dv::Workspace& ws, T* dout,
                                   T* eout) {
    const int n = a.m, nm1 = n - 1, lda = a.ld;
    const dv::detail::syev_blocked_plan<true, 32, T> plan(n);
    T* const dp = dv::carve_global(ws, plan.d);
    T* const ep = dv::carve_global(ws, plan.e);
    T* const tp = dv::carve_global(ws, plan.tau);
    T* const zp = dv::carve_global(ws, plan.z);
    int* const rk = dv::carve_global(ws, plan.rank);
    const dv::Workspace sub{dv::carve_local(ws, plan.sub_l), dv::carve_global(ws, plan.sub_g)};
    (void)dv::sytrd<Uplo::Lower, dv::tier::Blocked<32>>(ex, dv::mat(a.p, n, n, lda), dv::vec(dp, n), dv::vec(ep, nm1), dv::vec(tp, nm1), sub);
    ex.barrier(dv::Mem::Global);
    if (dout) {
        dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
            dout[i] = dp[i];
            if (i < nm1) eout[i] = ep[i];
        });
    }
    if constexpr (Arm == 2) {
        const auto z = dv::mat(zp, n, n, n);
        for (int j = 0; j < n; ++j) dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { z(i, j) = i == j ? T(1) : T(0); });
        ex.barrier(dv::Mem::Global);
        if (n > 1)
            (void)dv::ormqr<Side::Left, Transpose::NoTrans, dv::detail::ormqr_tier<T>>(ex, dv::mat(a.p + 1, nm1, nm1, lda), dv::vec(tp, nm1),
                                                                                       dv::mat(zp + 1, nm1, n, n), sub);
        ex.barrier(dv::Mem::Global);
        dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
            const T wi = dp[i];
            int r = 0;
            for (int k = 0; k < n; ++k) r += (dp[k] < wi || (dp[k] == wi && k < i)) ? 1 : 0;
            rk[i] = r;
        });
        ex.barrier(dv::Mem::Global);
        dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { W[rk[i]] = dp[i]; });
        for (int j = 0; j < n; ++j) {
            const int dst = rk[j];
            dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { a(i, dst) = z(i, j); });
        }
        ex.barrier(dv::Mem::Global);
    }
}

template <int Arm, class T> sycl::event launch_stages(sycl::queue sq, T* a, int ld, long stride, T* w, std::byte* gws, int n, int batch, T* d0, T* e0) {
    using L = SyevL<T>;
    const auto sz = L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            const auto ws = L::workspace(it, slm, gws, sz);
            const dv::l3::Global<T> g{a + s.b * stride, ld, n, n};
            if constexpr (Arm == 0) {
                (void)dv::syev<JobType::EigenVectors, Uplo::Lower, dv::tier::Blocked<32>>(ex, dv::mat(g.p, n, n, ld), dv::vec(w + long(s.b) * n, n), ws,
                                                                                          dv::SyevOptions<T>{});
            } else {
                stages<Arm, T>(ex, g, w + long(s.b) * n, ws, d0 ? d0 + long(s.b) * n : nullptr, e0 ? e0 + long(s.b) * n : nullptr);
            }
        });
    });
}

template <class T> sycl::event launch_syevd(sycl::queue sq, T* a, int ld, long stride, T* w, std::byte* gws, int n, int batch) {
    using L = SyevdL<T>;
    const auto sz = L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            (void)dv::syevd<JobType::EigenVectors, Uplo::Lower, dv::tier::Blocked<32>>(ex, dv::mat(a + s.b * stride, n, n, ld), dv::vec(w + long(s.b) * n, n),
                                                                                       L::workspace(it, slm, gws, sz));
        });
    });
}

// P: the secular partition width (dv::detail::part_size is the public op's).
template <int P, class T> sycl::event launch_stedc(sycl::queue sq, const T* d0, const T* e0, T* w, T* z, std::byte* gws, int n, int batch) {
    using L = StedcL<T>;
    const auto sz = L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            const long b = s.b;
            const auto L0 = dv::detail::dc_layout<T>(n, false);
            (void)dv::detail::dc_run<P>(ex, dv::vec(d0 + b * n, n), dv::vec(e0 + b * n, n - 1), dv::vec(w + b * n, n), dv::l3::Global<T>{z + b * n * n, n, n, n},
                                        dv::detail::ptrs(L::workspace(it, slm, gws, sz), L0), 50);
        });
    });
}

// The tridiagonal is copied into (dw, ew) first: steqr overwrites d and e.
template <class T> sycl::event launch_steqr(sycl::queue sq, const T* d0, const T* e0, T* dw, T* ew, T* z, std::byte* gws, int n, int batch) {
    using L = SteqrL<T>;
    const auto sz = L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            const long b = s.b;
            T* const d = dw + b * n;
            T* const e = ew + b * n;
            const auto zm = dv::mat(z + b * n * n, n, n, n);
            dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
                d[i] = d0[b * n + i];
                if (i < n - 1) e[i] = e0[b * n + i];
            });
            for (int j = 0; j < n; ++j) dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { zm(i, j) = i == j ? T(1) : T(0); });
            ex.barrier(dv::Mem::Global);
            (void)dv::steqr<JobType::EigenVectors, dv::tier::Blocked<1>>(ex, dv::vec(d, n), dv::vec(e, n - 1), zm, L::workspace(it, slm, gws, sz),
                                                                        dv::SteqrOptions{400});
        });
    });
}

template <typename T, Backend B> void BM_DEVICE_SYEVD_STAGES(minibench::State& state) {
    const int n = static_cast<int>(state.range(0));
    const int batch = static_cast<int>(state.range(1));
    const int arm = static_cast<int>(state.range(2));

    auto q = std::make_shared<Queue>(Device("gpu"), B, /*in_order=*/true);
    sycl::queue& sq = sycl_queue(*q);
    auto A = Matrix<T>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/2026);
    const int ld = A.ld();
    const long stride = A.stride();

    std::size_t gbytes = SyevL<T>::buffer_size(n).global_bytes;
    gbytes = std::max(gbytes, StedcL<T>::buffer_size(n).global_bytes);
    gbytes = std::max(gbytes, SteqrL<T>::buffer_size(n).global_bytes);
    gbytes = std::max(gbytes, SyevdL<T>::buffer_size(n).global_bytes);
    const std::size_t un = std::size_t(n), ub = std::size_t(batch);
    std::byte* gws = sycl::malloc_device<std::byte>(std::max<std::size_t>(gbytes, 16) * ub, sq);
    T* w = sycl::malloc_device<T>(un * ub, sq);
    T* d0 = sycl::malloc_device<T>(un * ub, sq);
    T* e0 = sycl::malloc_device<T>(un * ub, sq);
    T* dw = sycl::malloc_device<T>(un * ub, sq);
    T* ew = sycl::malloc_device<T>(un * ub, sq);
    T* z = sycl::malloc_device<T>(un * un * ub, sq);
    std::shared_ptr<void> guard(nullptr, [=, sqc = sq](void*) mutable {
        for (void* p : {static_cast<void*>(gws), static_cast<void*>(w), static_cast<void*>(d0), static_cast<void*>(e0), static_cast<void*>(dw),
                        static_cast<void*>(ew), static_cast<void*>(z)})
            sycl::free(p, sqc);
    });

    // The tridiagonals of these matrices, once, on a scratch copy (sytrd overwrites A).
    {
        T* a1 = sycl::malloc_device<T>(std::size_t(stride) * ub, sq);
        sq.copy(A.data_ptr(), a1, std::size_t(stride) * ub).wait();
        launch_stages<1, T>(sq, a1, ld, stride, w, gws, n, batch, d0, e0);
        sq.wait_and_throw();
        sycl::free(a1, sq);
    }

    // Raw submissions bypass the Queue's event chain, so each run times its own launch: the
    // pristine copy first (untimed), then the kernel's profiling interval, or the host wait.
    T* a0 = sycl::malloc_device<T>(std::size_t(stride) * ub, sq);
    T* a = sycl::malloc_device<T>(std::size_t(stride) * ub, sq);
    sq.copy(A.data_ptr(), a0, std::size_t(stride) * ub).wait();
    std::shared_ptr<void> guard_a(nullptr, [a0, a, sqc = sq](void*) mutable {
        sycl::free(a0, sqc);
        sycl::free(a, sqc);
    });
    auto once = [=]() mutable -> double {
        (void)guard;
        (void)guard_a;
        (void)q;  // the Queue outlives the runs
        sq.copy(a0, a, std::size_t(stride) * ub).wait();
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event ev;
        switch (arm) {
            case 0: ev = launch_stages<0, T>(sq, a, ld, stride, w, gws, n, batch, nullptr, nullptr); break;
            case 1: ev = launch_stages<1, T>(sq, a, ld, stride, w, gws, n, batch, nullptr, nullptr); break;
            case 2: ev = launch_stages<2, T>(sq, a, ld, stride, w, gws, n, batch, nullptr, nullptr); break;
            case 3: ev = launch_stedc<dv::detail::part_size, T>(sq, d0, e0, w, z, gws, n, batch); break;
            case 4: ev = launch_steqr<T>(sq, d0, e0, dw, ew, z, gws, n, batch); break;
            case 5: ev = launch_syevd<T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 6: ev = launch_stedc<8, T>(sq, d0, e0, w, z, gws, n, batch); break;
            default: ev = launch_stedc<16, T>(sq, d0, e0, w, z, gws, n, batch); break;
        }
        ev.wait_and_throw();
        const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        try {
            const auto b = ev.template get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto e = ev.template get_profiling_info<sycl::info::event_profiling::command_end>();
            if (e > b) return double(e - b) * 1e-6;
        } catch (const sycl::exception&) {
        }
        return host_ms;
    };
    state.SetKernel(std::function<void()>([once]() mutable { (void)once(); }));
    state.SetTimedKernelMs(std::function<double()>(once));
    state.SetMetric("Time (ms) / matrix", (1.0 / batch) * 1e3, minibench::Reciprocal);
}

}  // namespace

#if BATCHLAS_HAS_CUDA_BACKEND
BATCHLAS_BENCH_CUDA(BM_DEVICE_SYEVD_STAGES, DeviceSyevdBenchSizes);
#endif

MINI_BENCHMARK_MAIN();
