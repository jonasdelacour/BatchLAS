// SPDX-License-Identifier: MIT
// The stages of device::syev<EigenVectors, Lower, Blocked<32>> as separate kernels on the same
// matrices, and device::stedc against device::steqr on the same tridiagonals (sytrd's d, e of
// those matrices). Args: n, batch, arm, input (0 random, 1 graded +-1e-6 .. 1e6, 2 multiplicity
// 8, 3 random with real entries; 1-3 as H2 H1 D H1 H2 or real, 64 distinct items over the batch):
//   0 syev Blocked, whole       1 sytrd only
//   2 syev Blocked without steqr (Z = I into ormqr, then the sort and copy-out)
//   3 stedc<EigenVectors, Blocked<1>> alone   4 steqr<EigenVectors, Blocked<1>> alone (Z = I)
//   5 syevd Blocked, whole   6, 7 stedc alone with 8- and 16-wide secular partitions (32 is arm 3)
//   8 syevd's driver with a Z = I step (sytrd, the lift, ormqr, the sort and copy-out)
//   9 syevd values only   10 syev values only   11 the complex lift alone (Z := S Zr)
//   12 the values-only driver with stedc<NoEigenVectors> in place of steqr
// Arms 2, 3, 4, 6, 7 are real only, 11 complex only.
// "Time (ms) / matrix" is the per-problem time Avery's d&c reports.
#include <batchlas/util/minibench.hh>

#include <batchlas/device/lapack.hh>
#include <batchlas/sycl_interop.hh>

#include <benchmarks/bench_utils.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace batchlas;

namespace {

namespace dv = batchlas::device;

template <typename Benchmark> inline void DeviceSyevdBenchSizes(Benchmark* b) {
    for (int n : {160, 240, 280, 320})
        for (int arm = 0; arm < 8; ++arm) b->Args({n, 512, arm, 0});
}

using SyevR = dv::routine::syev<JobType::EigenVectors, Uplo::Lower>;
template <class T> using SyevL = dv::launch<SyevR, dv::tier::Blocked<32>, T>;
template <class T> using StedcL = dv::launch<dv::routine::stedc<JobType::EigenVectors>, dv::tier::Blocked<1>, T>;
template <class T> using SyevdL = dv::launch<dv::routine::syevd<JobType::EigenVectors, Uplo::Lower>, dv::tier::Blocked<32>, T>;
template <class T> using SteqrL = dv::launch<dv::routine::steqr<JobType::EigenVectors>, dv::tier::Blocked<1>, T>;
template <JobType J, class T> using SyevdJL = dv::launch<dv::routine::syevd<J, Uplo::Lower>, dv::tier::Blocked<32>, T>;
template <JobType J, class T> using SyevJL = dv::launch<dv::routine::syev<J, Uplo::Lower>, dv::tier::Blocked<32>, T>;
template <class T> constexpr bool kCplx = dv::is_complex_v<T>;

// syevd's step with the solve taken out: Z = I (a real Z for complex T, lifted by the driver), so
// the driver times sytrd, the lift, ormqr and the copy-out on syevd's workspace plan.
template <class R> struct IdentityStep {
    static constexpr bool real_z = true;
    static constexpr dv::WorkspaceSize buffer_size(int n) { return dv::detail::StedcStep<R>::buffer_size(n); }
    template <int WG, class D, class E, class Z>
    BATCHLAS_DEVICE_INLINE int run(const dv::WorkGroup<WG>& ex, const D& d, const E&, const Z& z, const dv::Workspace&) const {
        using S = std::remove_cv_t<typename Z::value_type>;
        for (int j = 0; j < d.size(); ++j) dv::for_each_owned(ex, d.size(), [&](int i) BATCHLAS_DEVICE_BODY { z(i, j) = i == j ? S(1) : S(0); });
        ex.barrier(dv::Mem::Global);
        return 0;
    }
};

// The values-only driver with stedc<NoEigenVectors> (its Z in the workspace) in place of steqr.
template <class R> struct StedcValuesStep {
    static constexpr bool real_z = false;
    static constexpr dv::WorkspaceSize buffer_size(int n) {
        return dv::buffer_size<dv::routine::stedc<JobType::NoEigenVectors>, dv::tier::Blocked<1>, R>(n);
    }
    template <int WG, class D, class E, class Z>
    BATCHLAS_DEVICE_INLINE int run(const dv::WorkGroup<WG>& ex, const D& d, const E& e, const Z&, const dv::Workspace& ws) const {
        return dv::stedc<JobType::NoEigenVectors, dv::tier::Blocked<1>>(ex, d, e, d, ws, dv::StedcOptions<R>{50});
    }
};

// Host input of kind 1 (graded) or 2 (multiplicity 8): H2 H1 D H1 H2, H = I - 2 u u^H / u^H u
// with complex u for complex T. Column-major, ld n, in double.
// Kind 3: a random real symmetric matrix in T, so complex T runs real tridiagonals of the same law.
template <class T> std::vector<std::complex<double>> spectral_matrix(int kind, int n, std::uint64_t seed) {
    std::vector<std::complex<double>> m(std::size_t(n) * n, 0.0), u(n), mu(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    if (kind == 3) {
        for (int c = 0; c < n; ++c)
            for (int r = c; r < n; ++r) m[r + std::size_t(c) * n] = m[c + std::size_t(r) * n] = uni(rng);
        return m;
    }
    for (int i = 0; i < n; ++i)
        m[i + std::size_t(i) * n] = kind == 1 ? (i % 2 ? -1.0 : 1.0) * std::pow(10.0, n > 1 ? -6.0 + 12.0 * i / (n - 1) : 0.0)
                                              : double(i % std::max(1, n / 8)) - double(n / 16);
    for (int h = 0; h < 2; ++h) {
        double uu = 0, umu = 0;
        for (int i = 0; i < n; ++i) {
            u[i] = kCplx<T> ? std::complex<double>(uni(rng), uni(rng)) : std::complex<double>(uni(rng), 0.0);
            uu += std::norm(u[i]);
        }
        for (int r = 0; r < n; ++r) {
            mu[r] = 0;
            for (int c = 0; c < n; ++c) mu[r] += m[r + std::size_t(c) * n] * u[c];
        }
        for (int r = 0; r < n; ++r) umu += (std::conj(u[r]) * mu[r]).real();
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
                m[r + std::size_t(c) * n] += (4.0 * umu / uu * u[r] * std::conj(u[c]) - 2.0 * (u[r] * std::conj(mu[c]) + mu[r] * std::conj(u[c]))) / uu;
    }
    for (int i = 0; i < n; ++i) m[i + std::size_t(i) * n] = m[i + std::size_t(i) * n].real();
    return m;
}

// syev_blocked_run's body (real, Lower) up to arm: 1 stops after sytrd, 2 runs all but steqr.
// With dout/eout set, sytrd's tridiagonal is copied out (the tridiagonals of arms 3 and 4).
template <int Arm, class T>
BATCHLAS_DEVICE_INLINE void stages(const dv::WorkGroup<256, 32>& ex, const dv::l3::Global<T>& a, dv::real_t<T>* W, const dv::Workspace& ws, T* dout,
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

template <int Arm, class T> sycl::event launch_stages(sycl::queue sq, T* a, int ld, long stride, dv::real_t<T>* w, std::byte* gws, int n, int batch, T* d0, T* e0) {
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

template <JobType J, bool D, class T> sycl::event launch_whole(sycl::queue sq, T* a, int ld, long stride, dv::real_t<T>* w, std::byte* gws, int n, int batch) {
    using L = std::conditional_t<D, SyevdJL<J, T>, SyevJL<J, T>>;
    const auto sz = L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            const auto A = dv::mat(a + s.b * stride, n, n, ld);
            const auto W = dv::vec(w + long(s.b) * n, n);
            if constexpr (D) (void)dv::syevd<J, Uplo::Lower, dv::tier::Blocked<32>>(ex, A, W, L::workspace(it, slm, gws, sz));
            else (void)dv::syev<J, Uplo::Lower, dv::tier::Blocked<32>>(ex, A, W, L::workspace(it, slm, gws, sz));
        });
    });
}

// Mode 0 (arm 8): syevd's driver around IdentityStep; 1 (arm 11): its lift loop alone on syevd's
// plan; 2 (arm 12): the values-only driver around StedcValuesStep.
template <class T> dv::WorkspaceSize values_stedc_size(int n) {
    return dv::detail::syev_blocked_plan<false, 32, T, StedcValuesStep<dv::real_t<T>>>(n).plan.size();
}
template <int Mode, class T> sycl::event launch_driver(sycl::queue sq, T* a, int ld, long stride, dv::real_t<T>* w, std::byte* gws, int n, int batch) {
    using L = SyevdL<T>;
    using Re = dv::real_t<T>;
    const auto sz = Mode == 2 ? values_stedc_size<T>(n) : L::buffer_size(n);
    return sq.submit([&](sycl::handler& h) {
        auto slm = dv::local_workspace<L>(h, sz);
        h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
            const auto ex = L::exec(it);
            const auto s = L::slot(it, batch);
            const auto ws = L::workspace(it, slm, gws, sz);
            const dv::l3::Global<T> g{a + s.b * stride, ld, n, n};
            if constexpr (Mode == 0) {
                (void)dv::detail::syev_blocked_run<true, Uplo::Lower, 32>(ex, g, dv::vec(w + long(s.b) * n, n), ws, IdentityStep<Re>{});
            } else if constexpr (Mode == 2) {
                (void)dv::detail::syev_blocked_run<false, Uplo::Lower, 32>(ex, g, dv::vec(w + long(s.b) * n, n), ws, StedcValuesStep<Re>{});
            } else {
                const dv::detail::syev_blocked_plan<true, 32, T, dv::detail::StedcStep<Re>> plan(n);
                const T* const sp = dv::carve_global(ws, plan.s);
                const Re* const zrp = dv::carve_global(ws, plan.zr);
                const auto z = dv::mat(dv::carve_global(ws, plan.z), n, n, n);
                for (int j = 0; j < n; ++j)
                    dv::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { z(i, j) = sp[i] * T(zrp[i + static_cast<std::ptrdiff_t>(j) * n]); });
                ex.barrier(dv::Mem::Global);
            }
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
    using Re = dv::real_t<T>;
    const int n = static_cast<int>(state.range(0));
    const int batch = static_cast<int>(state.range(1));
    const int arm = static_cast<int>(state.range(2));
    const int kind = static_cast<int>(state.range(3));
    const bool real_arm = arm == 2 || arm == 3 || arm == 4 || arm == 6 || arm == 7;
    if ((kCplx<T> && real_arm) || (!kCplx<T> && arm == 11) || arm < 0 || arm > 12 || kind < 0 || kind > 3)
        throw std::invalid_argument("device_syevd_benchmark: arm " + std::to_string(arm) + " / input " + std::to_string(kind) + " not for this type");

    auto q = std::make_shared<Queue>(Device("gpu"), B, /*in_order=*/true);
    sycl::queue& sq = sycl_queue(*q);
    auto A = Matrix<T>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/2026);
    const int ld = A.ld();
    const long stride = A.stride();
    if (kind != 0) {
        constexpr int kDistinct = 64;
        std::vector<T> h(std::size_t(ld) * n);
        for (int k = 0; k < std::min(kDistinct, batch); ++k) {
            const auto m = spectral_matrix<T>(kind, n, 2026 + k);
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r) {
                    const auto x = m[r + std::size_t(c) * n];
                    if constexpr (kCplx<T>) h[r + std::size_t(c) * ld] = T(Re(x.real()), Re(x.imag()));
                    else h[r + std::size_t(c) * ld] = T(x.real());
                }
            for (int b = k; b < batch; b += kDistinct) sq.copy(h.data(), A.data_ptr() + long(b) * stride, h.size()).wait();
        }
    }

    std::size_t gbytes = SyevL<T>::buffer_size(n).global_bytes;
    gbytes = std::max(gbytes, SyevdL<T>::buffer_size(n).global_bytes);
    gbytes = std::max(gbytes, SyevJL<JobType::NoEigenVectors, T>::buffer_size(n).global_bytes);
    gbytes = std::max(gbytes, values_stedc_size<T>(n).global_bytes);
    if constexpr (!kCplx<T>) {
        gbytes = std::max(gbytes, StedcL<T>::buffer_size(n).global_bytes);
        gbytes = std::max(gbytes, SteqrL<T>::buffer_size(n).global_bytes);
    }
    const std::size_t un = std::size_t(n), ub = std::size_t(batch);
    std::byte* gws = sycl::malloc_device<std::byte>(std::max<std::size_t>(gbytes, 16) * ub, sq);
    sq.memset(gws, 0, std::max<std::size_t>(gbytes, 16) * ub).wait();
    Re* w = sycl::malloc_device<Re>(un * ub, sq);
    // The tridiagonals and the steqr scratch of the real arms 3, 4, 6, 7.
    const std::size_t tn = kCplx<T> ? 1 : un * ub;
    T* d0 = sycl::malloc_device<T>(tn, sq);
    T* e0 = sycl::malloc_device<T>(tn, sq);
    T* dw = sycl::malloc_device<T>(tn, sq);
    T* ew = sycl::malloc_device<T>(tn, sq);
    T* z = sycl::malloc_device<T>(kCplx<T> ? 1 : un * un * ub, sq);
    std::shared_ptr<void> guard(nullptr, [=, sqc = sq](void*) mutable {
        for (void* p : {static_cast<void*>(gws), static_cast<void*>(w), static_cast<void*>(d0), static_cast<void*>(e0), static_cast<void*>(dw),
                        static_cast<void*>(ew), static_cast<void*>(z)})
            sycl::free(p, sqc);
    });

    // The tridiagonals of these matrices, once, on a scratch copy (sytrd overwrites A).
    if constexpr (!kCplx<T>) {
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
        constexpr JobType kV = JobType::EigenVectors, kN = JobType::NoEigenVectors;
        switch (arm) {
            case 0: ev = launch_whole<kV, false, T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 1: ev = launch_stages<1, T>(sq, a, ld, stride, w, gws, n, batch, nullptr, nullptr); break;
            case 5: ev = launch_whole<kV, true, T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 8: ev = launch_driver<0, T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 9: ev = launch_whole<kN, true, T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 10: ev = launch_whole<kN, false, T>(sq, a, ld, stride, w, gws, n, batch); break;
            case 12: ev = launch_driver<2, T>(sq, a, ld, stride, w, gws, n, batch); break;
            default:
                if constexpr (kCplx<T>) {
                    ev = launch_driver<1, T>(sq, a, ld, stride, w, gws, n, batch);
                } else {
                    switch (arm) {
                        case 2: ev = launch_stages<2, T>(sq, a, ld, stride, w, gws, n, batch, nullptr, nullptr); break;
                        case 3: ev = launch_stedc<dv::detail::part_size, T>(sq, d0, e0, w, z, gws, n, batch); break;
                        case 4: ev = launch_steqr<T>(sq, d0, e0, dw, ew, z, gws, n, batch); break;
                        case 6: ev = launch_stedc<8, T>(sq, d0, e0, w, z, gws, n, batch); break;
                        default: ev = launch_stedc<16, T>(sq, d0, e0, w, z, gws, n, batch); break;
                    }
                }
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
BATCHLAS_BENCH_CUDA_ALL_TYPES(BM_DEVICE_SYEVD_STAGES, DeviceSyevdBenchSizes);
#endif

MINI_BENCHMARK_MAIN();
