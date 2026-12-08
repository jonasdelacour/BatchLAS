// SPDX-License-Identifier: MIT
// sytrf_sytrs.cc with frame.hh's helpers in the same user kernel: A X = B for a batch of n x n
// symmetric indefinite matrices, any n, by sytrf then sytrs in one kernel. with_tier walks
// sytrf's tiers (Cta<32> up to n = 32, then Blocked<1>; sytrs offers both on the same executor).
// The two routines size their workspace at different extents, sytrf at n and sytrs at n and nrhs:
// launch_set::buffer_size takes each as sized<Routine>(extents...) and returns their max_size (the
// private `larger` of sytrf_sytrs.cc). Neither routine takes a dead-slot flag; k.run passes the
// workspace alone. float, and double where the device has fp64. Exit 0 when every info is 0 and
// every max |A X - B| / (n max|A| max|X|) is small, else 1.
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace batchlas;
using Sytrf = device::routine::sytrf<Uplo::Lower>;
using Sytrs = device::routine::sytrs<Uplo::Lower>;

template <class T> int run(sycl::queue& q, const char* type, int n, int nrhs, int batch) {
    const int lda = n + 3, ldb = n + 1;  // padded leading dimensions
    const long sa = long(lda) * n, sb = long(ldb) * nrhs;
    std::vector<T> ha(std::size_t(sa) * batch, T(0)), hb(std::size_t(sb) * batch, T(0));
    for (int b = 0; b < batch; ++b) {  // zeros on every third diagonal entry force 2 x 2 pivots
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                ha[b * sa + j * lda + i] = i == j ? T(i % 3 == 0 ? 0 : (i % 2 ? 4 : -4))
                                                  : T(int(((i + j) * 5 + std::abs(i - j) * 3 + b) % 11) - 5) / T(5);
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[b * sb + j * ldb + i] = T(1 + (i * 7 + j * 3 + b) % 11) / T(11);
    }
    T* const a = sycl::malloc_device<T>(ha.size(), q);
    T* const x = sycl::malloc_device<T>(hb.size(), q);  // B in, X out
    int* const ipiv = sycl::malloc_device<int>(std::size_t(n) * batch, q);
    int* const info = sycl::malloc_device<int>(batch, q);
    q.copy(ha.data(), a, ha.size()).wait();
    q.copy(hb.data(), x, hb.size()).wait();

    const char* tier = "";
    // [easy-sytrs] begin
    device::with_tier<Sytrf, T>(q.get_device(), n, [&]<class Tier>(Tier) {
        tier = device::tier_name<Tier>();
        using Set = device::launch_set<Tier, T, Sytrf, Sytrs>;
        // Branching on r around k.run is safe only on a tier without dead slots, one matrix per
        // work-group: neither routine takes live, so none of sytrf's tiers is packed.
        static_assert(Set::per_group == 1);
        const auto sz = Set::buffer_size(device::sized<Sytrf>(n), device::sized<Sytrs>(n, nrhs));
        const std::size_t gbytes = sz.global_bytes * batch;
        auto* gws = gbytes ? sycl::malloc_device<std::byte>(gbytes, q) : nullptr;
        q.submit([&](sycl::handler& h) {
             const auto slm = Set::local_workspace(h, sz);
             h.parallel_for(Set::nd_range(batch),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Set::sg_size) {  // [=], never [&]
                 const auto k = device::frame<Set>(it, batch, slm, gws, sz);
                 const auto A = device::mat(a + k.b * sa, n, n, lda);  // the lower triangle is read
                 const auto P = device::vec(ipiv + k.b * n, n);
                 const auto B = device::mat(x + k.b * sb, n, nrhs, ldb);
                 int r = k.run(Sytrf{}, A, P);
                 if (r == 0) r = k.run(Sytrs{}, A, P, B);
                 k.store_info(info, r);
             });
         }).wait_and_throw();
        if (gws) sycl::free(gws, q);
    });
    // [easy-sytrs] end

    std::vector<T> hx(hb.size());
    std::vector<int> hinfo(batch);
    q.copy(x, hx.data(), hx.size()).wait();
    q.copy(info, hinfo.data(), batch).wait();
    for (void* ptr : {static_cast<void*>(a), static_cast<void*>(x), static_cast<void*>(ipiv), static_cast<void*>(info)})
        sycl::free(ptr, q);
    if (const auto c = device::check_info<Sytrf>(hinfo); !c)
        return std::printf("easy_sytrs: %s n=%d %s\n", type, n, c.message().c_str()), 1;
    double worst = 0;
    for (int b = 0; b < batch; ++b) {
        double amax = 0, xmax = 0, rmax = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) amax = std::fmax(amax, std::fabs(ha[b * sa + j * lda + i]));
        for (int c = 0; c < nrhs; ++c)
            for (int i = 0; i < n; ++i) {
                double r = -double(hb[b * sb + c * ldb + i]);
                for (int k = 0; k < n; ++k) r += double(ha[b * sa + k * lda + i]) * double(hx[b * sb + c * ldb + k]);
                rmax = std::fmax(rmax, std::fabs(r));
                xmax = std::fmax(xmax, std::fabs(hx[b * sb + c * ldb + i]));
            }
        worst = std::fmax(worst, rmax / (n * amax * xmax));
    }
    std::printf("easy_sytrs: %-6s n=%-4d nrhs %d batch %-4d tier %-11s residual %.2e\n", type, n, nrhs, batch, tier,
                worst);
    return worst < 16 * double(std::numeric_limits<T>::epsilon()) ? 0 : 1;
}

template <class T> int run_all(sycl::queue& q, const char* type) {
    int bad = 0;
    for (int n : {7, 32, 33, 100}) bad += run<T>(q, type, n, 3, 128);  // Cta<32> up to n = 32, then Blocked<1>
    return bad;
}

int main() {
    sycl::queue q;
    int bad = run_all<float>(q, "float");
    if (q.get_device().has(sycl::aspect::fp64)) bad += run_all<double>(q, "double");
    else std::printf("easy_sytrs: double not run: the device has no fp64\n");
    return bad == 0 ? 0 : 1;
}
