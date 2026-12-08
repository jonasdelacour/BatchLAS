// SPDX-License-Identifier: MIT
// potrf_any_n.cc with frame.hh's helpers in the same user kernel: with_tier picks the tier for n
// on the host and the user submits the kernel as before; inside it, frame<Potrf>(...) gives the
// work-item's executor, matrix index, dead-slot flag and workspace in one call, k.run adds the
// workspace and the flag to the call, and k.store_info stores from a live slot's leader. The
// kernel captures the device pointer and builds matrix k.b with device::mat. Exit 0 when every
// info is 0 and every residual max |L L^T - A| / (n max|A|) is small, else 1.
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace batchlas;  // device::, Uplo
using T = float;
using PotrfRoutine = device::routine::potrf<Uplo::Lower>;

int run(sycl::queue& q, int n, int batch) {
    const int ld = n + 3;  // a padded leading dimension
    const long stride = long(ld) * n;
    std::vector<T> host(std::size_t(stride) * batch, T(0));
    for (int b = 0; b < batch; ++b)  // A = I n + a small symmetric perturbation: SPD
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                host[b * stride + j * ld + i] = (i == j ? T(n) : T(0)) + T(1) / T(1 + i + j + b % 7);
    T* const a = sycl::malloc_device<T>(host.size(), q);
    int* const info = sycl::malloc_device<int>(batch, q);
    q.copy(host.data(), a, host.size()).wait();

    const char* tier = "";
    // [easy-potrf] begin
    device::with_tier<PotrfRoutine, T>(q.get_device(), n, [&]<class Tier>(Tier) {
        tier = device::tier_name<Tier>();
        using Potrf = device::launch<PotrfRoutine, Tier, T>;
        const auto sz = Potrf::buffer_size(n);
        const std::size_t gbytes = sz.global_bytes * batch;  // potrf needs none: gws is nullptr
        auto* gws = gbytes ? sycl::malloc_device<std::byte>(gbytes, q) : nullptr;
        q.submit([&](sycl::handler& h) {
             const auto slm = Potrf::local_workspace(h, sz);
             h.parallel_for(Potrf::nd_range(batch),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {  // [=], never [&]
                 const auto k = device::frame<Potrf>(it, batch, slm, gws, sz);
                 const auto A = device::mat(a + k.b * stride, n, n, ld);
                 k.store_info(info, k.run(A));  // Potrf::run(k.ex, A, k.ws, k.live)
             });
         }).wait_and_throw();
        if (gws) sycl::free(gws, q);
    });
    // [easy-potrf] end

    std::vector<T> l(host.size());
    std::vector<int> hinfo(batch);
    q.copy(a, l.data(), l.size()).wait();
    q.copy(info, hinfo.data(), batch).wait();
    sycl::free(a, q);
    sycl::free(info, q);
    if (const auto c = device::check_info<PotrfRoutine>(hinfo); !c)
        return std::printf("easy_potrf: n=%d %s\n", n, c.message().c_str()), 1;
    double worst = 0;
    for (int b = 0; b < batch; ++b) {
        const T* Lb = &l[b * stride];
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) {
                double s = 0;
                for (int k = 0; k <= j; ++k) s += double(Lb[k * ld + i]) * double(Lb[k * ld + j]);
                worst = std::fmax(worst, std::fabs(s - double(host[b * stride + j * ld + i])) / (n * (n + 1.0)));
            }
    }
    std::printf("easy_potrf: n=%-4d batch %-4d tier %-11s residual %.2e\n", n, batch, tier, worst);
    return worst < 64 * 1.2e-7 ? 0 : 1;
}

int main() {
    sycl::queue q;
    int bad = 0;
    // Reg<8>, Reg<32>, Cta<128>, Blocked<32> on a 4090; batch 253 leaves dead slots in the last
    // work-group of the packed Reg<8> launch (4 matrices per work-group).
    for (int n : {5, 24, 100, 300}) bad += run(q, n, 256);
    bad += run(q, 5, 253);
    return bad == 0 ? 0 : 1;
}
