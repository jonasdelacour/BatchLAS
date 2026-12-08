// SPDX-License-Identifier: MIT
// getrs_any_n.cc with frame.hh's helpers in the same user kernel: A X = B for a batch of n x n
// matrices, any n, by getrf then getrs in one kernel. with_tier walks getrs' tiers (getrf offers
// each of them on the same executor), launch_set<Tier, T, getrf, getrs> is the launch of both, and
// its buffer_size takes each routine with the extents its workspace is sized at
// (sized<Routine>(extents...)) and returns the larger. In the kernel, k.run names the routine by
// its tag. a[k.b], p[k.b] and a.rhs(x, k.b) are matrix b of batch views over the device pointers.
// Exit 0 when every info is 0 and every residual max |A X - B| / (n max|A| max|X|) is small, else 1.
#include <batchlas/device/batch.hh>
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace batchlas;
using T = float;
using device::routine::getrf, device::sized;
using GetrsRoutine = device::routine::getrs<Transpose::NoTrans>;

int run(sycl::queue& q, int n, int nrhs, int batch) {
    const int lda = n + 3, ldb = n + 1;  // padded leading dimensions
    const auto a = device::batch_square_mat(sycl::malloc_device<T>(std::size_t(lda) * n * batch, q), n, lda);
    // B in, X out
    const auto x = device::batch_mat(sycl::malloc_device<T>(std::size_t(ldb) * nrhs * batch, q), n, nrhs, ldb);
    const auto p = device::batch_vec(sycl::malloc_device<int>(std::size_t(n) * batch, q), n);
    int* const info = sycl::malloc_device<int>(batch, q);
    std::vector<T> ha(std::size_t(a.stride) * batch, T(0)), hb(std::size_t(x.stride) * batch, T(0));
    for (int b = 0; b < batch; ++b) {  // a weighted cyclic shift (pivots away from the diagonal) plus a smooth part
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                ha[a.index(i, j, b)] = (i == (j + 1) % n ? T(4) : T(0)) + T(1) / T(1 + i + 2 * j + b % 5);
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[x.index(i, j, b)] = T(1 + (i * 7 + j * 3 + b) % 11) / T(11);
    }
    q.copy(ha.data(), a.p, ha.size()).wait();
    q.copy(hb.data(), x.p, hb.size()).wait();

    const char* tier = "";
    // [easy-getrs] begin
    device::with_tier<GetrsRoutine, T>(q.get_device(), n, [&]<class Tier>(Tier) {
        tier = device::tier_name<Tier>();
        using Lu = device::launch_set<Tier, T, getrf, GetrsRoutine>;
        const auto sz = Lu::buffer_size(sized<getrf>(n), sized<GetrsRoutine>(n, nrhs));
        const std::size_t gbytes = sz.global_bytes * batch;
        auto* gws = gbytes ? sycl::malloc_device<std::byte>(gbytes, q) : nullptr;
        q.submit([&](sycl::handler& h) {
             const auto slm = Lu::local_workspace(h, sz);
             h.parallel_for(Lu::nd_range(batch),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Lu::sg_size) {  // [=], never [&]
                 const auto k = device::frame<Lu>(it, batch, slm, gws, sz);
                 // Every item calls both routines: no branch on r or k.live around k.run.
                 const int r = k.run(getrf{}, a[k.b], p[k.b]);
                 k.run(GetrsRoutine{}, a[k.b], p[k.b], a.rhs(x, k.b));
                 k.store_info(info, r);
             });
         }).wait_and_throw();
        if (gws) sycl::free(gws, q);
    });
    // [easy-getrs] end

    std::vector<T> hx(hb.size());
    std::vector<int> hinfo(batch);
    q.copy(x.p, hx.data(), hx.size()).wait();
    q.copy(info, hinfo.data(), batch).wait();
    for (void* ptr : {static_cast<void*>(a.p), static_cast<void*>(x.p), static_cast<void*>(p.p),
                      static_cast<void*>(info)})
        sycl::free(ptr, q);
    if (const auto c = device::check_info<getrf>(hinfo); !c)
        return std::printf("easy_getrs: n=%d %s\n", n, c.message().c_str()), 1;
    double worst = 0;
    for (int b = 0; b < batch; ++b) {
        double amax = 0, xmax = 0, rmax = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) amax = std::fmax(amax, std::fabs(ha[a.index(i, j, b)]));
        for (int c = 0; c < nrhs; ++c)
            for (int i = 0; i < n; ++i) {
                double r = -double(hb[x.index(i, c, b)]);
                for (int k = 0; k < n; ++k) r += double(ha[a.index(i, k, b)]) * double(hx[x.index(k, c, b)]);
                rmax = std::fmax(rmax, std::fabs(r));
                xmax = std::fmax(xmax, std::fabs(hx[x.index(i, c, b)]));
            }
        worst = std::fmax(worst, rmax / (n * amax * xmax));
    }
    std::printf("easy_getrs: n=%-4d nrhs %d batch %-4d tier %-11s residual %.2e\n", n, nrhs, batch, tier, worst);
    return worst < 64 * 1.2e-7 ? 0 : 1;
}

int main() {
    sycl::queue q;
    int bad = 0;
    for (int n : {5, 40, 100}) bad += run(q, n, 3, 128);
    return bad == 0 ? 0 : 1;
}
