// SPDX-License-Identifier: MIT
// One GlobalWorkspace across launches of different shapes, and device calls between two routines
// of one kernel. Q = orgqr(geqrf(A)) for batches of m x n matrices, several shapes in a row:
// launch_set runs geqrf then orgqr on one tier, a lacpy and a barrier between them copy R's
// reflectors into Q, and reserve grows the one workspace for the largest shape so far and keeps it
// for smaller ones. Each launch is waited for before the next reserve, which may free the buffer.
// Exit 0 when every max |Q^T Q - I| and max |Q R - A| / max|A| is small, else 1.
#include <batchlas/device/batch.hh>
#include <batchlas/device/frame_lapack.hh>

#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

using namespace batchlas;
using T = float;
using device::routine::geqrf, device::routine::orgqr;
using Set = device::launch_set<device::tier::Blocked<device::larfb_default_nb<T>()>, T, geqrf, orgqr>;
using View = device::BatchMat<T, false>;

int check(const std::vector<T>& ha, const std::vector<T>& hr, const std::vector<T>& hq, const View& a, const View& qv,
          int m, int n, int batch) {
    double orth = 0, res = 0;
    for (int b = 0; b < batch; ++b) {
        double amax = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) amax = std::fmax(amax, std::fabs(ha[a.index(i, j, b)]));
        for (int j = 0; j < n; ++j)
            for (int c = 0; c < n; ++c) {
                double qtq = 0;
                for (int i = 0; i < m; ++i) qtq += double(hq[qv.index(i, c, b)]) * double(hq[qv.index(i, j, b)]);
                orth = std::fmax(orth, std::fabs(qtq - (c == j ? 1.0 : 0.0)));
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {  // R is the upper triangle geqrf left in A
                double qr = 0;
                for (int l = 0; l <= j; ++l) qr += double(hq[qv.index(i, l, b)]) * double(hr[a.index(l, j, b)]);
                res = std::fmax(res, std::fabs(qr - double(ha[a.index(i, j, b)])) / amax);
            }
    }
    const double tol = 32 * m * double(std::numeric_limits<T>::epsilon());
    std::printf("easy_frame_reuse: m=%-4d n=%-4d batch %d |Q^T Q - I| %.2e |QR - A| %.2e\n", m, n, batch, orth, res);
    return orth < tol && res < tol ? 0 : 1;
}

int main() {
    sycl::queue q;
    const int batch = 33;
    device::GlobalWorkspace ws;  // one owner for every launch below
    int bad = 0;
    for (auto [m, n] : {std::pair{40, 40}, std::pair{75, 40}, std::pair{120, 33}, std::pair{64, 64}}) {
        const auto a = device::batch_mat(sycl::malloc_device<T>(std::size_t(m + 3) * n * batch, q), m, n, m + 3);
        const auto qv = device::batch_mat(sycl::malloc_device<T>(std::size_t(m + 1) * n * batch, q), m, n, m + 1);
        const auto t = device::batch_vec(sycl::malloc_device<T>(std::size_t(n) * batch, q), n);
        std::vector<T> ha(std::size_t(a.stride) * batch, T(0));
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i)
                    ha[a.index(i, j, b)] = T(int((i * 7 + j * 13 + b * 5) % 23) - 11) / T(11) + (i == j ? T(3) : T(0));
        q.copy(ha.data(), a.p, ha.size()).wait();

        // [device-guide-middle-layer] begin
        const auto sz = Set::buffer_size(device::sized<geqrf>(m, n), device::sized<orgqr>(m, n));
        ws.reserve(q, sz, batch);  // grows only when this shape needs more
        std::byte* const gws = ws.get();
        q.submit([&](sycl::handler& h) {
             const auto slm = Set::local_workspace(h, sz);
             h.parallel_for(Set::nd_range(batch),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Set::sg_size) {  // [=], never [&]
                 const auto k = device::frame<Set>(it, batch, slm, gws, sz);
                 k.run(geqrf{}, a[k.b], t[k.b]);  // every item calls every routine, dead slots included
                 device::lacpy(k.ex, a[k.b], qv[k.b]);
                 k.ex.barrier(device::Mem::Global);
                 k.run(orgqr{}, qv[k.b], t[k.b]);
             });
         }).wait_and_throw();  // before the next reserve
        // [device-guide-middle-layer] end

        std::vector<T> hr(ha.size()), hq(std::size_t(qv.stride) * batch);
        q.copy(a.p, hr.data(), hr.size()).wait();
        q.copy(qv.p, hq.data(), hq.size()).wait();
        for (void* ptr : {static_cast<void*>(a.p), static_cast<void*>(qv.p), static_cast<void*>(t.p)})
            sycl::free(ptr, q);
        bad += check(ha, hr, hq, a, qv, m, n, batch);
    }
    std::printf("easy_frame_reuse: one GlobalWorkspace of %zu bytes served every launch\n", ws.bytes());
    return bad == 0 ? 0 : 1;
}
