// SPDX-License-Identifier: MIT
// The middle layer of the launch frame: the kernel written by hand with the user's own q.submit,
// and frame.hh supplying the per-item frame. launch_set runs geqrf then orgqr in one kernel on one
// tier, frame<Set>(...) gives each item its executor, matrix, dead-slot flag and workspace, and k.run
// adds ex, ws and live. One GlobalWorkspace serves every launch: reserve grows it for the largest
// shape so far, depend and record order the launches that share it. Q = orgqr(geqrf(A)) for
// batches of m x n matrices, several shapes in a row. Exit 0 when every max |Q^T Q - I| and
// max |Q R - A| / max|A| is small, else 1.
#include <batchlas/device/frame_lapack.hh>
#include <batchlas/device/usm_batch.hh>

#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

using namespace batchlas;
using T = float;
using device::routine::geqrf, device::routine::orgqr;
using Set = device::launch_set<device::tier::Blocked<device::larfb_default_nb<T>()>, T, geqrf, orgqr>;

int check(const std::vector<T>& ha, const std::vector<T>& hr, const std::vector<T>& hq, const device::BatchMat<T, false>& a,
          const device::BatchMat<T, false>& qv, int m, int n, int batch) {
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
        device::UsmBatchMat<T> A(q, batch, m, n, m + 3), Q(q, batch, m, n, m + 1);
        device::UsmBatchVec<T> tau(q, batch, n);
        std::vector<T> ha(A.size(), T(0));
        const auto a = A.view();
        const auto qv = Q.view();
        const auto t = tau.view();
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) ha[a.index(i, j, b)] = T(int((i * 7 + j * 13 + b * 5) % 23) - 11) / T(11) + (i == j ? T(3) : T(0));
        A.upload(ha);

        // [device-guide-middle-layer] begin
        const auto sz = Set::buffer_size(device::sized<geqrf>(m, n), device::sized<orgqr>(m, n));
        ws.reserve(q, sz, batch);  // grows only when this shape needs more
        std::byte* const gws = ws.get();
        sycl::event e = q.submit([&](sycl::handler& h) {
            ws.depend(h);  // after the last launch that used ws
            const auto slm = Set::local_workspace(h, sz);
            h.parallel_for(Set::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Set::sg_size) {  // [=], never [&]
                const auto k = device::frame<Set>(it, batch, slm, gws, sz);
                k.run(geqrf{}, a[k.b], t[k.b]);  // every item calls every routine, dead slots included
                device::lacpy(k.ex, a[k.b], qv[k.b]);
                k.ex.barrier(device::Mem::Global);
                k.run(orgqr{}, qv[k.b], t[k.b]);
            });
        });
        ws.record(e);
        // [device-guide-middle-layer] end

        e.wait_and_throw();
        bad += check(ha, A.download(), Q.download(), a, qv, m, n, batch);
    }
    std::printf("easy_frame_reuse: one GlobalWorkspace of %zu bytes served every launch\n", ws.bytes());
    return bad == 0 ? 0 : 1;
}
