// SPDX-License-Identifier: MIT
// Two routines in one kernel with device calls between them, over several shapes with one launch
// type. Q = orgqr(geqrf(A)) for batches of m x n matrices: launch_set runs geqrf then orgqr on one
// tier, sized for each shape by buffer_size(sized<geqrf>(m, n), sized<orgqr>(m, n)), and a lacpy
// and a barrier between the routines copy R's reflectors into Q. Each launch gets its own global
// workspace of batch * sz.global_bytes bytes, freed after its wait.
// Exit 0 when every max |Q^T Q - I| and max |Q R - A| / max|A| is small, else 1.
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

int check(const std::vector<T>& ha, const std::vector<T>& hr, const std::vector<T>& hq, int lda, int ldq, int m, int n,
          int batch) {
    const long sa = long(lda) * n, sq = long(ldq) * n;
    double orth = 0, res = 0;
    for (int b = 0; b < batch; ++b) {
        const T *A = &ha[b * sa], *R = &hr[b * sa], *Q = &hq[b * sq];
        double amax = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) amax = std::fmax(amax, std::fabs(A[j * lda + i]));
        for (int j = 0; j < n; ++j)
            for (int c = 0; c < n; ++c) {
                double qtq = 0;
                for (int i = 0; i < m; ++i) qtq += double(Q[c * ldq + i]) * double(Q[j * ldq + i]);
                orth = std::fmax(orth, std::fabs(qtq - (c == j ? 1.0 : 0.0)));
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {  // R is the upper triangle geqrf left in A
                double qr = 0;
                for (int l = 0; l <= j; ++l) qr += double(Q[l * ldq + i]) * double(R[j * lda + l]);
                res = std::fmax(res, std::fabs(qr - double(A[j * lda + i])) / amax);
            }
    }
    const double tol = 32 * m * double(std::numeric_limits<T>::epsilon());
    std::printf("easy_frame_reuse: m=%-4d n=%-4d batch %d |Q^T Q - I| %.2e |QR - A| %.2e\n", m, n, batch, orth, res);
    return orth < tol && res < tol ? 0 : 1;
}

int main() {
    sycl::queue q;
    const int batch = 33;
    int bad = 0;
    for (const auto shape : {std::pair{40, 40}, std::pair{75, 40}, std::pair{120, 33}, std::pair{64, 64}}) {
        const int m = shape.first, n = shape.second;  // plain ints: the kernel captures them
        const int lda = m + 3, ldq = m + 1;           // padded leading dimensions
        const long sa = long(lda) * n, sq = long(ldq) * n;
        std::vector<T> ha(std::size_t(sa) * batch, T(0));
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i)
                    ha[b * sa + j * lda + i] = T(int((i * 7 + j * 13 + b * 5) % 23) - 11) / T(11) + (i == j ? T(3) : T(0));
        T* const a = sycl::malloc_device<T>(ha.size(), q);
        T* const qm = sycl::malloc_device<T>(std::size_t(sq) * batch, q);
        T* const tau = sycl::malloc_device<T>(std::size_t(n) * batch, q);
        q.copy(ha.data(), a, ha.size()).wait();

        // [device-guide-middle-layer] begin
        const auto sz = Set::buffer_size(device::sized<geqrf>(m, n), device::sized<orgqr>(m, n));
        const std::size_t gbytes = sz.global_bytes * batch;
        auto* gws = gbytes ? sycl::malloc_device<std::byte>(gbytes, q) : nullptr;
        q.submit([&](sycl::handler& h) {
             const auto slm = Set::local_workspace(h, sz);
             h.parallel_for(Set::nd_range(batch),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Set::sg_size) {  // [=], never [&]
                 const auto k = device::frame<Set>(it, batch, slm, gws, sz);
                 const auto A = device::mat(a + k.b * sa, m, n, lda);
                 const auto Q = device::mat(qm + k.b * sq, m, n, ldq);
                 const auto t = device::vec(tau + k.b * n, n);
                 k.run(geqrf{}, A, t);  // every item calls every routine, dead slots included
                 device::lacpy(k.ex, A, Q);
                 k.ex.barrier(device::Mem::Global);
                 k.run(orgqr{}, Q, t);
             });
         }).wait_and_throw();
        if (gws) sycl::free(gws, q);  // only after the kernel completes
        // [device-guide-middle-layer] end

        std::vector<T> hr(ha.size()), hq(std::size_t(sq) * batch);
        q.copy(a, hr.data(), hr.size()).wait();
        q.copy(qm, hq.data(), hq.size()).wait();
        for (void* ptr : {static_cast<void*>(a), static_cast<void*>(qm), static_cast<void*>(tau)}) sycl::free(ptr, q);
        bad += check(ha, hr, hq, lda, ldq, m, n, batch);
    }
    std::printf("easy_frame_reuse: one launch_set type served every shape\n");
    return bad == 0 ? 0 : 1;
}
