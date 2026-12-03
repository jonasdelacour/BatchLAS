// SPDX-License-Identifier: MIT
// getrs_any_n.cc in the short spelling: A X = B for a batch of n x n matrices, any n, by getrf
// then getrs in one kernel. for_each_matrix (frame.hh) takes each routine with the extents its
// workspace is sized at (sized<Routine>(extents...)), picks the first tier both run on with one executor,
// and sizes one shared workspace for the larger of the two; in the body, k.run names the routine
// by its tag. UsmBatchMat and UsmBatchVec own the batches; their views give item b. Exit 0 when
// every residual max |A X - B| / (n max|A| max|X|) is small and every info is 0, else 1.
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>
#include <batchlas/device/usm_batch.hh>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace batchlas;
using T = float;
using device::routine::getrf, device::routine::getrs, device::sized;

int run(sycl::queue& q, int n, int nrhs, int batch) {
    auto A = device::UsmBatchMat<T>::square(q, batch, n, n + 3);
    device::UsmBatchMat<T> X(q, batch, n, nrhs, n + 1);  // B in, X out
    device::UsmBatchVec<int> piv(q, batch, n), info(q, batch, 1);
    const auto a = A.view();
    const auto x = X.view();
    const auto p = piv.view();
    std::vector<T> ha(A.size(), T(0)), hb(X.size(), T(0));
    for (int b = 0; b < batch; ++b) {  // a weighted cyclic shift (pivots away from the diagonal) plus a smooth part
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) ha[a.index(i, j, b)] = (i == (j + 1) % n ? T(4) : T(0)) + T(1) / T(1 + i + 2 * j + b % 5);
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[x.index(i, j, b)] = T(1 + (i * 7 + j * 3 + b) % 11) / T(11);
    }
    A.upload(ha);
    X.upload(hb);

    // [easy-getrs] begin
    int* const inf = info.data();
    device::for_each_matrix<T>(q, batch, n, sized<getrf>(n), sized<getrs<Transpose::NoTrans>>(n, nrhs), [=](const auto& k) {  // [=], never [&]
        const int r = k.run(getrf{}, a[k.b], p[k.b]);  // every item calls both routines: no branch on r or k.live around k.run
        k.run(getrs<Transpose::NoTrans>{}, a[k.b], p[k.b], a.rhs(x, k.b));
        k.store_info(inf, r);
    });
    // [easy-getrs] end

    if (const auto c = device::check_info<getrf>(info.download()); !c) return std::printf("easy_getrs: n=%d %s\n", n, c.message().c_str()), 1;
    const std::vector<T> hx = X.download();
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
    std::printf("easy_getrs: n=%-4d nrhs %d batch %-4d residual %.2e\n", n, nrhs, batch, worst);
    return worst < 64 * 1.2e-7 ? 0 : 1;
}

int main() {
    sycl::queue q;
    int bad = 0;
    for (int n : {5, 40, 100}) bad += run(q, n, 3, 128);
    return bad == 0 ? 0 : 1;
}
