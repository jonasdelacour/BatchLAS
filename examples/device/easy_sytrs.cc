// SPDX-License-Identifier: MIT
// sytrf_sytrs.cc in the short spelling: A X = B for a batch of n x n symmetric indefinite
// matrices, any n, by sytrf then sytrs in one kernel. The two routines size their workspace at
// different extents, sytrf at n and sytrs at n and nrhs: each is named with its own
// sized<Routine>(extents...), and for_each_matrix (frame.hh) shares one workspace of their
// max_size (the private `larger` of sytrf_sytrs.cc). Neither routine takes a dead-slot flag; k.run
// passes the workspace alone. UsmBatchMat and UsmBatchVec own the batches. float, and double where
// the device has fp64. Exit 0 when every max |A X - B| / (n max|A| max|X|) is small and every
// info is 0, else 1.
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>
#include <batchlas/device/usm_batch.hh>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

using namespace batchlas;
using Sytrf = device::routine::sytrf<Uplo::Lower>;
using Sytrs = device::routine::sytrs<Uplo::Lower>;

template <class T> int run(sycl::queue& q, const char* type, int n, int nrhs, int batch) {
    auto A = device::UsmBatchMat<T>::square(q, batch, n, n + 3);  // padded leading dimensions
    device::UsmBatchMat<T> X(q, batch, n, nrhs, n + 1);  // B in, X out
    device::UsmBatchVec<int> piv(q, batch, n), info(q, batch, 1);
    const auto a = A.view();
    const auto x = X.view();
    const auto p = piv.view();
    std::vector<T> ha(A.size(), T(0)), hb(X.size(), T(0));
    for (int b = 0; b < batch; ++b) {  // zeros on every third diagonal entry force 2 x 2 pivots
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                ha[a.index(i, j, b)] = i == j ? T(i % 3 == 0 ? 0 : (i % 2 ? 4 : -4))
                                              : T(int(((i + j) * 5 + std::abs(i - j) * 3 + b) % 11) - 5) / T(5);
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[x.index(i, j, b)] = T(1 + (i * 7 + j * 3 + b) % 11) / T(11);
    }
    A.upload(ha);
    X.upload(hb);

    // [easy-sytrs] begin
    int* const inf = info.data();
    const auto ran = device::for_each_matrix<T>(q, batch, n, device::sized<Sytrf>(n), device::sized<Sytrs>(n, nrhs), [=](const auto& k) {  // [=], never [&]
        // Branching on r around k.run is safe only on a tier without dead slots, one executor per
        // work-group: the frame picks such tiers here because neither routine takes live.
        static_assert(!std::remove_cvref_t<decltype(k)>::packed);
        int r = k.run(Sytrf{}, a[k.b], p[k.b]);
        if (r == 0) r = k.run(Sytrs{}, a[k.b], p[k.b], a.rhs(x, k.b));
        k.store_info(inf, r);
    });
    // [easy-sytrs] end

    if (const auto c = device::check_info<Sytrf>(info.download()); !c) return std::printf("easy_sytrs: %s n=%d %s\n", type, n, c.message().c_str()), 1;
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
    std::printf("easy_sytrs: %-6s n=%-4d nrhs %d batch %-4d tier %s<%d> residual %.2e\n", type, n, nrhs, batch, ran.kind, ran.bound, worst);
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
