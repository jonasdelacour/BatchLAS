// SPDX-License-Identifier: MIT
// potrf_any_n.cc in the short spelling: device::for_each_matrix (frame.hh) picks the tier for n,
// owns the workspace, launches the kernel and calls the body per work-item with its frame k; k.run
// adds the workspace and dead-slot flag, k.store_info stores from a live slot's leader. a[b] is
// item b of the UsmBatchMat. Exit 0 when every residual max |L L^T - A| / (n max|A|) is small.
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/frame_lapack.hh>
#include <batchlas/device/usm_batch.hh>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace batchlas;  // device::, Uplo
using T = float;
using Potrf = device::routine::potrf<Uplo::Lower>;

int run(sycl::queue& q, int n, int batch) {
    auto A = device::UsmBatchMat<T>::square(q, batch, n, n + 3);  // a padded leading dimension
    device::UsmBatchVec<int> info(q, batch, 1);
    const auto a = A.view();
    std::vector<T> host(A.size(), T(0));
    for (int b = 0; b < batch; ++b)  // A = I n + a small symmetric perturbation: SPD
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) host[a.index(i, j, b)] = (i == j ? T(n) : T(0)) + T(1) / T(1 + i + j + b % 7);
    A.upload(host);

    // [easy-potrf] begin
    int* const inf = info.data();
    const auto ran = device::for_each_matrix<Potrf, T>(q, batch, n, [=](const auto& k) {  // [=], never [&]
        k.store_info(inf, k.run(a[k.b]));  // device::potrf<Uplo::Lower, Tier>(k.ex, a[k.b], k.ws, k.live)
    });
    // [easy-potrf] end

    if (const auto c = device::check_info<Potrf>(info.download()); !c) return std::printf("easy_potrf: n=%d %s\n", n, c.message().c_str()), 1;
    const std::vector<T> l = A.download();
    double worst = 0;
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) {
                double s = 0;
                for (int k = 0; k <= j; ++k) s += double(l[a.index(i, k, b)]) * double(l[a.index(j, k, b)]);
                worst = std::fmax(worst, std::fabs(s - double(host[a.index(i, j, b)])) / (n * (n + 1.0)));
            }
    std::printf("easy_potrf: n=%-4d batch %-4d tier %s<%d> residual %.2e\n", n, batch, ran.kind, ran.bound, worst);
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
