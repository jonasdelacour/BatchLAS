// SPDX-License-Identifier: MIT
// docs/guide/device-api.md, "Copy this": the Cholesky factor of every matrix in a batch, computed
// inside your own SYCL kernel. Exits 0 when every factor is right.
#include <batchlas/device/lapack.hh>

#include <cmath>
#include <cstdio>

using namespace batchlas;

int main() {
    const int n = 24, batch = 1000;
    sycl::queue q;
    float* a = sycl::malloc_shared<float>(n * n * batch, q);  // column-major, one matrix after another
    int* info = sycl::malloc_shared<int>(batch, q);
    for (int k = 0; k < n * n * batch; ++k) a[k] = k % (n * n) % (n + 1) == 0 ? n + 1 : 1;  // 1 + n I

    using Routine = device::routine::potrf<Uplo::Lower>;
    device::with_tier<Routine, float>(q.get_device(), n, [&]<class Tier>(Tier) {  // picks the kernel for n
        using Potrf = device::launch<Routine, Tier, float>;
        const auto size = Potrf::buffer_size(n);
        auto* global = sycl::malloc_device<std::byte>(size.global_bytes * batch + 1, q);
        q.submit([&](sycl::handler& h) {
            auto local = device::local_workspace<Potrf>(h, size);
            h.parallel_for(Potrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {
                const auto ex = Potrf::exec(it);               // the work-items that share one matrix
                const auto slot = Potrf::slot(it, batch);      // slot.b: which matrix
                const auto A = device::mat(a + slot.b * n * n, n, n, n);
                const auto ws = Potrf::workspace(it, local, global, size);
                const int status = Potrf::run(ex, A, ws, slot.live);
                if (slot.live && ex.leader()) info[slot.b] = status;  // 0: factored
            });
        }).wait_and_throw();
        sycl::free(global, q);
    });

    int bad = 0;
    for (int b = 0; b < batch; ++b)
        bad += info[b] != 0 || std::fabs(a[b * n * n] - std::sqrt(n + 1.0f)) > 1e-5f;
    std::printf("cholesky: %d of %d matrices wrong\n", bad, batch);
    return bad != 0;
}
