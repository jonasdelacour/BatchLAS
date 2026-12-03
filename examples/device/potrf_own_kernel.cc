// SPDX-License-Identifier: MIT
// The device API guide's own-kernel example (docs/guide/device-api.md#device-guide-own-kernel):
// device::potrf called from a kernel the caller launches itself, at its own work-group size and on
// its own local arena, with no launch<> frame. The kernel keeps a few floats of its own at the
// start of the arena and hands the routine the rest from the next 16-byte boundary on
// (device::workspace). n is a run-time value: with_tier picks among the tiers this kernel's
// executor, WorkGroup<256, 32>, can run. After the factor the kernel uses its own region to reduce
// log det A = 2 sum log L(j, j).
// Exit 0 when every info is 0, every residual max |L L^T - A| / (n (n + 1)) is small and every
// log det matches the host's, else 1.
#include <batchlas/device.hh>                // launch, tiers, workspace
#include <batchlas/device/lapack/potrf.hh>  // the one routine this kernel calls

#include <cmath>
#include <cstdio>
#include <vector>

using namespace batchlas;  // device::, Uplo
using T = float;

constexpr int kWg = 256;  // the caller's work-group size, fixed by the rest of its kernel
/// The arena's element: 16-byte aligned, so the arena starts on a 16-byte boundary.
struct alignas(16) Chunk {
    std::byte b[16];
};

int run(sycl::queue& q, int n, int batch) {
    const int ld = n + 3;  // a padded leading dimension
    const long stride = long(ld) * n;
    std::vector<T> host(std::size_t(stride) * batch, T(0));
    for (int b = 0; b < batch; ++b)  // A = I n + a small symmetric perturbation: SPD
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                host[b * stride + j * ld + i] = (i == j ? T(n) : T(0)) + T(1) / T(1 + i + j + b % 7);
    T* a = sycl::malloc_device<T>(host.size(), q);
    int* info_out = sycl::malloc_device<int>(batch, q);
    T* logdet_out = sycl::malloc_device<T>(batch, q);
    q.copy(host.data(), a, host.size()).wait();

    const char* tier = "none";
    // [device-guide-own-kernel] begin: the own-kernel recipe docs/guide/device-api.md quotes
    using PotrfRoutine = device::routine::potrf<Uplo::Lower>;
    // Only tiers whose executor is a WorkGroup that 256 items can drive: potrf's Cta tiers run on
    // any multiple of 32 items, Blocked<32> on exactly 256. Reg tiers want a Partition: left out.
    using MyTiers = device::tier::list<device::tier::Cta<64>, device::tier::Cta<128>, device::tier::Blocked<32>>;
    device::with_tier<PotrfRoutine, T, MyTiers>(q.get_device(), n, [&]<class Tier>(Tier) {
        tier = device::tier::is_cta_v<Tier> ? "Cta" : "Blocked";
        const auto sz = device::buffer_size<PotrfRoutine, Tier, T>(n);  // one matrix
        constexpr std::size_t own_bytes = (kWg / 32 + 1) * sizeof(T);   // 8 partial sums + the total
        constexpr std::size_t lib_offset = (own_bytes + 15) / 16 * 16;   // the routine's slice: 16-aligned
        const std::size_t arena_bytes = lib_offset + sz.local_bytes;
        if (arena_bytes > q.get_device().get_info<sycl::info::device::local_mem_size>()) {
            tier = "too big";  // with_tier checked the routine's slice alone, not the kernel's own bytes
            return;
        }
        // One global slice per matrix when the routine needs one (potrf: none, syev Blocked: some).
        auto* gws = sz.global_bytes ? sycl::malloc_device<std::byte>(sz.global_bytes * batch, q) : nullptr;
        q.submit([&](sycl::handler& h) {
             sycl::local_accessor<Chunk, 1> arena(sycl::range<1>((arena_bytes + 15) / 16), h);
             h.parallel_for(sycl::nd_range<1>(std::size_t(batch) * kWg, kWg),
                 [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                 auto* base = reinterpret_cast<std::byte*>(arena.get_multi_ptr<sycl::access::decorated::no>().get());
                 T* own = reinterpret_cast<T*>(base);  // the kernel's own region
                 const int b = static_cast<int>(it.get_group_linear_id());
                 const device::WorkGroup<kWg, 32> ex{it};
                 const auto A = device::mat(a + b * stride, n, n, ld);
                 const auto ws = device::workspace(base + lib_offset, device::global_slice(gws, sz, b));
                 const int info = device::potrf<Uplo::Lower, Tier>(ex, A, ws);  // ends on a barrier
                 // The kernel's own work on the factor, through its own part of the arena.
                 T part = 0;
                 for (int j = ex.lid(); j < n; j += kWg) part += sycl::log(A(j, j));
                 part = sycl::reduce_over_group(it.get_sub_group(), part, sycl::plus<T>());
                 if (ex.lane() == 0) own[ex.team()] = part;
                 sycl::group_barrier(it.get_group());
                 if (ex.leader()) {
                     own[kWg / 32] = 0;
                     for (int t = 0; t < kWg / 32; ++t) own[kWg / 32] += own[t];
                     logdet_out[b] = 2 * own[kWg / 32];
                     info_out[b] = info;
                 }
             });
         }).wait_and_throw();
        if (gws) sycl::free(gws, q);
    });
    // [device-guide-own-kernel] end

    if (tier[0] != 'C' && tier[0] != 'B') return std::printf("potrf_own_kernel: n=%d tier %s\n", n, tier), 1;
    std::vector<T> l(host.size()), logdet(batch);
    std::vector<int> hinfo(batch);
    q.copy(a, l.data(), l.size()).wait();
    q.copy(info_out, hinfo.data(), batch).wait();
    q.copy(logdet_out, logdet.data(), batch).wait();
    sycl::free(a, q);
    sycl::free(info_out, q);
    sycl::free(logdet_out, q);
    double worst = 0, worst_det = 0;
    for (int b = 0; b < batch; ++b) {
        if (hinfo[b] != 0) return std::printf("potrf_own_kernel: n=%d matrix %d info %d\n", n, b, hinfo[b]), 1;
        const T* Lb = &l[b * stride];
        double det = 0;
        for (int j = 0; j < n; ++j) {
            det += 2 * std::log(double(Lb[j * ld + j]));
            for (int i = j; i < n; ++i) {
                double s = 0;
                for (int k = 0; k <= j; ++k) s += double(Lb[k * ld + i]) * double(Lb[k * ld + j]);
                worst = std::fmax(worst, std::fabs(s - double(host[b * stride + j * ld + i])) / (n * (n + 1.0)));
            }
        }
        worst_det = std::fmax(worst_det, std::fabs(double(logdet[b]) - det) / std::fmax(1.0, std::fabs(det)));
    }
    std::printf("potrf_own_kernel: n=%-4d batch %-4d tier %-7s residual %.2e log det %.2e\n", n, batch, tier, worst, worst_det);
    return worst < 64 * 1.2e-7 && worst_det < 1e-5 ? 0 : 1;
}

int main() {
    sycl::queue q;
    int bad = 0;
    // Cta<64>, Cta<128> and Blocked<32>, each at the kernel's 256 items.
    for (int n : {20, 100, 300}) bad += run(q, n, 256);
    return bad == 0 ? 0 : 1;
}
