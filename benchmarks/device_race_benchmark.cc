// SPDX-License-Identifier: MIT
// PROTOTYPE: how close device::race_tier gets to the fastest tier, and what the race costs.
//
//   device_race_benchmark [scale=1] [trials=3]
//
// Per shape: every fitting tier is timed in turn (the reference), then the race runs `trials` times
// from scratch on the same data. One CSV line per shape and one per tier. The batch is scale * 2^25
// matrix elements, at most 65536 * scale matrices, float only. Inputs are restored before every launch, untimed.
#include <batchlas/device/lapack.hh>
#include <batchlas/device/race.hh>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace batchlas;
namespace dv = batchlas::device;
namespace tr = batchlas::device::tier;

namespace {

double size_scale = 1;
int trials = 3;

using Chol = dv::routine::potrf<Uplo::Lower>;
using Eig = dv::routine::syev<JobType::EigenVectors, Uplo::Lower>;
template <class T, int W> using Wide = tr::Blocked<32, dv::l3::cfg::ForWidth<T, W>>;
// syev's own list has one any-size tier, 256 items wide: these are its four widths, narrowest first.
template <class T>
using EigTiers = tr::list<tr::Cta<4>, tr::Cta<8>, tr::Cta<16>, tr::Cta<32>, Wide<T, 32>, Wide<T, 64>, Wide<T, 128>, Wide<T, 256>>;

template <class Tier, class La> std::string tier_name() {
    const std::string n = std::to_string(Tier::n_max);
    if constexpr (tr::is_reg_v<Tier>) return "Reg" + n;
    else if constexpr (tr::is_cta_v<Tier>) return "Cta" + n;
    else return "Blocked-w" + std::to_string(La::wg_size);
}

double since(std::chrono::steady_clock::time_point t0) {
    return 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class Routine, class T, class List> void shape(sycl::queue& q, int n, const char* type) {
    const int batch = static_cast<int>(size_scale * std::min(65536.0, 33554432.0 / (n * n)));
    const std::size_t nn = std::size_t(n) * n, all = nn * batch;
    constexpr bool eig = std::is_same_v<Routine, Eig>;
    // 64 different matrices, symmetric and, for potrf, diagonally dominant.
    std::vector<T> host(nn * 64);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uni(-1, 1);
    for (int k = 0; k < 64; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) {
                T* a = host.data() + nn * k;
                a[j * n + i] = a[i * n + j] = T(uni(rng) + (!eig && i == j ? n : 0));
            }
    T* const a = sycl::malloc_device<T>(all, q);
    T* const saved = sycl::malloc_device<T>(all, q);
    T* const w = sycl::malloc_device<T>(std::size_t(n) * batch, q);
    int* const info = sycl::malloc_device<int>(batch, q);
    for (int b = 0; b < batch; b += 64) q.copy(host.data(), saved + nn * b, nn * std::min(64, batch - b)).wait();

    const dv::DeviceLimits lim = dv::DeviceLimits::of(q.get_device());
    std::vector<dv::detail::TierRace::Arm> fits = dv::detail::race_arms<Routine, T>(lim, n, 99, List{});
    std::size_t gbytes = 16;
    const auto room = [&]<class Tier>(Tier) {
        gbytes = std::max(gbytes, dv::launch<Routine, Tier, T>::buffer_size(n).global_bytes * batch);
        return sycl::event{};
    };
    for (const auto& f : fits) dv::detail::visit_at(f.tier, room, List{});
    std::byte* const global = sycl::malloc_device<std::byte>(gbytes, q);

    std::string ran;
    const auto launch = [&]<class Tier>(Tier) {
        using La = dv::launch<Routine, Tier, T>;
        ran = tier_name<Tier, La>();
        const auto size = La::buffer_size(n);
        return q.submit([&](sycl::handler& h) {
            auto local = dv::local_workspace<La>(h, size);
            h.parallel_for(La::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(La::sg_size) {
                const auto ex = La::exec(it);
                const auto slot = La::slot(it, batch);
                const int b = slot.live ? slot.b : batch - 1;  // never point past the batch
                const auto A = dv::mat(a + nn * b, n, n, n);
                const auto ws = La::workspace(it, local, global, size);
                int got;
                if constexpr (eig) got = La::run(ex, A, dv::vec(w + std::size_t(n) * b, n), ws, dv::SyevOptions<T>{}, slot.live);
                else got = La::run(ex, A, ws, slot.live);
                if (slot.live && ex.leader()) info[b] = got;
            });
        });
    };
    const auto fresh = [&] { q.copy(saved, a, all).wait(); };
    int failed = 0;
    std::vector<int> status(batch);
    const auto check = [&] {
        q.copy(info, status.data(), batch).wait();
        for (int s : status) failed += s != 0;
    };

    // The reference: 1 + 9 rounds over the tiers, the first dropped, every other one backwards.
    std::vector<std::vector<double>> ms(fits.size());
    std::vector<std::string> names(fits.size());
    for (int r = 0; r < 10; ++r)
        for (std::size_t k = 0; k < fits.size(); ++k) {
            const std::size_t i = r % 2 ? fits.size() - 1 - k : k;
            fresh();
            const auto t0 = std::chrono::steady_clock::now();
            dv::detail::visit_at(fits[i].tier, launch, List{}).wait();
            if (r > 0) ms[i].push_back(since(t0));
            names[i] = ran;
            if (r == 0) check();
        }
    std::vector<double> mid;
    for (auto& v : ms) mid.push_back(median(v));
    const double best = *std::min_element(mid.begin(), mid.end());
    for (std::size_t i = 0; i < mid.size(); ++i)
        std::printf("tier,%s,%s,%d,%d,%s,%.4f,%.3f\n", Routine::name, type, n, batch, names[i].c_str(), mid[i], mid[i] / best);

    const auto time_of = [&](const std::string& s) { return mid[std::find(names.begin(), names.end(), s) - names.begin()]; };
    std::vector<double> lost, launches;
    std::vector<std::string> won;
    for (int t = 0; t < trials; ++t) {
        dv::reset_tier_races();
        double spent = 0;
        int count = 0;
        for (;; ++count) {
            fresh();
            const std::size_t before = dv::raced_tier_launches();
            const auto t0 = std::chrono::steady_clock::now();
            dv::race_tier<Routine, T, List>(q, n, batch, launch).wait();
            if (dv::raced_tier_launches() == before) break;  // settled: this one ran the winner
            spent += since(t0);
        }
        check();
        won.push_back(ran);
        launches.push_back(count);
        lost.push_back(spent - count * best);
    }
    double worst = 0;
    std::string winners;
    for (const std::string& s : won) worst = std::max(worst, time_of(s) / best), winners += (winners.empty() ? "" : "|") + s;
    std::printf("race,%s,%s,%d,%d,%s,%.4f,first %.3f,won %.3f,launches %.0f,lost_ms %.3f,%s,failed %d\n", Routine::name, type, n, batch,
                names[std::min_element(mid.begin(), mid.end()) - mid.begin()].c_str(), best, mid[0] / best, worst, median(launches),
                median(lost), winners.c_str(), failed);
    std::fflush(stdout);
    for (void* p : {(void*)a, (void*)saved, (void*)w, (void*)info, (void*)global}) sycl::free(p, q);
}

template <class T> void all(sycl::queue& q, const char* type) {
    for (int n : {4, 8, 12, 16, 24, 32, 48, 64, 96, 128}) shape<Chol, T, dv::tiers_t<Chol, T>>(q, n, type);
    for (int n : {8, 16, 24, 32, 48, 64, 96, 128, 192}) shape<Eig, T, EigTiers<T>>(q, n, type);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) size_scale = std::atof(argv[1]);
    if (argc > 2) trials = std::atoi(argv[2]);
    sycl::queue q{sycl::property::queue::in_order{}};
    std::printf("# %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    all<float>(q, "float");
}
