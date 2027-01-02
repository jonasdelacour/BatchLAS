// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief PROTOTYPE: race_tier, with_tier's choice settled by timing the caller's own launches.
 * @ingroup api_device_launch
 *
 * Early launches of one shape run the tiers that fit in turn, each on the caller's real data; later
 * ones take the fastest. What is timed is the whole callable, so the caller's own work counts too.
 * State is per call site, process-wide and in memory only.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <batchlas/device/tier.hh>

namespace batchlas::device {

namespace detail {
// One shape's race. The rules are src/select/race.cc's: an untimed first run, then 2 timed runs (5
// under 0.2 ms); far-behind arms leave early; a tie keeps the list's order.
struct TierRace {
    struct Arm {
        std::size_t tier;  // index in the list
        int runs = 0;
        double best = 0;  // seconds; set from the second run on
        bool out = false;
    };
    std::vector<Arm> arms;
    bool settled = false;
    bool timing = false;  // one launch is timed at a time; the others take the leader

    Arm& leader() {
        Arm* lead = nullptr;
        for (Arm& a : arms)
            if (!a.out && (!lead || (a.runs > 1 && (lead->runs < 2 || a.best * 1.03 < lead->best)))) lead = &a;
        return *lead;
    }
    Arm& next() {
        Arm* pick = nullptr;
        for (Arm& a : arms)
            if (!a.out && (!pick || a.runs < pick->runs)) pick = &a;
        return *pick;
    }
    void record(Arm& a, double seconds) {
        if (a.runs++ > 0) a.best = a.runs == 2 ? seconds : std::min(a.best, seconds);
        const double best = leader().best;
        const int wanted = best < 2e-4 ? 6 : 3;
        settled = true;
        for (Arm& o : arms) {
            if (o.runs > 1 && o.best > (o.runs == 2 ? 8.0 : 1.5) * best) o.out = true;
            settled = settled && (o.out || o.runs >= wanted);
        }
    }
    // An arm whose launch threw leaves, unless it is the last one.
    void failed(Arm& a) {
        a.out = std::any_of(arms.begin(), arms.end(), [&](const Arm& o) { return &o != &a && !o.out; });
    }
};

struct TierRaces {
    std::mutex mu;
    int epoch = 0;
    std::unordered_map<sycl::device, std::map<std::pair<int, int>, TierRace>> shapes;  // by n and batch
};
inline std::atomic<int> tier_race_epoch{0};
inline std::atomic<std::size_t> tier_race_launches{0};

// One per routine, list and callable type: a lambda's type is its call site.
template <class Routine, class Scalar, class List, class F> TierRaces& tier_races() {
    static TierRaces r;
    return r;
}

template <class Routine, class Scalar, class... Tiers>
std::vector<TierRace::Arm> race_arms(const DeviceLimits& lim, int n, std::size_t most, tier::list<Tiers...>) {
    std::vector<TierRace::Arm> arms;
    std::size_t i = 0;
    ((tier_fits<Routine, Tiers, Scalar>(lim, n) && arms.size() < most ? arms.push_back({i}) : void(), ++i), ...);
    return arms;
}
template <class F, class... Tiers> sycl::event visit_at(std::size_t at, F& f, tier::list<Tiers...>) {
    sycl::event e;
    std::size_t i = 0;
    ((i++ == at ? void(e = f(Tiers{})) : void()), ...);
    return e;
}
}  // namespace detail

/// @brief The most tiers one race_tier race tries: the first that fit, in list order.
/// @ingroup api_device_launch
inline constexpr std::size_t race_tier_arms = 4;

/// @brief The launches race_tier has timed in this process: a call that adds none has settled.
/// @ingroup api_device_launch
/// @return the count
inline std::size_t raced_tier_launches() { return detail::tier_race_launches; }

/// @brief Forgets every race_tier race of this process.
/// @ingroup api_device_launch
inline void reset_tier_races() { ++detail::tier_race_epoch; }

/// @brief Host side, PROTOTYPE: with_tier, with the tier settled by timing f's own launches.
/// @ingroup api_device_launch
///
/// While a shape (device, n, batch) is racing, the call waits for q before and after f; once it has
/// settled it only calls f. Anything else that changes the kernel's time should be a call of its own.
/// @tparam Routine a routine tag from device::routine
/// @tparam Scalar the scalar type
/// @tparam List the tiers to race, likeliest first (default: the routine's tiers_t)
/// @tparam F a callable taking a tier by value and returning the sycl::event of its launch
/// @param q the queue f submits to
/// @param n the order of the problem
/// @param batch the number of matrices
/// @param f the callable that launches the kernel for the chosen tier
/// @param name the routine name for the error message (default: `Routine::name`)
/// @return the event f returned
/// @throws batchlas::invalid_argument `"<name>: no device tier admits n=<n>"` when no tier does
template <class Routine, class Scalar, class List = tiers_t<Routine, Scalar>, class F>
sycl::event race_tier(sycl::queue& q, int n, int batch, F&& f, const char* name = Routine::name) {
    auto& races = detail::tier_races<Routine, Scalar, List, std::remove_cvref_t<F>>();
    std::unique_lock lock(races.mu);
    if (const int now = detail::tier_race_epoch; races.epoch != now) {
        // A timed launch of another thread still holds a reference into the map: reset between calls.
        races.shapes.clear();
        races.epoch = now;
    }
    detail::TierRace& race = races.shapes[q.get_device()][{n, batch}];
    if (race.arms.empty()) {
        race.arms = detail::race_arms<Routine, Scalar>(DeviceLimits::of(q.get_device()), n, race_tier_arms, List{});
        race.settled = race.arms.size() == 1;
    }
    if (race.arms.empty())
        throw batchlas::invalid_argument(std::string(name) + ": no device tier admits n=" + std::to_string(n));
    if (race.settled || race.timing) {
        const std::size_t at = race.leader().tier;
        lock.unlock();
        return detail::visit_at(at, f, List{});
    }
    detail::TierRace::Arm& arm = race.next();
    race.timing = true;
    lock.unlock();
    try {
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event e = detail::visit_at(arm.tier, f, List{});
        e.wait();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        lock.lock();
        race.record(arm, seconds);
        race.timing = false;
        ++detail::tier_race_launches;
        return e;
    } catch (...) {
        if (!lock.owns_lock()) lock.lock();
        race.failed(arm);
        race.timing = false;
        throw;
    }
}

}  // namespace batchlas::device
