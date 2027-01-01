// SPDX-License-Identifier: MIT
#include <src/backends/host_batch.hh>

#include <cblas.h>
#include <dlfcn.h>
#include <lapacke.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>

namespace batchlas::detail {
namespace {

using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// The thread controls of whichever BLAS is linked, or null. BatchLAS names no BLAS at build time, and
// Python loads it out of the global scope, so they are looked up through the library that holds it.
struct BlasThreads {
    int (*omp_get)() = nullptr;
    void (*omp_set)(int) = nullptr;
    int (*omp_nested)() = nullptr;
    int (*openblas_get)() = nullptr;
    void (*openblas_set)(int) = nullptr;
    int (*mkl_get)() = nullptr;
    int (*mkl_set_local)(int) = nullptr;

    static const BlasThreads& get() {
        static const BlasThreads found;
        return found;
    }

    // As many as the BLAS itself would use, so its own settings (OMP_NUM_THREADS...) hold here too.
    int count() const {
        if (omp_nested && omp_nested()) return 1;
        if (mkl_get) return mkl_get();
        if (omp_get) return omp_get();
        if (openblas_get) return openblas_get();
        if (const char* set = std::getenv("OMP_NUM_THREADS")) {
            if (const int n = std::atoi(set); n > 0) return n;
        }
        return static_cast<int>(std::thread::hardware_concurrency());
    }

private:
    BlasThreads() {
        for (void* function : {reinterpret_cast<void*>(&cblas_sgemm), reinterpret_cast<void*>(&LAPACKE_ssyev)}) {
            Dl_info where{};
            if (!dladdr(function, &where) || !where.dli_fname) continue;
            void* library = dlopen(where.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
            if (!library) library = dlopen(nullptr, RTLD_LAZY);  // linked into the program itself
            if (!library) continue;
            find(library, "omp_get_max_threads", omp_get);
            find(library, "omp_set_num_threads", omp_set);
            find(library, "omp_in_parallel", omp_nested);
            find(library, "openblas_get_num_threads", openblas_get);
            find(library, "openblas_set_num_threads", openblas_set);
            find(library, "MKL_Get_Max_Threads", mkl_get);
            find(library, "MKL_Set_Num_Threads_Local", mkl_set_local);
        }
    }

    template <typename F>
    static void find(void* library, const char* name, F& function) {
        if (function) return;
        void* const own = dlsym(library, name);
        if (!own) return;
        // A second OpenMP runtime in the process may answer the BLAS's calls instead.
        void* const global = dlsym(RTLD_DEFAULT, name);
        function = reinterpret_cast<F>(global ? global : own);
    }
};

// One BLAS thread on this thread. OpenBLAS has one setting for the whole process: only the caller sets it.
class OneBlasThread {
public:
    explicit OneBlasThread(bool caller) : caller_(caller) {
        if (blas_.mkl_set_local) mkl_ = blas_.mkl_set_local(1);
        if (blas_.openblas_get && blas_.openblas_set && caller_) openblas_ = blas_.openblas_get();
        if (blas_.omp_get && blas_.omp_set) omp_ = blas_.omp_get();
        if (openblas_ > 1) blas_.openblas_set(1);
        if (omp_ > 1) blas_.omp_set(1);
    }
    ~OneBlasThread() {
        if (!caller_) return;
        if (openblas_ > 1) blas_.openblas_set(openblas_);
        if (omp_ > 1) blas_.omp_set(omp_);
        if (blas_.mkl_set_local) (void)blas_.mkl_set_local(mkl_);
    }
    OneBlasThread(const OneBlasThread&) = delete;
    OneBlasThread& operator=(const OneBlasThread&) = delete;

private:
    const BlasThreads& blas_ = BlasThreads::get();
    bool caller_;
    int openblas_ = 0, omp_ = 0, mkl_ = 0;
};

constexpr double kStartUs = 30.0;  // what each started thread costs the caller
constexpr double kJoinUs = 60.0;   // what waiting for them to end costs
constexpr double kLongWork = 3e6;  // more work than one core does in 50 us
constexpr double kVeryLongWork = 2e8;  // from here a BLAS gets much out of many threads
constexpr double kNever = 1e30;
constexpr double kWorthUs = 300.0; // less work than this ends sooner without them

double start_cost(int threads) { return threads * kStartUs + kJoinUs; }

// One batch shared by several threads, each with one BLAS thread.
struct Shared {
    int end;
    double alone_us;  // per item, in the loop the threads replace
    HostItem run;
    void* context;
    int threads;
    Clock::time_point start = Clock::now();
    std::atomic<int> next;
    std::atomic<int> done{0};
    std::atomic<bool> lost{false};
    std::mutex lock;
    std::exception_ptr error{};

    Shared(int from, int to, double alone, HostItem item, void* item_context, int count)
        : end(to), alone_us(alone), run(item), context(item_context), threads(count), next(from) {}

    // An OpenBLAS call that takes the process-wide buffer lock can be slower on many threads than on one.
    bool losing(int finished) const {
        const double elapsed = us_since(start);
        return finished >= 4 * threads && elapsed > 2 * start_cost(threads) &&
               elapsed > (finished + threads) * alone_us;
    }

    // Pieces take about kStartUs, fewer near the end, so that all threads end together.
    void help() noexcept {
        const int most = std::max(1, static_cast<int>(std::min(1e6, kStartUs / std::max(alone_us, 1e-3))));
        try {
            for (int from = next.load(); from < end && !lost;) {
                const int to = from + std::clamp((end - from) / (4 * threads), 1, most);
                if (!next.compare_exchange_weak(from, to)) continue;
                for (int i = from; i < to; ++i) run(context, i);
                if (losing(done += to - from)) lost = true;
                from = next.load();
            }
        } catch (...) {
            lost = true;
            const std::lock_guard hold(lock);
            if (!error) error = std::current_exception();
        }
    }
};

void spread(Shared& work) {
    const OneBlasThread one(true);
    std::vector<std::thread> helpers;
    helpers.reserve(static_cast<std::size_t>(work.threads - 1));
    try {
        for (int t = 1; t < work.threads; ++t) {
            helpers.emplace_back([&work] {
                const OneBlasThread own(false);
                work.help();
            });
        }
    } catch (const std::system_error&) {
        // No more threads to be had: those that started, and this one, do the work.
    }
    work.help();
    for (auto& helper : helpers) helper.join();
    if (work.error) std::rethrow_exception(work.error);
}

}  // namespace

void host_batch(int batch, HostWork work, HostItem run, void* context, HostBatchMemory& memory) {
    int next = 0;
    const auto alone = [&](int to) {
        while (next < to) run(context, next++);
    };
    if (batch < 2) return alone(batch);
    static std::mutex busy;  // a second caller at the same time finds the cores taken
    const bool work_is_long = work.multiplications > kLongWork;
    const auto spread_rest = [&](int most, double item_us) {
        const int left = batch - next;
        // k threads take k * kStartUs + left * item_us / k.
        const double best = std::sqrt(left * item_us / kStartUs);
        const int count = static_cast<int>(std::clamp(best, 2.0, double(std::max(2, std::min(most, left)))));
        Shared shared(next, batch, item_us, run, context, count);
        spread(shared);
        next = std::min(shared.next.load(), batch);
        const double took = us_since(shared.start), loop = left * item_us;
        // Short batches also lose to the cost of starting threads, which says nothing about the items.
        const bool slower = took > loop && loop > 4 * start_cost(count);
        if (!work_is_long && (took < loop || slower || shared.lost)) memory.note(item_us, slower || shared.lost);
    };

    if (work_is_long) {
        // Worth it without timing. Whole matrices can leave threads idle in the last round, so products need
        // enough rounds; a factorization gains little from threads of its own unless it is very large.
        const int threads = BlasThreads::get().count();
        const std::unique_lock hold(busy, std::try_to_lock);
        const int least = work.product                             ? 4 * threads
                          : work.multiplications > kVeryLongWork ? threads / 2 + 1
                                                                 : std::min(4, threads / 2 + 1);
        if (threads < 2 || !hold || batch < least) return alone(batch);
        spread_rest(threads, kNever);
        return;
    }

    // An OpenBLAS starts threads for factorizations far too small for them.
    std::unique_lock<std::mutex> hold(busy, std::defer_lock);
    std::optional<OneBlasThread> one;
    int threads = 0;
    if (!work.product && work.multiplications > 1e4 && hold.try_lock()) {
        threads = BlasThreads::get().count();
        one.emplace(true);
    }
    // The first items run in a plain loop, and show what the rest will take.
    double item_us = 0, spent = 0;
    auto before = Clock::now();
    for (int step = 1; next < batch && spent < kStartUs; step *= 4) {
        const int from = next;
        alone(step < batch - next ? next + step : batch);
        const auto after = Clock::now();
        const double took = std::chrono::duration<double, std::micro>(after - before).count();
        before = after;
        spent += took;
        const double each = took / (next - from);
        item_us = item_us > 0 ? std::min(item_us, each) : each;  // cold caches and hiccups only add
    }
    const int left = batch - next;
    if (left < 2 || left * item_us < kWorthUs) return alone(batch);
    if (threads == 0) threads = BlasThreads::get().count();
    // One matrix after another on all threads may be faster than each on its own with threads to spare.
    if (threads < 2 || (work.product && left < threads) || (!hold && !hold.try_lock())) return alone(batch);
    // A try that loses costs about twice the start, so this keeps such tries to a tenth of the time.
    if (memory.advises_against(item_us, left * item_us, 20 * start_cost(threads))) return alone(batch);
    spread_rest(threads, item_us);
    alone(batch);
}

}  // namespace batchlas::detail
