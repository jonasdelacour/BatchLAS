// SPDX-License-Identifier: MIT
// How fast every routine of the device API (batchlas/device/lapack.hh) is inside a kernel: one launch
// per routine, in the tier with_tier picks for that size.
//
//   device_api_benchmark [routines=all] [sizes=8,16,32,64,128,256] [reps=9] [mib=6144]
//
// One CSV line per routine and size; us_per_matrix is the median kernel time over the batch. The
// inputs are restored before every launch, untimed. device_api_double_benchmark is the same program for
// double (one type per program: each holds about 80 kernels). Not timed here: the sparse routines, and
// ortho and ritz_values, which have no tier list. evidence: docs/perf/device-la.md#device-la-every-routine
#include <batchlas/device/lapack.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace batchlas;
namespace dv = batchlas::device;
namespace ro = batchlas::device::routine;

namespace {

#if defined(BATCHLAS_DEVICE_BENCH_DOUBLE)  // device_api_double_benchmark (CMakeLists.txt)
using T = double;
constexpr const char* kType = "double";
#else
using T = float;
constexpr const char* kType = "float";
#endif

constexpr Uplo L = Uplo::Lower;
constexpr auto N = Transpose::NoTrans;
constexpr int kDistinct = 64;  // different matrices in a batch

// One matrix's operands, n x n at ld n. What they hold on entry is in Input, or what `prepare` left.
struct Item {
    int n;
    T *a, *b, *c, *v;  // c and v start as the identity
    T *d, *e, *w, *tau, *taup;
    int* ipiv;
    BATCHLAS_DEVICE_INLINE auto sq(T* p) const { return dv::mat(p, n, n, n); }
    BATCHLAS_DEVICE_INLINE auto rhs() const { return dv::mat(b, n, 1, n); }
    BATCHLAS_DEVICE_INLINE auto vec(T* p) const { return dv::vec(p, n); }
    BATCHLAS_DEVICE_INLINE auto off() const { return dv::vec(e, n - 1); }
    BATCHLAS_DEVICE_INLINE auto piv() const { return dv::vec(ipiv, n); }
};

enum class Input { General, Symmetric, Definite };

// The batch's operands and the copy they are restored from.
struct Batch {
    sycl::queue q;
    int n, batch;
    std::size_t elems;
    T *live, *saved;
    int *ipiv, *ipiv_saved, *info;

    static std::size_t elements(int n) { return std::size_t(n) * n * 4 + std::size_t(n) * 5; }
    Batch(sycl::queue queue, int order, int count, Input input)
        : q(queue), n(order), batch(count), elems(elements(order) * count), live(sycl::malloc_device<T>(elems, q)),
          saved(sycl::malloc_device<T>(elems, q)), ipiv(sycl::malloc_device<int>(std::size_t(n) * batch, q)),
          ipiv_saved(sycl::malloc_device<int>(std::size_t(n) * batch, q)), info(sycl::malloc_device<int>(batch, q)) {
        const std::size_t one = elements(n), nn = std::size_t(n) * n;
        std::vector<T> h(one * kDistinct, T(0));
        std::mt19937_64 rng(20270101);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        const auto chi = [&](int k) { return std::sqrt(std::chi_squared_distribution<double>(k)(rng)); };
        for (int k = 0; k < kDistinct; ++k) {
            T* const a = h.data() + one * k;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) a[j * n + i] = T(input != Input::General && i < j ? a[i * n + j] : T(uni(rng)));
            if (input == Input::Definite)
                for (int i = 0; i < n; ++i) a[i * n + i] += T(n);
            for (std::size_t i = 0; i < nn; ++i) a[nn + i] = input == Input::Definite ? a[i] : T(uni(rng));
            for (int i = 0; i < n; ++i) a[2 * nn + i * (n + 1)] = a[3 * nn + i * (n + 1)] = T(1);
            // The condensed form of a random matrix, drawn directly (Dumitriu and Edelman 2002): uniform
            // random entries would deflate far more than what sytrd or gebrd returns.
            T *const d = a + 4 * nn, *const e = d + n;
            const bool sym = input != Input::General;
            for (int i = 0; i < n; ++i) {
                d[i] = T(sym ? std::normal_distribution<double>(0.0, std::sqrt(2.0))(rng) : chi(n - i));
                if (i + 1 < n) e[i] = T(chi(n - 1 - i));
            }
        }
        for (int b = 0; b < batch; b += kDistinct)
            q.copy(h.data(), live + one * b, one * std::min(kDistinct, batch - b)).wait();
        q.fill(ipiv, 0, std::size_t(n) * batch).wait();
        save();
    }
    Batch(const Batch&) = delete;
    ~Batch() {
        for (void* p : {static_cast<void*>(live), static_cast<void*>(saved), static_cast<void*>(ipiv), static_cast<void*>(ipiv_saved),
                        static_cast<void*>(info)})
            sycl::free(p, q);
    }
    void save() {
        q.copy(live, saved, elems).wait();
        q.copy(ipiv, ipiv_saved, std::size_t(n) * batch).wait();
    }
    void restore() {
        q.copy(saved, live, elems).wait();
        q.copy(ipiv_saved, ipiv, std::size_t(n) * batch).wait();
    }
};

struct Timing {
    std::string tier;
    int items = 0, per_group = 0, failed = 0;
    std::vector<double> ms;
};

template <class Tier> std::string tier_name() {
    if constexpr (dv::tier::is_blocked_v<Tier>) return "Blocked<" + std::to_string(Tier::nb) + ">";
    else if constexpr (dv::tier::is_cta_v<Tier>) return "Cta<" + std::to_string(Tier::n_max) + ">";
    else return "Reg<" + std::to_string(Tier::n_max) + ">";
}

// Launches Routine on the batch 1 + reps times and times all but the first. body calls the routine:
// body(launch{}, it, ex, item, ws) returns its info.
template <class Routine, class Body> Timing launch(Batch& o, int reps, Body body) {
    Timing r;
    dv::with_tier<Routine, T>(o.q.get_device(), o.n, [&]<class Tier>(Tier) {
        using La = dv::launch<Routine, Tier, T>;
        r.tier = tier_name<Tier>(), r.items = La::team_items, r.per_group = La::per_group;
        const auto sz = La::buffer_size(o.n);
        auto* gws = sycl::malloc_device<std::byte>(std::max<std::size_t>(sz.global_bytes * o.batch, 16), o.q);
        const int n = o.n, batch = o.batch;
        const std::size_t one = Batch::elements(n), nn = std::size_t(n) * n;
        T* const base = o.live;
        int *const ipiv = o.ipiv, *const info = o.info;
        for (int rep = 0; rep <= reps; ++rep) {
            if (reps > 0) o.restore();
            const auto t0 = std::chrono::steady_clock::now();
            const sycl::event ev = o.q.submit([&](sycl::handler& h) {
                auto slm = dv::local_workspace<La>(h, sz);
                h.parallel_for(La::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(La::sg_size) {
                    const auto ex = La::exec(it);
                    const int b = La::slot(it, batch).b;  // the batch fills every work-group: no dead slots
                    T *const a = base + one * b, *const d = a + 4 * nn;
                    const Item x{n, a, a + nn, a + 2 * nn, a + 3 * nn, d, d + n, d + 2 * n, d + 3 * n, d + 4 * n, ipiv + std::size_t(n) * b};
                    const int got = body(La{}, it, ex, x, La::workspace(it, slm, gws, sz));
                    if (ex.leader()) info[b] = got;
                });
            });
            o.q.wait_and_throw();
            const double host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto end = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (rep > 0) r.ms.push_back(end > start ? double(end - start) * 1e-6 : host);
        }
        std::vector<int> hinfo(batch);
        o.q.copy(info, hinfo.data(), batch).wait();
        r.failed = int(std::count_if(hinfo.begin(), hinfo.end(), [](int i) { return i != 0; }));
        sycl::free(gws, o.q);
    });
    return r;
}

struct Options {
    std::string routines = "all";
    std::vector<int> sizes{8, 16, 32, 64, 128, 256};
    int reps = 9;
    double mib = 6144;
};

struct Runner {
    sycl::queue q;
    Options opt;
    int failures = 0;

    bool wanted(const std::string& name) const {
        return opt.routines == "all" || ("," + opt.routines + ",").find("," + name + ",") != std::string::npos;
    }
    // prepare(batch) turns the input into what the routine takes, such as a factor.
    template <class Routine, class Prepare, class Body> void time(const char* name, Input input, int min_n, Prepare prepare, Body body) {
        if (!wanted(name)) return;
        for (int n : opt.sizes) {
            if (n < min_n) continue;
            std::size_t ws = 0;
            dv::with_tier<Routine, T>(q.get_device(), n, [&]<class Tier>(Tier) { ws = dv::buffer_size<Routine, Tier, T>(n).global_bytes; });
            // Many more matrices than a GPU has compute units, as far as they fit in the memory.
            const int full = n <= 16 ? 16384 : n <= 32 ? 8192 : n <= 64 ? 4096 : n <= 128 ? 2048 : 1024;
            const double each = double(ws) + 2.0 * sizeof(T) * Batch::elements(n);
            const int batch = std::clamp(int(opt.mib * 1048576.0 / each) / kDistinct * kDistinct, kDistinct, full);
            Batch o(q, n, batch, input);
            prepare(o);
            o.save();
            Timing r = launch<Routine>(o, opt.reps, body);
            std::sort(r.ms.begin(), r.ms.end());
            const double ms = r.ms[r.ms.size() / 2];
            std::printf("%s,%s,%d,%d,%s,%d,%d,%.4f,%.5g,%.3f,%d\n", name, kType, n, batch, r.tier.c_str(), r.items, r.per_group, ms,
                        ms * 1e3 / batch, (r.ms.back() - r.ms.front()) / ms, r.failed);
            std::fflush(stdout);
            failures += r.failed > 0;
        }
    }
    template <class Routine, class Body> void time(const char* name, Input input, Body body) {
        time<Routine>(name, input, 1, [](Batch&) {}, body);
    }
};

#define BODY [](auto la, [[maybe_unused]] const sycl::nd_item<1>& it, const auto& ex, const Item& x, const dv::Workspace& ws) BATCHLAS_DEVICE_BODY -> int

void cholesky(Runner& r) {
    const auto factor = BODY { return la.run(ex, x.sq(x.a), ws); };
    const auto prepare = [=](Batch& o) { launch<ro::potrf<L>>(o, 0, factor); };
    r.time<ro::potrf<L>>("potrf", Input::Definite, factor);
    r.time<ro::potrs<L>>("potrs", Input::Definite, 1, prepare, BODY { return la.run(ex, x.sq(x.a), x.rhs(), ws); });
    r.time<ro::posv<L>>("posv", Input::Definite, BODY { return la.run(ex, x.sq(x.a), x.rhs(), ws); });
    r.time<ro::potri<L>>("potri", Input::Definite, 1, prepare, factor);
    r.time<ro::trtri<L, Diag::NonUnit>>("trtri", Input::Definite, factor);
    r.time<ro::lauum<L>>("lauum", Input::Definite, factor);
}

void lu(Runner& r) {
    const auto factor = BODY { return la.run(ex, x.sq(x.a), x.piv(), ws); };
    const auto solve = BODY { return la.run(ex, x.sq(x.a), x.piv(), x.rhs(), ws); };
    const auto prepare = [=](Batch& o) { launch<ro::getrf>(o, 0, factor); };
    r.time<ro::getrf>("getrf", Input::General, factor);
    r.time<ro::getrs<N>>("getrs", Input::General, 1, prepare, solve);
    r.time<ro::gesv>("gesv", Input::General, solve);
    r.time<ro::getri>("getri", Input::General, 1, prepare, BODY { return la.run(ex, x.sq(x.a), x.piv(), x.sq(x.c), ws); });
    r.time<ro::inv>("inv", Input::General, BODY { return la.run(ex, x.sq(x.a), x.sq(x.c), ws); });

    const auto prepare_ldl = [=](Batch& o) { launch<ro::sytrf<L>>(o, 0, factor); };
    r.time<ro::sytrf<L>>("sytrf", Input::Symmetric, factor);
    r.time<ro::sytrs<L>>("sytrs", Input::Symmetric, 1, prepare_ldl, solve);
    r.time<ro::sysv<L>>("sysv", Input::Symmetric, solve);
}

void qr(Runner& r) {
    const auto factor = BODY { return la.run(ex, x.sq(x.a), x.vec(x.tau), ws); };
    const auto prepare = [=](Batch& o) { launch<ro::geqrf>(o, 0, factor); };
    r.time<ro::geqrf>("geqrf", Input::General, factor);
    r.time<ro::orgqr>("orgqr", Input::General, 1, prepare, factor);
    r.time<ro::ormqr<Side::Left, N>>("ormqr", Input::General, 1, prepare,
                                     BODY { return la.run(ex, x.sq(x.a), x.vec(x.tau), x.sq(x.c), ws); });
}

void eigen(Runner& r) {
    constexpr JobType V = JobType::EigenVectors, J = JobType::NoEigenVectors;
    const auto solve = BODY { return la.run(ex, x.sq(x.a), x.vec(x.w), ws); };
    r.time<ro::syev<V, L>>("syev", Input::Symmetric, solve);
    r.time<ro::syevd<V, L>>("syevd", Input::Symmetric, solve);
    r.time<ro::syev<J, L>>("syev_values", Input::Symmetric, solve);
    r.time<ro::syevd<J, L>>("syevd_values", Input::Symmetric, solve);
    r.time<ro::sytrd<L>>("sytrd", Input::Symmetric, BODY { return la.run(ex, x.sq(x.a), x.vec(x.d), x.off(), dv::vec(x.tau, x.n - 1), ws); });
    r.time<ro::steqr<V>>("steqr", Input::Symmetric, BODY { return la.run(ex, x.vec(x.d), x.off(), x.sq(x.c), ws); });
    r.time<ro::stedc<V>>("stedc", Input::Symmetric,
                         BODY { return la.run(ex, x.vec(x.d), x.off(), x.vec(x.w), x.sq(x.c), ws, dv::StedcOptions<T>{}); });
    const auto values = BODY {
        int m = 0;
        dv::StebzOptions<T> opts{};
        opts.iu = x.n - 1;
        return la.run(ex, x.vec(x.d), x.off(), x.vec(x.w), m, ws, opts);
    };
    r.time<ro::stebz>("stebz", Input::Symmetric, values);
    r.time<ro::stein>("stein", Input::Symmetric, 1, [=](Batch& o) { launch<ro::stebz>(o, 0, values); },
                      BODY { return la.run(ex, x.vec(x.d), x.off(), x.vec(x.w), x.n, x.sq(x.c), ws, dv::SteinOptions<T>{}); });
    r.time<ro::sygst<dv::Itype::AinvB, L>>("sygst", Input::Definite, 1,
                                       [](Batch& o) { launch<ro::potrf<L>>(o, 0, BODY { return la.run(ex, x.sq(x.b), ws); }); },
                                       BODY { return la.run(ex, x.sq(x.a), x.sq(x.b), ws); });
}

void svd(Runner& r) {
    constexpr auto All = SvdVectors::All, None = SvdVectors::None;
    const auto reduce = BODY {
        const auto d = x.vec(x.d), tq = x.vec(x.tau), tp = x.vec(x.taup);
        if constexpr (dv::tier::is_cta_v<typename decltype(la)::tier_type>) return la.run(ex, it, x.sq(x.a), d, x.off(), tq, tp, ws);
        else return la.run(ex, x.sq(x.a), d, x.off(), tq, tp, ws);
    };
    r.time<ro::gesvd<All, All>>("gesvd", Input::General, BODY { return la.run(ex, x.sq(x.a), x.vec(x.w), x.sq(x.c), x.sq(x.v), ws); });
    r.time<ro::gesvd<None, None>>("gesvd_values", Input::General, BODY {
        const auto none = dv::mat(x.c, 0, 0, 1);
        return la.run(ex, x.sq(x.a), x.vec(x.w), none, none, ws);
    });
    r.time<ro::gebrd>("gebrd", Input::General, reduce);
    r.time<ro::ormbr<dv::Vect::Q, Side::Left, N>>("ormbr", Input::General, 1, [=](Batch& o) { launch<ro::gebrd>(o, 0, reduce); },
                                              BODY { return la.run(ex, x.sq(x.a), x.vec(x.tau), x.sq(x.c), ws); });
    const auto solve = BODY { return la.run(ex, x.vec(x.d), x.off(), x.vec(x.w), x.sq(x.c), x.sq(x.v), ws); };
    r.time<ro::bdsqr>("bdsqr", Input::General, solve);
    r.time<ro::bdsdc>("bdsdc", Input::General, solve);
}

}  // namespace

int main(int argc, char** argv) try {
    Options opt;
    if (argc > 1) opt.routines = argv[1];
    if (argc > 2) {
        opt.sizes.clear();
        std::istringstream in(argv[2]);
        for (std::string s; std::getline(in, s, ',');) opt.sizes.push_back(std::max(1, std::atoi(s.c_str())));
    }
    if (argc > 3) opt.reps = std::max(1, std::atoi(argv[3]));
    if (argc > 4) opt.mib = std::atof(argv[4]);
    Runner r{sycl::queue{sycl::default_selector_v, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}}, opt};
    std::printf("# %s\nroutine,type,n,batch,tier,work_items,per_group,ms,us_per_matrix,spread,failed\n",
                r.q.get_device().get_info<sycl::info::device::name>().c_str());
    cholesky(r);
    lu(r);
    qr(r);
    eigen(r);
    svd(r);
    return r.failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "device_api_benchmark: %s\n", e.what());
    return 2;
}
