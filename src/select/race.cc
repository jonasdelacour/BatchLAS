// SPDX-License-Identifier: MIT
// The race of docs/design/rules-and-race.md: successive calls of one key run different arms, each a
// correct kernel on the caller's own data, so nothing is copied and only the slower arms cost time.

#include <src/select/race.hh>
#include <src/select/select.hh>
#include <src/util/internal-api.hh>

#include <batchlas/settings.hh>
#include <batchlas/version.hh>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

namespace batchlas::select::race {
namespace {

struct Arm {
    std::string spelling;
    int runs = 0;  // the first is untimed: it pays for the JIT and the module load
    double best_s = 0.0;
    bool dropped = false;
};

struct Entry {
    std::string group, key;   // group: device, op, dtype and the exact keys
    std::vector<double> pos;  // weighted log2 of the log keys
    std::vector<Arm> arms;
    std::string winner;  // empty until settled
    double spent_s = 0.0;  // on this key's calls so far, first launches included
    double calls = 0.0;
    bool cpu = false;
};
using EntryPtr = std::shared_ptr<Entry>;

struct State {
    std::recursive_mutex mu;  // `runnable` sizes an arm, which asks for the arms of the ops inside it
    bool loaded = false;
    std::size_t raced = 0;
    std::map<std::string, EntryPtr> entries;
    std::unordered_map<std::string, EntryPtr> fast;        // entries again, by the unparsed key
    std::map<std::string, std::vector<EntryPtr>> settled;  // by group, for the neighbours
    std::thread::id owner;                                 // one thread times at a time
    int depth = 0;                                         // its nested timed calls
    // Over all keys, in seconds: what first runs cost beyond the leader's time, and the leaders' time to pay for it.
    double first_loss = 0.0, useful = 0.0;
    double nested_loss = 0.0;  // the part of first_loss added inside the outermost timed call
};

State& state() {
    static State s;
    return s;
}

// One flag per timed call open on this thread: a nested call still racing spoils its parents' time.
thread_local std::vector<char> t_spoiled;
thread_local int t_quiet = 0;
// Inside Parts: the winners used so far, by the key without its batch.
thread_local std::optional<std::unordered_map<std::string, std::string>> t_parts;

std::vector<std::string> words(std::string_view s) {
    std::istringstream in{std::string(s)};
    std::vector<std::string> out;
    for (std::string w; in >> w;) out.push_back(std::move(w));
    return out;
}

const std::string* field(const Key& key, std::string_view name) {
    for (const KeyField& f : key)
        if (f.name == name) return &f.value;
    return nullptr;
}

double number(const std::string& s) { return std::strtod(s.c_str(), nullptr); }

// The value of a field, or of a product of fields such as "out*red"; empty if one is missing.
std::string value_of(const Key& key, std::string_view name) {
    const auto star = name.find('*');
    const std::string* first = field(key, name.substr(0, star));
    if (!first || star == std::string_view::npos) return first ? *first : "";
    const std::string rest = value_of(key, name.substr(star + 1));
    return rest.empty() ? "" : std::to_string(number(*first) * number(rest));
}

int scalar_bytes(std::string_view dtype) { return dtype == "float" ? 4 : dtype == "cdouble" ? 16 : 8; }

EntryPtr make_entry(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key) {
    auto e = std::make_shared<Entry>();
    e->cpu = set.cpu;
    std::map<std::string, double, std::less<>> weight;
    for (const std::string& w : words(set.weights)) {
        const auto colon = w.find(':');
        weight[w.substr(0, colon)] = number(w.substr(colon + 1));
    }
    e->group = std::string(device) + "\t" + std::string(set.op) + "\t" + std::string(dtype);
    e->key = e->group + "\t";
    for (const KeyField& f : key) {
        e->key += (&f == key.data() ? "" : " ") + f.name + "=" + f.value;
        if (const auto w = weight.find(f.name); w != weight.end())
            e->pos.push_back(w->second * std::log2(std::max(1.0, number(f.value))));
        else
            e->group += "\t" + f.name + "=" + f.value;
    }
    return e;
}

double distance(const Entry& a, const Entry& b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.pos.size(); ++i) d += std::fabs(a.pos[i] - b.pos[i]);
    return d;
}

// Empty: no cache. One file per release, since a release may change any kernel.
std::filesystem::path cache_file() {
    const EnvValue& env = settings().selection.race_cache;
    if (env.is_set() && !env.value().empty()) return env.value() == "off" ? "" : env.value();
    std::filesystem::path dir;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) dir = xdg;
    else if (const char* home = std::getenv("HOME"); home && *home) dir = std::filesystem::path(home) / ".cache";
    else return {};
    return dir / "batchlas" / ("race-" BATCHLAS_VERSION_STRING ".tsv");
}

// Lines are device, op, dtype, key, winner; any other line (a torn write) is skipped.
void load(State& s) {
    if (std::exchange(s.loaded, true)) return;
    const std::filesystem::path path = cache_file();
    std::ifstream in(path);
    for (std::string line; !path.empty() && std::getline(in, line);) {
        const std::vector<std::string_view> part = select::detail::split(line, '\t');
        const RuleSet* set = part.size() == 5 ? rules_of(part[1]) : nullptr;
        if (!set || part[4].empty()) continue;
        Key key;
        for (const std::string& w : words(part[3]))
            if (const auto eq = w.find('='); eq != std::string::npos)
                key.emplace_back(std::string_view(w).substr(0, eq), std::string_view(w).substr(eq + 1));
        EntryPtr e = make_entry(*set, part[0], part[2], key);
        e->winner = part[4];
        if (s.entries.insert_or_assign(e->key, e).second) s.settled[e->group].push_back(e);
    }
}

// Losing the cache costs a later race, never a result, so a write that fails only warns.
void save(const Entry& e) {
    const std::filesystem::path path = cache_file();
    if (path.empty()) return;
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::app);
    out << (e.key + "\t" + e.winner + "\n") << std::flush;
    if (!out) ::batchlas::detail::warn_once("race_cache", "cannot write the race cache " + path.string());
}

bool settling(const Entry& e, double best) { return e.cpu && best >= kSettlingFrom && best <= kSettlingTo; }

// An arm has had enough timed runs once `runs` exceeds this.
int wanted_runs(const Entry& e, double best) {
    if (settling(e, best)) return kSettlingRuns + kTimedRuns - 1;
    return best > 0.0 && best < kShort ? kShortRuns : kTimedRuns;
}

void settle(State& s, const EntryPtr& e) {
    double best = 0.0;
    for (const Arm& a : e->arms)
        if (a.runs > 1 && (best == 0.0 || a.best_s < best)) best = a.best_s;
    for (const Arm& a : e->arms)
        if (e->winner.empty() && (e->arms.size() == 1 || (a.runs > 1 && a.best_s <= kTie * best)))
            e->winner = a.spelling;
    if (e->winner.empty()) e->winner = e->arms.front().spelling;  // no arm was ever timed
    s.settled[e->group].push_back(e);
}

constexpr std::size_t kMemoCap = 1 << 16;  // distinct shapes before a memo resets

std::string memo_key(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key) {
    std::string out;
    out.reserve(128);
    for (const std::string_view part : {set.op, dtype, device}) (out += part) += '\t';
    for (const KeyField& f : key) (out += f.value) += '\t';
    return out;
}

EntryPtr open(State& s, const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key,
              const std::function<bool(const std::string&)>& runnable) {
    load(s);
    EntryPtr e = make_entry(set, device, dtype, key);
    if (const auto it = s.entries.find(e->key); it != s.entries.end()) return it->second;
    std::vector<std::pair<double, std::string>> near;
    if (const auto g = s.settled.find(e->group); g != s.settled.end())
        for (const EntryPtr& o : g->second)
            if (const double d = distance(*e, *o); d <= kReach) near.emplace_back(d, o->winner);
    std::sort(near.begin(), near.end());
    auto add = [&](const std::string& c) {
        const bool have = std::any_of(e->arms.begin(), e->arms.end(), [&](const Arm& a) { return a.spelling == c; });
        if (!have && e->arms.size() < set.arms && runnable(c)) e->arms.push_back({c});
    };
    // Two neighbours at most: the rest of the arms stay with the rules, so a race can correct a bad streak.
    const std::vector<std::string> order = ranked(set, dtype, key);
    for (const auto& [d, c] : near)
        if (e->arms.size() < 2 && order.size() > 1) add(c);
    for (const std::string& c : order) add(c);
    if (e->arms.empty()) return nullptr;
    s.entries.emplace(e->key, e);
    if (e->arms.size() == 1) settle(s, e);  // nothing to time, nothing to save
    return e;
}

EntryPtr find_or_open(State& s, const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key,
                      const std::function<bool(const std::string&)>& runnable) {
    std::string memo = memo_key(set, device, dtype, key);
    if (const auto it = s.fast.find(memo); it != s.fast.end()) return it->second;
    EntryPtr e = open(s, set, device, dtype, key, runnable);
    if (s.fast.size() >= kMemoCap) s.fast.clear();
    if (e) s.fast.emplace(std::move(memo), e);
    return e;
}

}  // namespace

const RuleSet* race_rules(std::string_view op, bool gpu) {
    const RuleSet* own = rules_of(op, gpu);
    return own ? own : rules_of(op);
}

Mode mode(std::string_view op, bool gpu) {
    const EnvValue& env = settings().selection.select_mode;
    if (settings().selection.tuned_dir.is_set())
        ::batchlas::detail::warn_once("tuned_dir", "BATCHLAS_TUNED_DIR is ignored: there are no tuned tables any more");
    if (!env.is_set() || env.value().empty()) {
        const RuleSet* own = gpu ? nullptr : rules_of(op, false);
        return gpu || (own && own->arms > 1) ? Mode::race : Mode::rules;
    }
    if (env.value() == "rules") return Mode::rules;
    if (env.value() == "race") return Mode::race;
    throw ::batchlas::invalid_argument("select: BATCHLAS_SELECT=\"" + env.value() + "\" is not rules or race");
}

bool holds(std::string_view when, std::string_view dtype, const Key& key) {
    for (const std::string& c : words(when)) {
        if (c == "real" || c == "complex") {
            if ((dtype.front() == 'c') != (c == "complex")) return false;
            continue;
        }
        const auto at = c.find_first_of("<>=!");
        const std::string name = c.substr(0, at), rest = at == std::string::npos ? "" : c.substr(at);
        const bool two = rest.starts_with("<=") || rest.starts_with("!=");
        const std::size_t len = two ? 2 : 1;
        const std::string found = value_of(key, name);
        if ((found.empty() && name != "bytes") || rest.size() <= len || (!two && (rest[0] == '<' || rest[0] == '!')))
            throw ::batchlas::internal_error("select: bad rule condition \"" + c + "\"");
        const std::string value = !found.empty() ? found : std::to_string(scalar_bytes(dtype)), want = rest.substr(len);
        const bool ok = rest[0] == '<'   ? number(value) <= number(want)
                        : rest[0] == '>' ? number(value) > number(want)
                        : rest[0] == '=' ? value == want
                                         : value != want;
        if (!ok) return false;
    }
    return true;
}

std::vector<std::string> ranked(const RuleSet& set, std::string_view dtype, const Key& key) {
    std::vector<std::string> out;
    for (const Rule& r : set.rules) {
        if (!holds(r.when, dtype, key)) continue;
        for (std::string& w : words(r.order))
            if (std::find(out.begin(), out.end(), w) == out.end()) out.push_back(std::move(w));
        if (r.alone) break;
    }
    return out;
}

std::shared_ptr<const std::vector<std::string>> shipped_order(const RuleSet& set, std::string_view dtype,
                                                              const Key& key) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const std::vector<std::string>>> memo;
    const std::string id = memo_key(set, &set == rules_of(set.op) ? "gpu" : "cpu", dtype, key);
    std::lock_guard<std::mutex> lock(mu);
    if (memo.size() >= kMemoCap) memo.clear();
    auto& order = memo[id];
    if (!order) order = std::make_shared<const std::vector<std::string>>(ranked(set, dtype, key));
    return order;
}

Ticket enter(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key,
             const std::function<bool(const std::string&)>& runnable) {
    Ticket t;
    if (set.arms < 2) return t;
    std::string* kept = nullptr;
    if (t_parts) {
        Key any_batch = key;
        std::erase_if(any_batch, [](const KeyField& f) { return f.name == "batch"; });
        kept = &(*t_parts)[memo_key(set, device, dtype, any_batch)];
        if (!kept->empty() && runnable(*kept)) {
            t.tag = "raced";
            t.spelling = *kept;
            return t;
        }
    }
    State& s = state();
    std::unique_lock<std::recursive_mutex> lock(s.mu);
    const EntryPtr e = find_or_open(s, set, device, dtype, key, runnable);
    if (!e) return t;
    if (!e->winner.empty()) {
        lock.unlock();  // a settled entry never changes
        t.tag = "raced";
        if (runnable(e->winner)) t.spelling = e->winner;
        if (kept && kept->empty()) *kept = t.spelling;
        return t;
    }
    // Next: the least-run arm in rule order. A call that is not timed takes the leader so far.
    bool timed = s.depth == 0 || s.owner == std::this_thread::get_id();
    const Arm *pick = nullptr, *lead = nullptr;
    for (Arm& a : e->arms) {
        a.dropped = a.dropped || !runnable(a.spelling);  // can_run may read more than the key, as a stride
        if (a.dropped) continue;
        if (!pick || a.runs < pick->runs) pick = &a;
        if (!lead || (a.runs > 1 && (lead->runs <= 1 || a.best_s < lead->best_s))) lead = &a;
    }
    if (!pick) {  // calls of one key can differ in what runs: with no arm left for all of them, close the race
        settle(s, e);
        return t;
    }
    // Every call but the leader's is a loss, and a first launch that compiles its kernel can lose seconds. Past
    // kFreeLoss the race may lose no more than the leader's own time, so it waits until enough calls have come.
    // First runs are paid for by all keys together: one syev holds dozens of keys, each with kernels to compile.
    const double best = lead->runs > 1 ? lead->best_s : 0.0;
    if (e->spent_s > 2.0 * e->calls * best + kFreeLoss ||
        (!e->cpu && pick->runs == 0 && s.first_loss > s.useful + kFreeLoss)) {
        pick = lead;
        timed = timed && lead->runs <= wanted_runs(*e, best);
    }
    if (!timed) {
        pick = lead;
        if (best > 0.0) ++e->calls, e->spent_s += best;
        if (s.depth == 0) s.useful += best;
    }
    t.tag = "race";
    ++s.raced;
    t.spelling = pick->spelling;
    if (timed) {
        t.entry_ = e;
        t.arm_ = static_cast<std::size_t>(pick - e->arms.data());
    }
    return t;
}

std::string winner(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key) {
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    if (const auto it = s.fast.find(memo_key(set, device, dtype, key)); it != s.fast.end()) return it->second->winner;
    load(s);
    const auto it = s.entries.find(make_entry(set, device, dtype, key)->key);
    return it == s.entries.end() ? std::string{} : it->second->winner;
}

std::vector<std::string> arms(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key,
                              const std::function<bool(const std::string&)>& runnable) {
    std::vector<std::string> out;
    if (set.arms < 2) return out;
    State& s = state();
    std::unique_lock<std::recursive_mutex> lock(s.mu);
    const EntryPtr e = find_or_open(s, set, device, dtype, key, runnable);
    if (!e) return out;
    // Raced in this process: every arm, so a size taken before and after the end of the race agree.
    if (e->arms.empty()) out.push_back(e->winner);
    for (const Arm& a : e->arms) out.push_back(a.spelling);
    lock.unlock();
    std::erase_if(out, [&](const std::string& c) { return !runnable(c); });
    return out;
}

Ticket::Ticket(Ticket&& o) noexcept
    : spelling(std::move(o.spelling)), tag(o.tag), entry_(std::move(o.entry_)), arm_(o.arm_),
      depth_(std::exchange(o.depth_, 0)), t0_(o.t0_) {}

Ticket& Ticket::operator=(Ticket&& o) noexcept {
    spelling = std::move(o.spelling);
    tag = o.tag;
    entry_ = std::move(o.entry_);
    arm_ = o.arm_;
    depth_ = std::exchange(o.depth_, 0);
    t0_ = o.t0_;
    return *this;
}

void Ticket::start() {
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    // Another thread may have started timing since enter(): run untimed then.
    if (!entry_ || (s.depth > 0 && s.owner != std::this_thread::get_id())) {
        entry_.reset();
        return;
    }
    s.owner = std::this_thread::get_id();
    if (s.depth++ == 0) s.nested_loss = 0.0;
    std::fill(t_spoiled.begin(), t_spoiled.end(), 1);
    t_spoiled.push_back(0);
    depth_ = t_spoiled.size();
    t0_ = std::chrono::steady_clock::now();
}

void Ticket::stop() {
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    if (depth_ == 0) return;
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    const bool spoiled = t_spoiled[depth_ - 1] != 0;
    const auto e = std::static_pointer_cast<Entry>(entry_);
    if (!e->winner.empty()) return;
    Arm& a = e->arms[arm_];
    if (!e->cpu || a.runs > 0) ++e->calls, e->spent_s += seconds;
    double lead_s = 0.0;
    for (const Arm& o : e->arms)
        if (o.runs > 1 && (lead_s == 0.0 || o.best_s < lead_s)) lead_s = o.best_s;
    const bool outermost = s.depth == 1;
    if (!e->cpu && ((a.runs == 0 && (!spoiled || outermost)) || (outermost && s.nested_loss > 0.0))) {
        const double loss = std::max(0.0, seconds - lead_s - (outermost ? s.nested_loss : 0.0));
        s.first_loss += loss;
        s.nested_loss += loss;
    }
    if (outermost) s.useful += lead_s;
    if (a.runs > 0 && spoiled) return;
    const int settled_run = settling(*e, lead_s) ? kSettlingRuns + 1 : 2;  // the first time that decides
    if (a.runs++ > 0) a.best_s = a.runs == 2 || a.runs == settled_run ? seconds : std::min(a.best_s, seconds);
    double best = 0.0;
    for (const Arm& o : e->arms)
        if (o.runs > 1 && (best == 0.0 || o.best_s < best)) best = o.best_s;
    const int runs = wanted_runs(*e, best);
    bool done = true;
    for (Arm& o : e->arms) {
        const bool once = o.runs == 2 || o.runs == settled_run;  // one time alone may be an outlier
        if (o.runs > 1 && o.best_s > (once ? kHopeless : kGrossLoser) * best) o.dropped = true;
        done = done && (o.dropped || o.runs > runs);
    }
    if (!done) return;
    settle(s, e);
    save(*e);
}

Ticket::~Ticket() {
    if (depth_ == 0) return;
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    t_spoiled.pop_back();
    --s.depth;
}

Quiet::Quiet(bool on) : on_(on) { t_quiet += on; }
Quiet::~Quiet() { t_quiet -= on_; }
bool Quiet::on() { return t_quiet > 0; }

Parts::Parts(bool split) : owner_(split && !t_parts) {
    if (owner_) t_parts.emplace();
}
Parts::~Parts() {
    if (owner_) t_parts.reset();
}

std::size_t raced_calls() {
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    return s.raced;
}

std::size_t open_races() {
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    return static_cast<std::size_t>(std::count_if(s.entries.begin(), s.entries.end(), [](const auto& e) {
        const Entry& x = *e.second;
        const bool begun = std::any_of(x.arms.begin(), x.arms.end(), [](const Arm& a) { return a.runs > 0; });
        return x.winner.empty() && begun;
    }));
}

void reset() {
    State& s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    s.entries.clear();
    s.fast.clear();
    s.settled.clear();
    s.first_loss = s.useful = 0.0;
    s.loaded = false;
}

}  // namespace batchlas::select::race
