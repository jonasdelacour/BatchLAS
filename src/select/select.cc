// SPDX-License-Identifier: MIT
#include <src/select/select.hh>

#include <src/util/internal-api.hh>
#include <src/util/resident_capacity.hh>

#include <batchlas/settings.hh>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace batchlas::select {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::optional<Op> op_from_name(std::string_view op) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(Op::COUNT); ++i) {
        const auto o = static_cast<Op>(i);
        if (op_name(o) == op) return o;
    }
    return std::nullopt;
}

// The runtime spelling of dtype_name<T>, for a trace line that has only the shape's ScalarKind.
std::string_view dtype_from_scalar(ScalarKind s) {
    switch (s) {
        case ScalarKind::F32: return dtype_name<float>();
        case ScalarKind::F64: return dtype_name<double>();
        case ScalarKind::C32: return dtype_name<std::complex<float>>();
        case ScalarKind::C64: return dtype_name<std::complex<double>>();
    }
    return "?";
}

std::mutex& state_mutex() {
    static auto* m = new std::mutex();  // leaked: choose() may run from static destructors
    return *m;
}

struct OrderState {
    std::map<std::string, testing::Order, std::less<>> by_op;
    std::atomic<bool> any{false};  // asked on every call, unlocked
};

OrderState& orders() {
    static auto* s = new OrderState();  // leaked, as the mutex
    return *s;
}

struct Decision {
    std::string op, spelling, tag;
};

struct PinEntry {
    std::string first, second;  // op, pin text
    bool strict = false;
};
thread_local std::vector<PinEntry> t_pins;
thread_local std::vector<Decision> t_decisions;
thread_local int t_depth = 0;

std::string indent() { return std::string(static_cast<std::size_t>(2 * t_depth), ' '); }

}  // namespace

Device device_from_key(std::string_view key) {
    Device d;
    d.key = std::string(key);
    d.family = d.key;
    if (key.rfind("sm_", 0) == 0) {
        d.family = "sm";
    } else if (key.rfind("gfx", 0) == 0) {
        d.family = "gfx";
    } else if (key == "rocm") {
        d.family = "gfx";  // Device has no gcnArchName query yet
    } else if (key.rfind("intel", 0) == 0) {
        d.family = "intel";
    } else if (key.rfind("apple", 0) == 0) {
        d.family = "apple";
    }
    return d;
}

std::string apple_device_key(std::string_view device_name) {
    std::string key;
    for (const char c : device_name) {
        if (std::isalnum(static_cast<unsigned char>(c)))
            key += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (!key.empty() && key.back() != '_')
            key += '_';
    }
    while (!key.empty() && key.back() == '_') key.pop_back();
    if (key.rfind("apple", 0) != 0) key = key.empty() ? "apple" : "apple_" + key;
    return key;
}

const Device& describe(const batchlas::Device& dev, Backend b, bool has_vendor) {
    static auto* memo = new std::map<std::tuple<int, std::size_t, int, bool>, Device>();
    const auto k = std::make_tuple(static_cast<int>(dev.type), dev.idx, static_cast<int>(b), has_vendor);
    {
        std::lock_guard<std::mutex> lock(state_mutex());
        if (auto it = memo->find(k); it != memo->end()) return it->second;
    }
    const bool is_gpu = dev.type == DeviceType::GPU;
    std::string key = "gpu";
    if (!is_gpu) key = "cpu";
    else if (b == Backend::CUDA && dev.cuda_compute_capability() > 0)
        key = "sm_" + std::to_string(dev.cuda_compute_capability());
    else if (b == Backend::ROCM) key = "rocm";
    else if (dev.get_vendor() == Vendor::INTEL) key = "intel";
    // Only acpp's Metal backend exposes an Apple GPU; its key names the chip.
    const bool metal = is_gpu && dev.get_vendor() == Vendor::APPLE;
    if (metal) key = apple_device_key(dev.get_name());
    Device d = device_from_key(key);
    d.is_gpu = is_gpu;
    d.has_sg32 = dev.supports_sub_group_size(32);
    d.has_vendor = has_vendor;
    // acpp's host device reports SIZE_MAX ("unbounded"); a plain cast would make it negative.
    d.slm_budget = static_cast<std::int64_t>(std::min<std::size_t>(
        resident::device_slm_budget(static_cast<std::size_t>(dev.get_property(DeviceProperty::LOCAL_MEM_SIZE))),
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())));
    d.max_wg = static_cast<int>(dev.get_property(DeviceProperty::MAX_WORK_GROUP_SIZE));
    d.scratch_budget = static_cast<std::int64_t>(std::min<std::size_t>(
        {static_cast<std::size_t>(dev.get_property(DeviceProperty::MAX_MEM_ALLOC_SIZE)),
         static_cast<std::size_t>(dev.get_property(DeviceProperty::GLOBAL_MEM_SIZE)) / 4,
         static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())}));
    if (metal) {
        // impl::local_mem_scratch_per_item and impl::kMetalMaxGlobalRange (src/sycl/), which
        // this sycl-free TU cannot include; resident_capacity_tests holds the two to agree.
        d.slm_per_item = 8;
        d.max_groups_yz = 0xffffffffll;
    }
    std::lock_guard<std::mutex> lock(state_mutex());
    return memo->emplace(k, std::move(d)).first->second;
}

namespace detail {

bool trace_enabled() noexcept { return settings().diagnostics.select_trace; }

bool order_replaced(std::string_view op) {
    if (!orders().any) return false;
    std::lock_guard<std::mutex> lock(state_mutex());
    return orders().by_op.contains(op);
}

std::shared_ptr<const std::vector<std::string>> order_of(std::string_view op, std::string_view dtype, const Key& key,
                                                         bool gpu) {
    if (orders().any) {
        std::lock_guard<std::mutex> lock(state_mutex());
        if (const auto it = orders().by_op.find(op); it != orders().by_op.end())
            return std::make_shared<const std::vector<std::string>>(it->second(dtype, key));
    }
    const race::RuleSet* set = race::rules_of(op, gpu);
    return set ? race::shipped_order(*set, dtype, key) : nullptr;
}

void note_decision(std::string_view op, std::string spelling, std::string tag) {
    Decision dec{std::string(op), std::move(spelling), std::move(tag)};
    for (auto& d : t_decisions)
        if (d.op == op) {
            d = std::move(dec);
            return;
        }
    t_decisions.push_back(std::move(dec));
}

void warn_pin_fallback(std::string_view op, std::string_view word, const Device& d) {
    const std::string w(word);
    ::batchlas::detail::warn_once(w + ":" + std::string(op), std::string(op) + " pinned \"" + w + "\", but no " + w +
                                                              " candidate can run this shape on " + d.key +
                                                              "; using the automatic choice");
}

std::optional<std::string> pin_text(std::string_view op, std::string* source) {
    std::string text;
    if (auto it = std::find_if(t_pins.rbegin(), t_pins.rend(), [&](const auto& p) { return p.first == op; });
        it != t_pins.rend()) {
        text = it->second;
        *source = "ScopedPin";
    } else if (RoutingSettings::index_of(op) < RoutingSettings::ops.size()) {
        const char* raw = settings().routing.route(op).get();
        *source = RoutingSettings::env_name(op);
        if (!raw) return std::nullopt;
        text = raw;
    } else {
        return std::nullopt;
    }
    text = std::string(trim(text));
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (text.empty()) return std::nullopt;
    return text;
}

void push_pin(std::string_view op, std::string text, bool strict) {
    t_pins.push_back({std::string(op), std::move(text), strict});
}

bool pin_strict(std::string_view op) {
    const auto it = std::find_if(t_pins.rbegin(), t_pins.rend(), [&](const auto& p) { return p.first == op; });
    return it != t_pins.rend() && it->strict;
}

void pop_pin(std::string_view op) {
    const auto it = std::find_if(t_pins.rbegin(), t_pins.rend(), [&](const auto& p) { return p.first == op; });
    if (it != t_pins.rend()) t_pins.erase(std::next(it).base());
}

bool trace_open(std::string_view op, const std::string& spelling, bool vendor, const coverage::Shape& shape,
                const NativeFacts& facts, const Key& fields) {
    if (coverage::dynamic_enabled()) {
        if (const auto o = op_from_name(op)) {
            coverage::Shape s = shape;
            s.op = *o;
            coverage::record_choice(*o, s.scalar, s.backend, s, vendor ? "vendor" : "native",
                                    spelling.c_str(), facts.existed, facts.supported);
        }
    }
    if (!trace_enabled()) return false;
    const auto dec = std::find_if(t_decisions.begin(), t_decisions.end(),
                                  [&](const Decision& d) { return d.op == op && d.spelling == spelling; });
    std::string line = indent() + std::string(op) + " " + std::string(dtype_from_scalar(shape.scalar));
    if (fields.empty()) line += " n=" + std::to_string(shape.n) + " batch=" + std::to_string(shape.batch);
    for (const KeyField& f : fields) line += " " + f.name + "=" + f.value;
    line += " -> " + spelling;
    if (dec != t_decisions.end()) {
        line += "  [" + dec->tag + "]";
        t_decisions.erase(dec);
    } else {
        line += "  [untraced]";
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    ++t_depth;
    return true;
}

void trace_close() {
    if (t_depth > 0) --t_depth;
}

}  // namespace detail

namespace testing {

void set_order(std::string_view op, Order order) {
    std::lock_guard<std::mutex> lock(state_mutex());
    orders().by_op.insert_or_assign(std::string(op), std::move(order));
    orders().any = true;
}

void clear_orders() {
    std::lock_guard<std::mutex> lock(state_mutex());
    orders().by_op.clear();
    orders().any = false;
}

void reset_warnings() { ::batchlas::detail::reset_warnings(); }

}  // namespace testing

}  // namespace batchlas::select
