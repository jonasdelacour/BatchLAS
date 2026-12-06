// SPDX-License-Identifier: MIT
#include <algorithm>
#include <src/queue.hh>
#include <src/sycl/local_mem.hh>
#include <cstdio>
#include <map>
#include <mutex>
#include <batchlas/backend_config.h>
#include <batchlas/settings.hh>
#include <batchlas/util/sycl-span.hh>

namespace {
class QueueGetEventNoopKernel;
class QueueEnqueueNoopKernel;
class QueueExternalWorkBarrierKernel;
}  // namespace

// Out-of-line members must be in namespace batchlas; the kernel-name tags above stay global on
// purpose. evidence: docs/design/runtime-internals.md#runtime-internals-namespace-placement-of-out-of-line-definitions
namespace batchlas {

Event::Event() : impl_(std::make_unique<EventImpl>(sycl::event())) {}
Event::Event(EventImpl&& impl) : impl_(std::make_unique<EventImpl>(std::move(impl))) {}
Event& Event::operator=(Event&& other) {
    impl_ = std::move(other.impl_);
    return *this;
}
Event& Event::operator=(EventImpl&& impl) {
    impl_ = std::make_unique<EventImpl>(std::move(impl));
    return *this;
}

Event::Event(Event&& other) = default;

Event::~Event() = default;

void Event::wait() const {impl_->wait();}

std::optional<std::pair<std::uint64_t, std::uint64_t>> Event::profiling_command_start_end_ns() const {
    try {
        const auto start = impl_->get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end = impl_->get_profiling_info<sycl::info::event_profiling::command_end>();
        return std::make_pair(static_cast<std::uint64_t>(start), static_cast<std::uint64_t>(end));
    } catch (...) {
        return std::nullopt;
    }
}

EventImpl* Event::operator ->() const {return impl_.get();}
EventImpl& Event::operator *() const {return *impl_;}

namespace {
// An Apple GPU through acpp Metal: no fp64, and no double kernels can be JIT-compiled for it.
bool is_metal_gpu(const Device& dev) {
    if (dev.type != DeviceType::GPU || dev.supports_fp64()) return false;
    return impl::is_metal(impl::backend_of(QueueImpl::device_arrays.at(static_cast<int>(dev.type)).at(dev.idx)));
}

// acpp at adaptivity level 0 JITs every kernel of a translation unit at the first launch,
// so one double kernel in the TU fails every float launch there.
void require_metal_adaptivity(const Device& dev) {
    if (!is_metal_gpu(dev) || impl::acpp_adaptivity_level() != 0) return;
    throw batchlas::unsupported(
        "BatchLAS: ACPP_ADAPTIVITY_LEVEL=0 cannot run on " + dev.get_name() +
        ": AdaptiveCpp then JITs every kernel of a translation unit together, including the "
        "double kernels Metal cannot compile. Unset it or use level 1 or higher.");
}
}  // namespace

// configure() closes at the first Queue; every ROOT constructor must call note_queue_constructed().
// evidence: docs/design/runtime-internals.md#runtime-internals-the-settings-loader
Queue::Queue() : device_(Device::default_device()), in_order_(true) {
    batchlas::detail::note_queue_constructed();
    require_metal_adaptivity(device_);
    impl_ = std::make_unique<QueueImpl>(device_, in_order_);
}

Queue::Queue(Device dev, bool in_order) : device_(dev), in_order_(in_order) {
    batchlas::detail::note_queue_constructed();
    require_metal_adaptivity(device_);
    impl_ = std::make_unique<QueueImpl>(dev, in_order);
}

Queue::Queue(Device dev, batchlas::Backend backend, bool in_order) : Queue(dev, in_order) {
    set_backend(backend);
}

Queue::Queue(const Queue& base, bool in_order)
    : device_(base.device_), in_order_(in_order), backend_(base.backend_), resolved_backend_(base.resolved_backend_) {
    batchlas::detail::note_queue_constructed();
    impl_ = std::make_unique<QueueImpl>(base.impl_->get_context(), base.impl_->get_device(), device_, in_order_);
}

namespace detail {
struct SyclQueueSource {
    const sycl::context& ctx;
    const sycl::device& dev;
};
}  // namespace detail

Queue::Queue(Device logical, bool in_order, const detail::SyclQueueSource& src)
    : device_(logical), in_order_(in_order) {
    batchlas::detail::note_queue_constructed();
    require_metal_adaptivity(device_);
    impl_ = std::make_unique<QueueImpl>(src.ctx, src.dev, device_, in_order_);
}

namespace detail {
struct SyclInteropAccess {
    static Queue make(const sycl::context& ctx, const sycl::device& dev, bool in_order) {
        const auto& all = QueueImpl::device_arrays;
        for (size_t t = 0; t < all.size(); ++t) {
            for (size_t i = 0; i < all[t].size(); ++i) {
                if (all[t][i] != dev) continue;
                const auto in_ctx = ctx.get_devices();
                bool member = std::find(in_ctx.begin(), in_ctx.end(), dev) != in_ctx.end();
#if BATCHLAS_SYCL_IMPL_ACPP
                // acpp adds its host device to every context: the cpu belongs only to a cpu-only one.
                if (dev.is_cpu())
                    member = member && std::all_of(in_ctx.begin(), in_ctx.end(), [](const sycl::device& d) { return d.is_cpu(); });
#endif
                if (!member) {
                    throw batchlas::device_error("queue_from_sycl: the device is not part of the given context");
                }
                return Queue(Device(i, static_cast<DeviceType>(t)), in_order, SyclQueueSource{ctx, dev});
            }
        }
        throw batchlas::device_error(
            "queue_from_sycl: the device is not one of Device::get_devices(type) (a sub-device or a "
            "device outside the runtime's root device list cannot back a BatchLAS Queue)");
    }
};
}  // namespace detail

Queue queue_from_sycl(const sycl::context& ctx, const sycl::device& dev, bool in_order) {
    return detail::SyclInteropAccess::make(ctx, dev, in_order);
}

bool Queue::backend_available(batchlas::Backend backend) {
    using batchlas::Backend;
    switch (backend) {
        case Backend::CUDA:   return BATCHLAS_HAS_CUDA_BACKEND;
        case Backend::ROCM:   return BATCHLAS_HAS_ROCM_BACKEND;
        case Backend::MKL:    return false;
        case Backend::NETLIB: return BATCHLAS_HAS_HOST_BACKEND;
        case Backend::SYCL:   return BATCHLAS_HAS_SYCL_BACKEND;
        // Auto is a request, not a backend; MAGMA has no dispatch target, so
        // claiming it is available would be a lie that only surfaces at the call.
        default: return false;
    }
}

void Queue::set_backend(batchlas::Backend backend) {
    if (backend != batchlas::Backend::Auto && !backend_available(backend)) {
        throw batchlas::unsupported(
            std::string("Queue::set_backend: backend ") + std::string(batchlas::to_string(backend)) +
            " is not compiled into this build of BatchLAS.");
    }
    // NETLIB still launches its native kernels on the queue's device, double ones included.
    if (backend == batchlas::Backend::NETLIB && is_metal_gpu(device_)) {
        throw batchlas::unsupported(
            "Queue::set_backend: backend NETLIB on " + device_.get_name() +
            " is not supported: its native kernels include double ones, which Metal cannot run. "
            "Use a CPU Queue for host LAPACK.");
    }
    backend_ = backend;
    resolved_backend_ = batchlas::Backend::Auto;  // re-resolve on next query
}

batchlas::Backend Queue::backend() const {
    using batchlas::Backend;
    if (backend_ != Backend::Auto) return backend_;
    if (resolved_backend_ != Backend::Auto) return resolved_backend_;

    // Resolve Auto from the device: prefer the vendor's own stack, fall back to
    // the host implementation, which is the only one guaranteed to run anywhere.
    Backend choice = Backend::Auto;
    if (device_.type == DeviceType::GPU) {
        const Vendor vendor = device_.get_vendor();
        if (vendor == Vendor::NVIDIA && backend_available(Backend::CUDA)) {
            choice = Backend::CUDA;
        } else if (vendor == Vendor::AMD && backend_available(Backend::ROCM)) {
            choice = Backend::ROCM;
        } else if (vendor == Vendor::INTEL && backend_available(Backend::MKL)) {
            choice = Backend::MKL;
        } else if (backend_available(Backend::SYCL)) {
            choice = Backend::SYCL;  // native kernels only, e.g. an Apple GPU through acpp Metal
        }
    }
    if (choice == Backend::Auto && backend_available(Backend::NETLIB)) {
        choice = Backend::NETLIB;
    }
    if (choice == Backend::Auto) {
        throw batchlas::unsupported("Queue::backend: no backend compiled into this build can serve this device.");
    }
    resolved_backend_ = choice;
    return choice;
}

Queue::~Queue() = default;
Queue::Queue(Queue&& other) = default;

// Written out on purpose: this path skips ~Queue, so per-queue state must live in QueueImpl (never a
// side table keyed on impl_). evidence: docs/design/runtime-internals.md#runtime-internals-the-per-queue-workspace-arena
Queue& Queue::operator=(Queue&& other) {
    if (this == &other) return *this;
    device_ = other.device_;
    in_order_ = other.in_order_;
    backend_ = other.backend_;
    resolved_backend_ = other.resolved_backend_;
    impl_ = std::move(other.impl_);
    return *this;
}

#if BATCHLAS_SYCL_IMPL_ACPP
// acpp's wait() only registers a failure; report it here, where DPC++ has already thrown it.
// evidence: docs/design/sycl-implementations.md#sycl-impl-asynchronous-errors
void Queue::wait() const {
    impl_->wait();
    impl::throw_async_errors(*impl_);
}
void Queue::wait_and_throw() const { wait(); }
#else
void Queue::wait() const {impl_->wait();}
void Queue::wait_and_throw() const {impl_->wait_and_throw();}
#endif

batchlas::WorkspaceLease Queue::workspace(size_t bytes) {
    auto loan = impl_->arena_.acquire(*impl_, bytes);
    return batchlas::WorkspaceLease(this, loan.ptr, loan.bytes, loan.block, loan.offset, loan.seq);
}

bool Queue::is_device_accessible(const void* ptr) const {
    if (ptr == nullptr) return false;
    // On a host/CPU device, ordinary host memory is exactly what the kernels
    // read, so a non-USM pointer is correct there and must not be rejected.
    if (impl_->get_device().is_cpu()) return true;
    return sycl::get_pointer_type(ptr, impl_->get_context()) != sycl::usm::alloc::unknown;
}

void Queue::require_device_accessible(const void* ptr, const char* what) const {
    if (is_device_accessible(ptr)) return;

    std::string msg = std::string("BatchLAS: ") + what +
        " points to memory that is not reachable from this Queue's device (" +
        impl_->get_device().get_info<sycl::info::device::name>() + ").\n";
    if (ptr == nullptr) {
        msg += "The pointer is null.\n";
    } else {
        msg += "It looks like ordinary host memory -- a std::vector, new[] or malloc.\n"
               "A MatrixView/Span takes a bare pointer and cannot check this at\n"
               "construction, and reaching the device with it would abort the process\n"
               "inside the runtime rather than throw.\n";
    }
    msg += "Use memory the device can reach:\n"
           "  - let Matrix<T, MatrixFormat::Dense> own it (it allocates USM shared,\n"
           "    which you can still fill and read directly from the host), or\n"
           "  - allocate with sycl::malloc_device/malloc_shared/malloc_host";
    msg += impl::is_cuda(impl::backend_of(impl_->get_device()))
               ? ", or\n    cudaMalloc/cudaMallocManaged on CUDA.\n"
               : ".\n";
    msg += "See 'Where the memory has to live: the USM contract' in docs/cpp-api.md.";
    throw batchlas::invalid_argument(msg);
}

size_t Queue::workspace_capacity() const { return impl_->arena_.capacity(); }

bool Queue::trim_workspace() { return impl_->arena_.trim(*impl_); }

Span<std::byte> WorkspaceLease::span() const & { return Span<std::byte>(ptr_, size_); }
WorkspaceLease::operator Span<std::byte>() const & { return span(); }

void WorkspaceLease::release() noexcept { release_(/*diagnose_out_of_order=*/true); }

void WorkspaceLease::release_(bool diagnose_out_of_order) noexcept {
    if (!queue_) return;

    // Drain an OUT-OF-ORDER queue only when this release makes bytes re-servable. Does not order
    // against a derived queue. evidence: docs/design/runtime-internals.md#runtime-internals-the-per-queue-workspace-arena
    if (!queue_->in_order() && queue_->impl_->arena_.release_reclaims(seq_)) {
        try {
            queue_->wait();
        } catch (...) {
            // ~WorkspaceLease calls this, and move-assignment is noexcept, so
            // throwing here would terminate. A failure the runtime surfaces at
            // this wait is not this lease's failure and will be reported again
            // at the caller's next wait/wait_and_throw on the same queue.
        }
    }

    queue_->impl_->arena_.release(block_, offset_, seq_, diagnose_out_of_order);
    queue_ = nullptr;
    ptr_ = nullptr;
    size_ = 0;
    seq_ = 0;
}

QueueImpl* Queue::operator->() const {
    return impl_.get();
}

QueueImpl& Queue::operator*() const {
    return *impl_;
}

void Queue::enqueue(Event& event) {
    enqueue(static_cast<const Event&>(event));
}

void Queue::enqueue(const Event& event) {
    if (event.impl_.get() == nullptr) return;
    // Ensure the queue is ordered after `event`.
    // A command group with only depends_on() is not guaranteed to create an actual
    // scheduling node on all backends. Use a barrier when available, else fall
    // back to a no-op kernel.
    try {
        std::vector<sycl::event> deps{static_cast<sycl::event>(*event)};
#if BATCHLAS_SYCL_IMPL_ACPP
        // acpp's barrier node orders nothing after it on an out-of-order queue: QueueImpl makes each
        // later submission depend on it instead (pending_), chained across repeated enqueues.
        if (const sycl::event* prev = impl_->pending()) deps.push_back(*prev);
#endif
        sycl::event e = impl::submit_barrier(*impl_, deps);
        impl_->last_event_ = e;
#if BATCHLAS_SYCL_IMPL_ACPP
        if (!in_order_) impl_->pending_ = e;
#endif
        return;
    } catch (const sycl::exception&) {
    }
    sycl::event e = impl_->submit([&](sycl::handler& h) {
        h.depends_on(static_cast<sycl::event>(*event));
        h.single_task<QueueEnqueueNoopKernel>([] {});
    });
#if BATCHLAS_SYCL_IMPL_ACPP
    if (!in_order_) impl_->pending_ = e;
#else
    (void)e;
#endif
}

Event Queue::get_event() const {
    // For in-order queues, the last submitted event is ordered after all
    // previously enqueued work. Returning it avoids submitting an extra
    // barrier/no-op kernel, which can be very expensive on some backends.
    if (in_order_ && impl_->last_event_.has_value()) {
        EventImpl event = sycl::event(*impl_->last_event_);
        return event;
    }

    // For out-of-order queues (or if no work has been submitted yet), return an
    // event that is ordered after all previously enqueued work.
    // Submitting an unnamed `single_task` can fail under AOT/kernel-bundle
    // builds ("No kernel named ... was found"), especially on CUDA backends.
    try {
        sycl::event e = impl::submit_barrier(*impl_);
        impl_->last_event_ = e;
        EventImpl event = std::move(e);
        return event;
    } catch (const sycl::exception&) {
        // Some backends (notably certain CUDA/UR stacks) don't support
        // ext_oneapi_submit_barrier and may throw unsupported-feature errors.
    }
    EventImpl event = impl_->submit([&](sycl::handler& h) {
        h.single_task<QueueGetEventNoopKernel>([] {});
    });
    return event;
}

Event Queue::create_event_after_external_work() {
    // Always create a new barrier event, never use the cached last_event_.
    // This ensures the returned event properly depends on external library calls
    // (cuBLAS, rocBLAS, etc.) that execute on the stream but don't update last_event_.
    try {
        sycl::event e = impl::submit_barrier(*impl_);
        impl_->last_event_ = e;
        EventImpl event = std::move(e);
        return event;
    } catch (const sycl::exception&) {
    }
    EventImpl event = impl_->submit([&](sycl::handler& h) {
        h.single_task<QueueExternalWorkBarrierKernel>([] {});
    });
    return event;
}

std::vector<Device> Device::get_devices(DeviceType type) {
    std::vector<Device> devices(QueueImpl::device_arrays.at(static_cast<int>(type)).size());
    std::generate(devices.begin(), devices.end(),
        [i = size_t{0}, type]() mutable { return Device(i++, type); });
    return devices;
}

std::string Device::get_name() const  {
    return QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx).get_info<sycl::info::device::name>();
}

Vendor Device::get_vendor() const {
    return str_to_vendor(QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx).get_info<sycl::info::device::vendor>());
}

size_t Device::get_property(DeviceProperty property) const {
    auto d = QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx);

    switch (int(property)) {
        case 0: return d.get_info<sycl::info::device::max_work_group_size>();
        case 1: return d.get_info<sycl::info::device::max_clock_frequency>();
        case 2: return d.get_info<sycl::info::device::max_compute_units>();
        case 3: return d.get_info<sycl::info::device::max_mem_alloc_size>();
        case 4: return d.get_info<sycl::info::device::global_mem_size>();
        case 5: return impl::local_mem_bytes(d);
        case 6: return d.get_info<sycl::info::device::max_num_sub_groups>();
        case 7: return d.get_info<sycl::info::device::sub_group_sizes>()[0];
        case 8: return d.get_info<sycl::info::device::mem_base_addr_align>();
        case 9: return d.get_info<sycl::info::device::global_mem_cache_line_size>();
        case 10: return d.get_info<sycl::info::device::global_mem_cache_size>();
        default: throw batchlas::invalid_argument("Device::get_property: unknown DeviceProperty " +
                                                  std::to_string(int(property)));
    }
}

// ENUMERATED, deliberately, rather than compared against case 7 above -- see
// the note on the declaration. Cost is one get_info returning a std::vector,
// i.e. one heap allocation. Selection reads it once per device through the
// memoized select::describe (select::Device::has_sg32); kernels that call it
// directly pay it per call. If a profile ever shows it, memoize HERE, not in the
// header.
bool Device::supports_sub_group_size(size_t size) const {
    const auto& d = QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx);
#if BATCHLAS_SYCL_IMPL_ACPP
    // acpp ignores BATCHLAS_REQD_SG_SIZE: a kernel runs at `size` only if that is the one size.
    const auto sizes = d.get_info<sycl::info::device::sub_group_sizes>();
    return sizes.size() == 1 && sizes[0] == size;
#endif
    for (size_t s : d.get_info<sycl::info::device::sub_group_sizes>()) {
        if (s == size) return true;
    }
    return false;
}

bool Device::supports_fp64() const {
    static std::mutex mu;
    static std::map<std::pair<int, size_t>, bool> memo;
    std::lock_guard<std::mutex> lock(mu);
    auto key = std::make_pair(static_cast<int>(type), idx);
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    const bool fp64 = QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx).has(sycl::aspect::fp64);
    memo.emplace(key, fp64);
    return fp64;
}

int Device::cuda_compute_capability() const {
    static std::mutex mu;
    static std::map<std::pair<int, size_t>, int> memo;
    std::lock_guard<std::mutex> lock(mu);
    auto key = std::make_pair(static_cast<int>(type), idx);
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    const auto& d = QueueImpl::device_arrays.at(static_cast<int>(type)).at(idx);
    int cc = 0;
    if (impl::is_cuda(impl::backend_of(d))) cc = impl::cuda_cc(d);
    memo.emplace(key, cc);
    return cc;
}

}  // namespace batchlas
