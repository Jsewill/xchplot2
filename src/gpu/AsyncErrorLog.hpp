// AsyncErrorLog.hpp — worker diagnostics for asynchronous backend errors.
//
// Deliberately free of any SYCL include so non-GPU code (the plot writer, in
// particular) can ask "did the device fault during this run?" without taking a
// dependency on the backend. SyclBackend.hpp's async_error_handler is the only
// writer; everything else reads.
//
// Why this exists: a backend that fails every kernel launch and a backend that
// runs every kernel but miscompiles it converge on the SAME downstream symptom
// — a phase that produced too little output — and the correct response to each
// is the opposite of the other. One is a driver/device fault that parity tests
// cannot reproduce; the other is exactly what parity tests are for. Without a
// record that launches failed, every consumer downstream is left guessing, and
// they guessed wrong: an Intel Arc that lost its device mid-run was reported as
// an AMD codegen bug, twice, in two different places.

#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <functional>
#include <initializer_list>
#include <vector>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pos2gpu {

struct AsyncErrorLog {
    std::atomic<unsigned> count{0};
    std::mutex            mu;
    std::string           first, device_loss;   // guarded by mu
    bool                  allocation_only = true; // guarded by mu
    std::string_view      loss_backend;         // native backend of device_loss, guarded by mu
    std::string           backend;              // immutable while registered
    std::atomic<bool>     generating{false};
    std::function<void()> wake;
};

// A worker's queues can invoke their handlers on another thread. Capture
// the generating worker's record and bind it while handling those errors.
inline std::shared_ptr<AsyncErrorLog>& scoped_async_errors()
{
    thread_local std::shared_ptr<AsyncErrorLog> value;
    return value;
}
struct ScopedAsyncErrors {
    std::shared_ptr<AsyncErrorLog> previous;
    explicit ScopedAsyncErrors(std::shared_ptr<AsyncErrorLog> value) noexcept
        : previous(std::move(scoped_async_errors())) { scoped_async_errors() = std::move(value); }
    ~ScopedAsyncErrors() { scoped_async_errors() = std::move(previous); }
    ScopedAsyncErrors(ScopedAsyncErrors const&) = delete;
    ScopedAsyncErrors& operator=(ScopedAsyncErrors const&) = delete;
};

inline std::string_view lost_gpu_backend(std::string_view error) noexcept
{
    auto has = [&](std::initializer_list<char const*> names) {
        for (auto name : names) if (error.find(name) != error.npos) return true;
        return false;
    };
    if (has({"ZE_RESULT_ERROR_DEVICE_LOST", "0x70000001", "ze:1879048193)"})) return "level_zero";
    if (has({"CUDA_ERROR_CONTEXT_IS_DESTROYED", "CUDA_ERROR_ILLEGAL_ADDRESS", "CUDA_ERROR_LAUNCH_FAILED",
             "cudaErrorIllegalAddress", "cudaErrorLaunchFailure", "CUDA:700)", "CUDA:709)", "CUDA:719)"})) return "cuda";
    if (has({"hipErrorContextIsDestroyed", "hipErrorIllegalAddress", "hipErrorLaunchFailure",
             "hipErrorLaunchTimeOut", "hipErrorAssert",
             "HIP:700)", "HIP:702)", "HIP:709)", "HIP:710)", "HIP:719)"})) return "hip";
    // Metal can reject further submissions after repeated command-buffer failures.
    if (has({"kIOGPUCommandBufferCallbackErrorSubmissionsIgnored"})) return "metal";
    return {};
}
inline bool is_gpu_device_loss(std::string_view message) noexcept { return !lost_gpu_backend(message).empty(); }

inline bool is_gpu_allocation_error(std::string_view message) noexcept
{
    for (auto marker : {"OUT_OF_DEVICE_MEMORY", "OUT_OF_HOST_MEMORY", "OUT_OF_MEMORY", "OutOfMemory",
                        "MemoryAllocation", "ze:1879048195)", "ze:1879048194)", "CUDA:2)", "HIP:2)"})
        if (message.find(marker) != message.npos) return true;
    return false;
}

struct WorkerErrorRegistration
{
    static auto& registry()
    {
        struct Registry { std::mutex mutex; std::vector<AsyncErrorLog*> workers; };
        static Registry value;
        return value;
    }
    AsyncErrorLog& log;
    WorkerErrorRegistration(AsyncErrorLog& entry, std::string backend, std::function<void()> wake) : log(entry)
    {
        auto& list = registry(); std::lock_guard lock(list.mutex);
        log.backend = std::move(backend); log.wake = std::move(wake); list.workers.push_back(&log);
    }
    ~WorkerErrorRegistration()
    {
        auto& list = registry(); std::lock_guard lock(list.mutex); std::erase(list.workers, &log);
        log.wake = {}; log.backend.clear();
    }
    WorkerErrorRegistration(WorkerErrorRegistration const&) = delete;
    WorkerErrorRegistration& operator=(WorkerErrorRegistration const&) = delete;
};

inline std::shared_ptr<AsyncErrorLog>& worker_error_log()
{
    thread_local std::shared_ptr<AsyncErrorLog> local;
    return scoped_async_errors() ? scoped_async_errors() : local;
}

inline std::shared_ptr<AsyncErrorLog> capture_async_errors()
{
    auto& log = worker_error_log();
    if (!log) log = std::make_shared<AsyncErrorLog>();
    return log;
}

inline AsyncErrorLog& async_errors() { return *capture_async_errors(); }

// Compute workers already register their queues for device-loss recovery.
// Ordinary generation registers for the interval in which its output could
// be affected. A sharded plot can own queues from several backends.
struct ActiveGpuOutput {
    AsyncErrorLog& log = async_errors();
    std::optional<WorkerErrorRegistration> registration;
    explicit ActiveGpuOutput(std::string_view backend)
    {
        if (log.backend.empty()) {
            registration.emplace(log, std::string(backend), nullptr);
            log.generating.store(true);
        }
    }
    ~ActiveGpuOutput() { if (registration) log.generating.store(false); }
};

inline std::string_view queue_error_backend(std::string_view message) noexcept
{
    auto has = [&](std::initializer_list<char const*> names) {
        for (auto name : names) if (message.find(name) != message.npos) return true;
        return false;
    };
    if (has({"CUDA:", "cuda_", "cudaError", "CUDA_ERROR_"})) return "cuda";
    if (has({"HIP:", "hip_", "hipError"})) return "hip";
    if (has({"ze:", "ze_", "ZE_RESULT_"})) return "level_zero";
    if (has({"ocl:", "ocl_", "CL:", "CL_OUT_OF_"})) return "opencl";
    if (has({"metal:", "metal_", "kIOGPUCommandBufferCallbackError"})) return "metal";
    return {};
}

// Record one async backend error. noexcept: diagnostics must never be the
// thing that kills a run.
inline void record_async_error(char const* what, std::string_view queue_backend = {}) noexcept
{
    try {
        auto& reported = async_errors();
        auto const backend = what ? lost_gpu_backend(what) : std::string_view{};
        auto record = [&](AsyncErrorLog& log) {
            {
                std::lock_guard lock(log.mu);
                log.count.fetch_add(1, std::memory_order_relaxed);
                log.allocation_only &= what && is_gpu_allocation_error(what);
                if (log.first.empty() && what) log.first = what;
                if (log.device_loss.empty() && !backend.empty())
                {
                    log.loss_backend = backend;
                    auto const message = std::string_view(what);
                    log.device_loss = message.substr(message.size() > 240 ? message.size() - 240 : 0);
                }
            }
            if (!backend.empty() && log.wake) log.wake();
        };
        if (backend.empty() && queue_backend.empty()) { record(reported); return; }
        // AdaptiveCpp pops a process-wide async list into the queue that happens
        // to wait first. A native error names its backend, not necessarily that
        // queue's device. Fence all in-flight lanes of that backend when ambiguous.
        auto& list = WorkerErrorRegistration::registry(); std::lock_guard lock(list.mutex);
        auto const source = backend.empty() && what ? queue_error_backend(what) : backend;
        auto matches = [&](AsyncErrorLog const& log) {
            return source.empty() || log.backend == source || log.backend == "*";
        };
        bool any = false, reporting_lane = false;
        for (auto* log : list.workers) if (matches(*log) && log->generating.load()) {
            record(*log); any = true; reporting_lane |= log == &reported;
        }
        if (!reporting_lane && !reported.backend.empty() && matches(reported)) { record(reported); any = true; }
        if (!any && !backend.empty())
            for (auto* log : list.workers) if (matches(*log)) { record(*log); any = true; }
        if (reported.backend.empty() && (queue_backend.empty() || source.empty() || source == queue_backend))
            record(reported);
    } catch (...) {
    }
}

inline unsigned async_error_count() noexcept
{
    auto const& log = worker_error_log();
    return log ? log->count.load(std::memory_order_relaxed) : 0;
}

inline std::string async_device_loss(std::string_view backend = {})
{
    auto& log = async_errors();
    if (!log.count.load(std::memory_order_relaxed)) return {};
    std::lock_guard lock(log.mu);
    return backend.empty() || log.loss_backend == backend ? log.device_loss : std::string{};
}

inline void clear_worker_allocation_error()
{
    auto& log = async_errors();
    std::lock_guard lock(log.mu);
    if (!log.allocation_only || !log.device_loss.empty()) return;
    log.first.clear();
    log.count.store(0, std::memory_order_relaxed);
}

// A worker can receive the exception on a different thread. Preserve the
// native device loss even when the first queue error was recoverable.
struct GpuOutputError : std::runtime_error {
    std::string device_loss;
    GpuOutputError(std::string const& message, std::string const& loss)
        : std::runtime_error(message), device_loss(loss) {}
};

inline void check_gpu_output(std::string_view phase = {}, std::string_view operation = {})
{
    if (!async_error_count()) return;
    auto& log = async_errors();
    std::lock_guard lock(log.mu);
    auto const count = log.count.load(std::memory_order_relaxed);
    if (!count) return;
    std::string message = "GPU output reported an asynchronous backend error";
    if (!phase.empty()) {
        message += " while completing ";
        message += phase;
        if (!operation.empty()) { message += " / "; message += operation; }
    }
    if (count > 1) message += " (first of " + std::to_string(count) + ")";
    message += ": " + log.first;
    if (!log.device_loss.empty() && log.first.find(log.device_loss) == std::string::npos)
        message += "\nDevice loss: " + log.device_loss;
    if (log.loss_backend == "level_zero")
        message += "\nLevel Zero lost the GPU. On Linux, check the xe or i915 kernel log for an engine reset.";
    if (log.loss_backend == "hip")
        message += "\nHIP reported a GPU execution failure. On Linux, check the amdgpu kernel log for a reset "
                   "before retrying. Use --devices cpu to continue without the GPU.";
    throw GpuOutputError(message, log.device_loss);
}

}  // namespace pos2gpu
