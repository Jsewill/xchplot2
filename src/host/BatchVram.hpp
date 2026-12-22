// Observe driver-reported free memory throughout a batch slice. This also
// catches allocations outside the streaming allocator. A shared adapter's
// counter can move with other workloads. Windows HIP reports process use.
#pragma once

#include "host/GpuBufferPool.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/VramBudget.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <thread>

namespace pos2gpu {

inline std::string vram_sample_notice(uint64_t peak, uint64_t estimate, uint64_t limit, bool strict)
{
    auto const result = check_sampled_vram_peak(peak, estimate, strict);
    if (result == VramPeakResult::WithinBudget) return {};
    std::ostringstream text;
    text << "The driver reported a " << peak / 1048576.0 << " MiB drop in free GPU memory. "
         << "The plotting estimate was " << estimate / 1048576.0 << " MiB including the margin. ";
    if (limit) text << "The --max-vram setting is " << limit / 1048576.0 << " MiB. ";
    text << "Other applications can affect shared GPU readings. ";
    if (strict)
        text << "Repeat on an idle GPU, or use --check-vram off for a throughput run.";
    else
        text << "Plotting succeeded. To check the estimate, repeat on an idle GPU with --check-vram on.";
    return text.str();
}

class VramWatchdog {
public:
    using Probe = bool (*)(int, size_t&, size_t&);

    VramWatchdog(int id, bool strict, Probe initial, Probe sample) : strict_(strict)
    {
        size_t total = 0, free = 0;
        if (!initial(id, free, total)) {
            if (strict)
                throw InsufficientVramError("--check-vram on requires a measurable dedicated GPU memory counter. "
                    "Use --check-vram off for a throughput run on this device.");
            return;
        }
        baseline_ = minimum_ = free;
        thread_ = std::thread([this, id, sample] {
            do {
                size_t free = 0, total = 0;
                if (sample(id, free, total)) {
                    sampled_ = true;
                    if (free < minimum_) minimum_ = free;
                }
                if (stop_.load(std::memory_order_relaxed)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            } while (!stop_.load(std::memory_order_relaxed));
        });
    }

    ~VramWatchdog() { stop(); }
    VramWatchdog(VramWatchdog const&) = delete;
    VramWatchdog& operator=(VramWatchdog const&) = delete;

    // Call after successful publication. Failed or cancelled jobs keep
    // their original diagnostic and stop the sampler on destruction.
    uint64_t report(std::string const& label, std::string const& pipeline, uint64_t model,
                    uint64_t scratch, uint64_t margin, bool verbose)
    {
        if (!thread_.joinable()) return 0;
        stop();
        if (!sampled_) {
            if (strict_)
                throw InsufficientVramError(label + " VRAM assertion failed: the driver stopped reporting free memory. "
                    "Check the GPU driver or use --check-vram off for a throughput run.");
            if (verbose) std::fprintf(stderr, "%s vram: the driver stopped reporting free GPU memory.\n", label.c_str());
            return 0;
        }
        uint64_t const peak = baseline_ - minimum_;
        auto const declared = vram_peak_with_margin(vram_peak_with_margin(model, scratch), margin);
        auto const mib = [](uint64_t bytes) { return bytes / 1048576.0; };
        if (verbose) std::fprintf(stderr,
            "%s vram: peak %.1f MiB drop in free GPU memory (%.1f MiB at start, %.1f MiB minimum). "
            "%s estimate %.1f MiB (%.1f model + %.1f match scratch + %.1f margin).\n",
            label.c_str(), mib(peak), mib(baseline_), mib(minimum_), pipeline.c_str(),
            mib(declared), mib(model), mib(scratch), mib(margin));

        auto const notice = vram_sample_notice(peak, declared, plot_runtime_options().max_vram, strict_);
        if (!notice.empty()) {
            if (strict_) throw InsufficientVramError(label + " VRAM assertion failed: " + notice);
            std::fprintf(stderr, "%s vram: WARNING: %s\n", label.c_str(), notice.c_str());
        }
        return peak;
    }

private:
    bool strict_, sampled_ = false;
    size_t baseline_ = 0, minimum_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;

    void stop()
    {
        stop_.store(true, std::memory_order_relaxed);
        if (thread_.joinable()) thread_.join();
    }
};

} // namespace pos2gpu
