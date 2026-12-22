// Diskless Tiny fallback shared by the native CUDA and SYCL group producers.
#pragma once

#include "host/Cancel.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/GroupGpu.hpp"
#include "host/ReplayLayout.hpp"

#include <algorithm>

namespace group_grow::detail
{
enum class ReplayTransfer { unsupported, direct, staged };

inline uint64_t group_host_peak(GpuProducerPreflight const& profile, GpuProducerOptions const& options)
{
    return options.replay_output_bytes ? profile.borrowed_host_bytes : profile.tiled_host_bytes;
}

// Keep ordinary layouts first. A full raw lease needs a separate output
// because replay retires the match tables a band at a time. The runtime
// allowance belongs to the group producer even while no member is active.
inline void group_replay_profiles(std::vector<GpuProducerPreflight>& profiles,
    int k, int strength, GpuProducerOptions const& options, bool current,
    uint64_t room, uint64_t margin, uint64_t runtime, std::string const& identity, ReplayTransfer transfer)
{
    if (k != 28 || transfer == ReplayTransfer::unsupported ||
        (options.tier != "auto" && options.tier != "tiny")) return;

    namespace layout = pos2gpu::resident::replay;
    constexpr auto output = pos2gpu::resident::capacity * sizeof(uint64_t);
    auto const charge = std::min<uint64_t>(options.replay_output_bytes, output);
    auto const reserved = std::min<uint64_t>(options.reserved_output_bytes, output);
    auto const base = runtime + charge - std::min(reserved, charge);
    auto const host = options.host_workspace_budget;
    if (options.max_vram_bytes) room = std::min(room, options.max_vram_bytes);
    auto const fits = [&](GpuProducerPreflight const& p) {
        return p.device_bytes <= room && (!host || group_host_peak(p, options) <= host);
    };
    if (!options.replay)
    {
        auto const last = std::find_if(profiles.rbegin(), profiles.rend(), fits);
        if (last != profiles.rend())
        {
            if (current) return;
            room = last->device_bytes - 1;
        }
    }
    // A zero grant asks for sizing before the owner has divided up RAM.
    // Use the largest packed host layout for sizing and bound additions
    // even for a caller without a finite RAM limit.
    constexpr auto maximum = layout::Shape(layout::Packing::eighths).host(0);
    auto const budget = host ? std::min(maximum, host - std::min(base, host)) : maximum;
    auto const deferred = std::max(charge, reserved);
    auto const staged = transfer == ReplayTransfer::staged;
    bool added = false;
    for (;;)
    {
        // A windowed rebuild can take minutes. Reserve it for an explicit
        // Tiny request. Other workers may be able to deliver the member first.
        auto choose = [&](uint64_t bytes) {
            return layout::prefer(k, strength, pos2gpu::StreamingTier::Tiny, bytes, room, margin, 1,
                [](auto) { return false; }, staged, options.tier == "tiny");
        };
        auto plan = options.replay ? options.replay : choose(budget);
        // A compact builder and a raw lease both start at the first
        // output tile. Try one pass before charging the destination.
        if (!options.replay && !plan.packed() && deferred && host >= base && budget < maximum)
        {
            auto candidate = choose(budget + deferred);
            if (candidate.packed())
            {
                candidate.released_before_output = layout::Shape(candidate.packing).releasable(candidate);
                if (candidate.host_budget() <= budget + candidate.released_before_output) plan = candidate;
            }
        }
        if (!plan) break;
        auto const peak = layout::peak(strength, plan);
        auto const credit = std::min(deferred, plan.released_before_output);
        if (plan.stage_host != staged || plan.host_budget() > budget + credit || !pos2gpu::vram_fits(room, peak, margin))
            throw pos2gpu::InsufficientVramError("GPU Tiny replay no longer fits its worker grant");
        if (!added)
        {
            if (options.replay) profiles.clear();
            else if (host) std::erase_if(profiles, [&](auto const& p) { return group_host_peak(p, options) > host; });
            added = true;
        }
        auto const tiled = runtime + plan.host_budget();
        profiles.push_back({"tiny", tiled + plan.extra_output_bytes(output), tiled, peak + margin, identity, 0, 0, plan});
        if (current || options.replay) return;
        room = peak + margin - 1;
    }
}

// The producer and worker offer must walk the same tier floors. A live
// selection starts after the pool attempt and also returns its workspace.
struct GroupProfiles
{
    int k, strength;
    GpuProducerOptions const& options;
    uint64_t room, margin, runtime, capacity, transfer_window;
    bool current;
    std::string identity;
    pos2gpu::resident::Workspace* workspace = nullptr;
    std::string_view start{};

    // Only diagnose a failed first choice. A probe or a live downgrade
    // must still be able to return no offers to the scheduler.
    char const* replay_advice(ReplayTransfer transfer) const
    {
        auto trial = options;
        auto fits = [&] {
            std::vector<GpuProducerPreflight> alternatives;
            group_replay_profiles(alternatives, k, strength, trial, true, room, margin, runtime, identity, transfer);
            return !alternatives.empty();
        };
        if (options.tier == "auto")
        {
            trial.tier = "tiny";
            if (fits())
                return "Try --tier tiny to use less memory. It can take several minutes per member.";
            trial.tier = "auto";
        }
        trial.host_workspace_budget = 0;
        if (fits())
            return "This GPU budget can work with more host RAM. Free system memory or raise --max-host-ram if set.";
        return "Free GPU memory or raise --max-vram if set.";
    }

    template<class Tier, class Select, class Peak, class Transfer>
    std::vector<GpuProducerPreflight> collect(Tier tier, Select select, Peak peak, Transfer transfer) const
    {
        std::vector<GpuProducerPreflight> result;
        auto const window = std::min<uint64_t>(capacity * sizeof(uint64_t), transfer_window);
        auto append = [&](char const* tier, uint64_t device, uint64_t host, uint64_t tiled, bool lend)
        {
            if (!pos2gpu::vram_fits(room, device, margin)) return;
            if (!result.empty() && device + margin >= result.back().device_bytes) return;
            result.push_back({tier, host, std::max(tiled, runtime) + (lend ? 0 : window), device + margin, identity});
        };
        if (!workspace && (options.tier == "auto" || options.tier == "pool"))
        {
            auto offer = [&](uint64_t budget) {
                auto const sizing = pos2gpu::GpuBufferPool::sizing_for_budget(k, false, strength, budget);
                append("pool", sizing.device_bytes(), runtime + sizing.pinned_bytes, runtime, false);
            };
            offer(room);
            if (!current && k == 28) offer(0);
            if (current && !result.empty()) return result;
        }
        bool eligible = start.empty();
        for (auto name : {"plain", "compact", "minimal", "tiny", "pinned"})
        {
            // A lower budget can admit a smaller layout of the same tier.
            if (start == name) eligible = true;
            if (!eligible || (options.tier != name && (options.tier != "auto" || std::string_view(name) == "pinned"))) continue;
            if (options.replay) break;
            pos2gpu::streaming_profiles(k, room, margin, current,
                [&](uint64_t available) { return select(name, available); },
                [&](auto const& layout) {
                    auto const packed = layout.workspace;
                    auto const host = peak(name, packed, false);
                    auto const tiled = peak(name, packed, true);
                    append(name, layout.peak, std::max(host, runtime + capacity * sizeof(uint64_t)),
                           tiled, packed.can_lend_output(tier(name)));
                    if (workspace) *workspace = packed;
                });
            if (current && !result.empty()) break;
        }
        if (k == 28 && (options.tier == "auto" || options.tier == "tiny") &&
            (!current || result.empty() || (options.host_workspace_budget &&
             group_host_peak(result.front(), options) > options.host_workspace_budget)))
        {
            auto const path = transfer();
            group_replay_profiles(result, k, strength, options, current, room, margin, runtime, identity, path);
            if (result.empty() && current && workspace && start.empty() && !options.replay && path != ReplayTransfer::unsupported)
                throw pos2gpu::InsufficientVramError("Insufficient memory for k28 plotting with the available host RAM and a VRAM budget of " +
                    pos2gpu::fmt_alloc_bytes(room) + ". " + replay_advice(path));
        }
        if (workspace && !result.empty() && result.front().replay) *workspace = {};
        return result;
    }
};

struct GroupReplay
{
    pos2gpu::replay::Plan plan{};
    std::vector<uint64_t> output;

    void release_output() { std::vector<uint64_t>().swap(output); }

    uint64_t generate(pos2gpu::GpuPipelineConfig const& config, pos2gpu::replay::Consume const& consume,
                      std::function<void()> const& check_job = {})
    {
        auto check = [&] {
            pos2gpu::check_plot_cancelled();
            if (check_job) check_job();
        };
        return pos2gpu::replay::visit([&](auto const& receive) {
            pos2gpu::replay::generate(config, plan, receive, check);
        }, plan.ordered(), check, [&](auto tile, uint64_t total) {
            if (total > pos2gpu::resident::capacity)
                throw std::runtime_error("GPU replay fragment count exceeds the admitted bound");
            consume(tile, total);
        });
    }

    std::span<uint64_t const> borrow(pos2gpu::GpuPipelineConfig const& config,
                                     std::function<void()> const& check_job)
    {
        // A previous lease has ended. A tight grant needs that space
        // for matching, until readback releases the last input runs.
        if (plan.released_before_output) release_output();
        else output.clear();
        auto const count = generate(config, [&](auto tile, uint64_t total) {
            if (output.empty())
            {
                output.reserve(pos2gpu::resident::capacity);
                if (output.capacity() > pos2gpu::resident::capacity)
                    throw std::runtime_error("GPU producer output capacity exceeds the admitted fragment bound");
            }
            if (output.size() > total || tile.size() > total - output.size())
                throw std::runtime_error("GPU replay exceeded the borrowed output");
            output.insert(output.end(), tile.begin(), tile.end());
        }, check_job);
        if (count != output.size()) throw std::runtime_error("incomplete borrowed GPU replay output");
        return output;
    }
};
} // namespace group_grow::detail
